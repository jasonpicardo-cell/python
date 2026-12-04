#!/usr/bin/env python3
"""
nse_wizard.py - Strategy wizard: capital, target and maximum loss in; CE / PE legs, strikes, expiry and lots out.

recommend(near, fars, ...) takes the served chains (the near expiry and the candidate far expiries for calendars) and
tries every defined-risk structure the liquid strikes allow. No I/O, no orders, no broker call. Served by /api/wizard,
shown at the top of the Strategy tab.

How a trade is judged, held to the NEAR expiry:
  * entry at the touch (buy at the ask, sell at the bid), Zerodha charges, and for a calendar the far leg's half spread
    again on the way out;
  * lots = the most that fit the capital, the loss cap and the liquidity of every leg;
  * the chance of reaching the target comes from the option prices themselves (the density implied by the near smile),
    so before costs every trade is worth about zero. It ranks trades by fit and cost. It is not an edge or a win rate.
  * that also bounds what can be asked for: P(target) <= loss / (loss + target), whatever the structure (`ceiling`).

Calendars: the far leg is revalued at the near expiry on the FORWARD vol between the two expiries (its own IV would
flatter the trade whenever the near week is rich). SEBI's circular of 1 Oct 2024 withdrew the calendar margin benefit on
expiry day and added 2% on short index options that day, so a calendar is sized on the naked short's margin.

Short straddles, strangles and other open-ended risks are never offered: the loss cap could not hold.
"""
from __future__ import annotations

import math
from datetime import datetime

import nse_span
from nse_trade import CHARGES, est_charges

R = 0.065
# Liquidity limits per leg (contracts). Judgement, not backtested. A leg that fails is never used.
LIQ = {"oi": 500, "vol": 100,            # least open interest and day volume
       "spr_pt": 0.5, "spr_pct": 4.0,    # widest bid-ask: the larger of points and % of mid
       "oi_x": 50, "vol_x": 20,          # lots <= OI / 50 and volume / 20
       "good_pct": 1.5, "good_pt": 0.3, "good_oi": 5000,   # "good" rather than "ok"
       "ok_pen": 0.03}                   # ranking penalty when a leg is only "ok"
ELM_EXPIRY = 0.02                        # extra margin on short index options on expiry day
IV_STRESS = 0.90                         # calendars: the same trade with the far IV 10% lower
MAX_FAR_DAYS = 65
TOP = 6
VIEWS = ("any", "up", "down", "range", "move", "cal")      # cal = calendars only, the best one per far expiry


# ----------------------------------------------------------------------------- pricing (on the forward, undiscounted)
def _N(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def b76(F, K, T, v, typ):
    if T <= 0 or v <= 0:
        return max(F - K, 0.0) if typ == "CE" else max(K - F, 0.0)
    s = v * math.sqrt(T)
    d1 = math.log(F / K) / s + s / 2
    c = F * _N(d1) - K * _N(d1 - s)
    return c if typ == "CE" else c - F + K


def b76_iv(p, F, K, T, typ):
    """Vol (0.14 = 14%) that gives the undiscounted price p, or None."""
    if not (p and p > 0 and T > 0) or p <= b76(F, K, 0, 0, typ) + 1e-9 or p >= (F if typ == "CE" else K):
        return None
    lo, hi = 0.005, 3.0
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if b76(F, K, T, m, typ) < p else (lo, m)
    return (lo + hi) / 2


def _f(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _exp_date(s):
    return datetime.strptime(str(s), "%d-%b-%Y").date()


def far_expiries(all_exp, near):
    """Expiries worth pricing as a calendar's far leg: the next two, and the next monthly (last of its month), where
    the far open interest usually sits. At most three, so at most three extra chains."""
    rows = []
    for e in all_exp or []:
        try:
            rows.append((_exp_date(e), e))
        except ValueError:
            pass
    try:
        n = _exp_date(near)
    except ValueError:
        return []
    rows.sort()
    last = {}
    for d, e in rows:
        last[(d.year, d.month)] = e
    later = [(d, e) for d, e in rows if n < d and (d - n).days <= MAX_FAR_DAYS]
    out = [e for _d, e in later[:2]]
    monthly = [e for d, e in later if last[(d.year, d.month)] == e and e not in out]
    return out + monthly[:1]


# ----------------------------------------------------------------------------- one expiry
class Book:
    """One expiry's chain: forward, smile, and the legs liquid enough to trade."""

    def __init__(self, d):
        self.expiry = str(d.get("expiry") or "")
        self.dte = max(_f(d.get("dte")), 1 / 1440)
        self.T = self.dte / 365.0
        self.spot = _f(d.get("underlying_value"))
        unit = _f(d.get("qty_per_contract")) or 1.0
        self.rows = {_f(r.get("strike")): r for r in d.get("strikes") or [] if _f(r.get("strike")) > 0}
        self.strikes = sorted(self.rows)
        self.q = {}
        for K, r in self.rows.items():
            for typ, p in (("CE", "ce"), ("PE", "pe")):
                b, a, l_ = _f(r.get(p + "_bid")), _f(r.get(p + "_ask")), _f(r.get(p + "_ltp"))
                two = 0 < b <= a
                self.q[(K, typ)] = {"bid": b if two else l_, "ask": a if two else l_, "mid": (a + b) / 2 if two else l_, "two": two,
                                    "oi": _f(r.get(p + "_oi")), "vol": _f(r.get(p + "_volume")),
                                    "bq": _f(r.get(p + "_bid_qty")) / unit, "aq": _f(r.get(p + "_ask_qty")) / unit}
        near = sorted(self.strikes, key=lambda k: abs(k - self.spot))
        # after hours a feed may have no quotes at all: then last prices are used and the result says so
        core = [self.q[(k, t)] for k in near[:11] for t in ("CE", "PE")]
        self.quoted = sum(1 for x in core if x["two"]) >= 0.5 * max(len(core), 1)
        self.has_vol = any(x["vol"] for x in core)
        g = math.exp(R * self.T)
        fw = sorted(k + (self.q[(k, "CE")]["mid"] - self.q[(k, "PE")]["mid"]) * g for k in near[:5]
                    if self.q[(k, "CE")]["mid"] and self.q[(k, "PE")]["mid"])
        F = fw[len(fw) // 2] if fw else self.spot
        self.F = F if 0.9 * self.spot < F < 1.1 * self.spot else self.spot
        self.iv = {}
        for k in self.strikes:
            typ = "CE" if k >= self.F else "PE"
            v = b76_iv(self.q[(k, typ)]["mid"] * g, self.F, k, self.T, typ)
            if v and 0.01 < v < 2.5:
                self.iv[k] = v
        self._fit()

    def _fit(self):
        """Quadratic smile in log-moneyness (least squares), held flat beyond the quoted strikes."""
        pts = [(math.log(k / self.F), v) for k, v in self.iv.items()]
        self.coef = None
        if len(pts) < 5:
            return
        self.xr = (min(x for x, _ in pts), max(x for x, _ in pts))
        sd = max(sorted(v for _, v in pts)[len(pts) // 2] * math.sqrt(self.T), 1e-4)
        M = [[0.0] * 4 for _ in range(3)]
        for x, v in pts:
            w = math.exp(-0.5 * (x / (2 * sd)) ** 2) + 0.02     # the strikes that carry the probability count most
            b = (1.0, x, x * x)
            for i in range(3):
                for j in range(3):
                    M[i][j] += w * b[i] * b[j]
                M[i][3] += w * b[i] * v
        for i in range(3):
            p = max(range(i, 3), key=lambda r: abs(M[r][i]))
            M[i], M[p] = M[p], M[i]
            if abs(M[i][i]) < 1e-18:
                return
            for r in range(3):
                if r != i:
                    f = M[r][i] / M[i][i]
                    M[r] = [a - f * b for a, b in zip(M[r], M[i])]
        self.coef = [M[i][3] / M[i][i] for i in range(3)]

    def vol(self, K):
        x = min(max(math.log(K / self.F), self.xr[0]), self.xr[1])
        a, b, c = self.coef
        return max(a + b * x + c * x * x, 0.02)

    @property
    def atm_iv(self):
        return self.vol(self.F)

    def density(self, n=281, width=5.0):
        """(prices, probabilities) at this expiry implied by the smile: P(S<K) = 1 + dC/dK."""
        sd = self.atm_iv * math.sqrt(self.T)
        edge = [self.F * math.exp(sd * width * (2 * i / n - 1)) for i in range(n + 1)]
        h = self.F * max(sd / 50, 1e-5)
        cdf, prev = [], 0.0
        for K in edge:
            c = 1 + (b76(self.F, K + h, self.T, self.vol(K + h), "CE") - b76(self.F, K - h, self.T, self.vol(K - h), "CE")) / (2 * h)
            prev = min(max(c, prev), 1.0)
            cdf.append(prev)
        cdf[0], cdf[-1] = 0.0, 1.0
        return [math.sqrt(a * b) for a, b in zip(edge, edge[1:])], [b - a for a, b in zip(cdf, cdf[1:])]

    def liq(self, K, typ):
        """(grade 'good' / 'ok' / None, why, most lots) for one contract."""
        x = self.q.get((K, typ))
        if not x or not x["mid"]:
            return None, "no price", 0
        spr = x["ask"] - x["bid"]
        pct = 100 * spr / x["mid"]
        if self.quoted and not x["two"]:
            return None, "no two-sided quote", 0
        if x["oi"] < LIQ["oi"]:
            return None, f"OI {x['oi']:.0f}", 0
        if self.has_vol and x["vol"] < LIQ["vol"]:
            return None, f"volume {x['vol']:.0f}", 0
        if spr > max(LIQ["spr_pt"], LIQ["spr_pct"] / 100 * x["mid"]) + 1e-9:
            return None, f"spread {spr:.2f} ({pct:.1f}%)", 0
        cap = int(min(x["oi"] / LIQ["oi_x"], x["vol"] / LIQ["vol_x"] if self.has_vol else 1e9))
        good = self.quoted and x["oi"] >= LIQ["good_oi"] and (spr <= LIQ["good_pt"] + 1e-9 or pct <= LIQ["good_pct"])
        return ("good" if good else "ok"), "", max(cap, 1)


# ----------------------------------------------------------------------------- structures
def structures(near, fars, gap):
    """Yield (kind, views, legs); legs = [(book index, strike, CE/PE, +1 buy / -1 sell)], book 0 = near."""
    ks = near.strikes
    has = set(ks)
    atm = min(ks, key=lambda k: abs(k - near.F))
    sd = near.F * near.atm_iv * math.sqrt(near.T)
    n = max(3, min(25, math.ceil(2.2 * sd / gap)))
    st = max(1, round(n / 10))
    W = [w * st for w in (1, 2, 3, 4, 6, 8, 10)]
    offs = list(range(-2 * st, n + 1, st))
    for side, typ, opp, view in ((1, "CE", "PE", "up"), (-1, "PE", "CE", "down")):
        bull = side > 0
        for o in offs:
            K = atm + side * o * gap                                  # o > 0 = out of the money for `typ`
            yield ("Long call" if bull else "Long put"), (view, "move"), [(0, K, typ, 1)]
            for w in W:
                yield ("Bull call spread" if bull else "Bear put spread"), (view,), [(0, K, typ, 1), (0, K + side * w * gap, typ, -1)]
                S = atm - side * o * gap                              # o > 0 = out of the money for `opp`
                yield ("Bull put spread" if bull else "Bear call spread"), (view,), [(0, S, opp, -1), (0, S - side * w * gap, opp, 1)]
    for c in (-st, 0, st):
        C = atm + c * gap
        yield "Long straddle", ("move",), [(0, C, "CE", 1), (0, C, "PE", 1)]
        for w in W[1:] + [14 * st]:
            yield "Iron fly", ("range",), [(0, C, "CE", -1), (0, C, "PE", -1), (0, C + w * gap, "CE", 1), (0, C - w * gap, "PE", 1)]
    pos = list(range(st, n + 1, st))
    for i in pos:
        for j in pos:
            if abs(i - j) > 2 * st:
                continue
            P, C = atm - i * gap, atm + j * gap
            yield "Long strangle", ("move",), [(0, C, "CE", 1), (0, P, "PE", 1)]
            for w in W:
                yield "Iron condor", ("range",), [(0, C, "CE", -1), (0, C + w * gap, "CE", 1), (0, P, "PE", -1), (0, P - w * gap, "PE", 1)]
    for fi in range(1, len(fars) + 1):
        for o in range(-min(n, 8 * st), min(n, 8 * st) + 1, st):
            K = atm + o * gap
            if K not in has:
                continue
            v = "range" if abs(o) * gap <= 0.4 * sd else ("up" if o > 0 else "down")
            for typ in ("CE", "PE"):
                yield "Calendar", (v,), [(0, K, typ, -1), (fi, K, typ, 1)]
        for o in pos:
            C, P = atm + o * gap, atm - o * gap
            yield "Double calendar", ("range",), [(0, C, "CE", -1), (0, P, "PE", -1), (fi, C, "CE", 1), (fi, P, "PE", 1)]


def _far_summary(b, near, gap):
    """How tradable a far expiry is around the money, and why it fails when it does."""
    ks = sorted(b.strikes, key=lambda k: abs(k - near.F))[:13]
    ok, why = 0, {}
    for k in ks:
        typ = "CE" if k >= near.F else "PE"
        g, w, _ = b.liq(k, typ)
        ok += bool(g)
        if not g:
            w = w.split(" ")[0]
            why[w] = why.get(w, 0) + 1
    k0 = ks[0]
    x = b.q[(k0, "CE")]
    return {"expiry": b.expiry, "dte": round(b.dte, 1), "iv": round(100 * b.atm_iv, 2), "atm": k0, "oi": round(x["oi"]), "vol": round(x["vol"]),
            "spread_pct": round(100 * (x["ask"] - x["bid"]) / x["mid"], 2) if x["two"] else None,
            "ok": ok, "of": len(ks), "why": max(why, key=why.get) if why else ""}


def recommend(near_d, fars_d, capital, target, loss, view="any", symbol="NIFTY"):
    """capital, target, loss in rupees. Returns {ok, recs, short, ceiling, far, rejected, ...}."""
    if not (capital > 0 and target > 0 and loss > 0):
        return {"ok": False, "msg": "capital, target and max loss must all be above zero"}
    if loss > capital:
        return {"ok": False, "msg": "max loss is larger than the capital"}
    if view not in VIEWS:
        return {"ok": False, "msg": "view must be one of " + ", ".join(VIEWS)}
    near = Book(near_d)
    lot = int(_f(near_d.get("lot_size")))
    if not near.spot or not lot or near.coef is None:
        return {"ok": False, "msg": "the chain has no usable prices yet"}
    fars = [b for b in (Book(d) for d in fars_d) if b.coef is not None and b.dte > near.dte + 0.5]
    gap = _f(near_d.get("strike_gap")) or 50.0
    books = [near] + fars
    px, pr = near.density()
    # exact corners for the worst case: every strike, and far out on both sides
    ext = near.strikes + [near.F * 0.6, near.F * 1.6]
    grid = px + ext
    n = len(px)

    # the far legs' vol at the near expiry: forward variance between the two, carried along the far smile
    fwd = [None]
    for b in fars:
        fv = (b.atm_iv ** 2 * b.T - near.atm_iv ** 2 * near.T) / (b.T - near.T)
        fwd.append(math.sqrt(max(fv, 0.0025)) / b.atm_iv)

    val_c, liq_c = {}, {}

    def value(bi, K, typ, stress=1.0):
        """Leg value per unit at the near expiry, on the grid."""
        key = (bi, K, typ, stress)
        if key not in val_c:
            if bi == 0:
                val_c[key] = [max(S - K, 0.0) if typ == "CE" else max(K - S, 0.0) for S in grid]
            else:
                b = books[bi]
                dT, v, up = b.T - near.T, b.vol(K) * fwd[bi] * stress, b.F / near.F
                df = math.exp(-R * dT)
                val_c[key] = [df * b76(S * up, K, dT, v, typ) for S in grid]
        return val_c[key]

    def liq(bi, K, typ):
        key = (bi, K, typ)
        if key not in liq_c:
            liq_c[key] = books[bi].liq(K, typ)
        return liq_c[key]

    def unit_pnl(legs, stress=1.0):
        """Points per unit on the grid after the entry at the touch and the far legs' exit at theirs; plus STT on
        long near legs that expire in the money."""
        out = [0.0] * len(grid)
        for bi, K, typ, sg in legs:
            q = books[bi].q[(K, typ)]
            v = value(bi, K, typ, stress if bi else 1.0)
            entry = q["ask"] if sg > 0 else q["bid"]
            half = (q["ask"] - q["bid"]) / 2 if bi else 0.0
            keep = 1 - CHARGES["stt_sell"] if (bi == 0 and sg > 0) else 1.0
            out = [o + sg * (x * keep - entry) - half for o, x in zip(out, v)]
        return out

    rej = {"liquidity": 0, "capital": 0, "loss cap": 0, "target": 0}
    cal_rej = {}
    found, short = {}, {}
    for kind, views, legs in structures(near, fars, gap):
        cal = any(bi for bi, *_ in legs)
        if not (view == "any" or (cal if view == "cal" else view in views)):
            continue
        slot = (kind, max(bi for bi, *_ in legs)) if view == "cal" else kind

        def no(why):
            rej[why] += 1
            if cal:
                cal_rej[why] = cal_rej.get(why, 0) + 1
        L = [liq(bi, K, typ) for bi, K, typ, _ in legs]
        if not all(g for g, _, _ in L):
            no("liquidity")
            continue
        buy = sum(books[bi].q[(K, t)]["ask"] for bi, K, t, sg in legs if sg > 0) * lot
        sell = sum(books[bi].q[(K, t)]["bid"] for bi, K, t, sg in legs if sg < 0) * lot
        far_exit = sum(books[bi].q[(K, t)]["mid"] for bi, K, t, _ in legs if bi) * lot
        n_far = sum(1 for bi, *_ in legs if bi)
        fixed = est_charges(0, 0, len(legs) + n_far)
        c1 = est_charges(buy, sell + far_exit, 0)
        debit = buy - sell
        if len(legs) > 1 and not cal and any(sg < 0 for *_, sg in legs) and not 0.02 * gap * lot < abs(debit):
            no("target")                                              # nothing to earn (or a crossed, stale quote)
            continue
        u = unit_pnl(legs)
        worst = -min(u) * lot
        if cal:
            worst = max(worst, debit)
        if worst <= 0:                                                # a free lunch is a stale quote
            no("liquidity")
            continue
        by_loss = int((loss - fixed) // (worst + c1))
        # ---- margin for one lot: now, and at its worst (expiry day)
        sp = [{"strike": K, "option_type": t, "action": "BUY" if sg > 0 else "SELL", "qty_lots": 1, "iv": 100 * books[bi].vol(K),
               "premium": books[bi].q[(K, t)]["mid"]} for bi, K, t, sg in legs]
        shorts = sum(1 for *_, sg in legs if sg < 0)
        iv0 = 100 * near.atm_iv
        if not shorts:
            now = peak = debit
        else:
            now = max(nse_span.margin_estimate(sp, near.spot, iv0, near.dte, lot, symbol)["total"], debit)
            peak = now
            if cal:
                naked = nse_span.margin_estimate([x for x in sp if x["action"] == "SELL"], near.spot, iv0, near.dte, lot, symbol)["total"]
                peak = max(now, debit + naked)
            peak += ELM_EXPIRY * near.spot * lot * shorts
        by_cap = int((capital - fixed) // (peak + c1))
        lots = min(by_loss, by_cap, min(c for _, _, c in L))
        if lots < 1:
            no("loss cap" if by_loss < 1 else "capital")
            continue

        def rupees(v, _l=lots, _c=c1, _f0=fixed):
            return [_l * (x * lot - _c) - _f0 for x in v]
        pnl = rupees(u)
        body = pnl[:n]
        p_t = sum(p for p, x in zip(pr, body) if x >= target)
        open_up = not cal and not shorts
        max_p = None if open_up else max(pnl)
        rec = {"kind": kind, "views": views, "legs": legs, "lots": lots, "pnl": pnl, "p_target": p_t, "max_profit": max_p,
               "max_loss": lots * (worst + c1) + fixed, "capital": lots * (peak + c1) + fixed, "margin_now": lots * now,
               "grade": "good" if all(g == "good" for g, _, _ in L) else "ok", "cal": cal, "debit": lots * debit, "u": u,
               "cost": lots * (c1 + lot * sum((1.0 if bi else 0.5) * (books[bi].q[(K, t)]["ask"] - books[bi].q[(K, t)]["bid"]) for bi, K, t, _ in legs)) + fixed,
               "rupees": rupees, "bound": "liquidity" if lots < min(by_loss, by_cap) else ("loss cap" if by_loss <= by_cap else "capital")}
        if p_t < 0.005:
            no("target")
            if max_p is not None and max_p > 0 and (slot not in short or max_p > short[slot]["max_profit"]):
                short[slot] = rec
            continue
        rec["ev"] = sum(p * x for p, x in zip(pr, body))
        rec["score"] = p_t - (LIQ["ok_pen"] if rec["grade"] == "ok" else 0)
        best = found.get(slot)
        if best is None or (round(rec["score"], 3), rec["ev"]) > (round(best["score"], 3), best["ev"]):
            found[slot] = rec

    def out(r):
        pnl, order = r["pnl"], sorted(range(len(grid)), key=lambda i: grid[i])
        pts = [(grid[i], pnl[i]) for i in order]

        def cross(level):
            return [a + (level - x) / (y - x) * (b - a) for (a, x), (b, y) in zip(pts, pts[1:]) if (x - level) * (y - level) < 0]
        zones, lo = [], (None if pts[0][1] >= target else False)
        for c in cross(target):
            if lo is False:
                lo = c
            else:
                zones.append([None if lo is None else round(lo), round(c)])
                lo = False
        if lo is not False:
            zones.append([None if lo is None else round(lo), None])
        sd = near.F * near.atm_iv * math.sqrt(near.T)
        far_out = lambda x: x is None or abs(x - near.F) > 4.5 * sd  # noqa: E731  (exercise STT bends deep ITM spreads, far beyond any move)
        zones = [[None if far_out(a) else a, None if far_out(b) else b] for a, b in zones if not (far_out(a) and far_out(b) and (a or 0) > near.F)]
        ks = [K for _, K, _, _ in r["legs"]]
        a, b = min(near.F - 3 * sd, min(ks) - gap), max(near.F + 3 * sd, max(ks) + gap)
        legs = []
        for bi, K, t, sg in r["legs"]:
            q, bk = books[bi].q[(K, t)], books[bi]
            legs.append({"action": "BUY" if sg > 0 else "SELL", "option_type": t, "strike": K, "expiry": bk.expiry, "far": bool(bi),
                         "price": round(q["ask"] if sg > 0 else q["bid"], 2), "iv": round(100 * (bk.iv.get(K) or bk.vol(K)), 2),
                         "spread_pct": round(100 * (q["ask"] - q["bid"]) / q["mid"], 2) if q["two"] else None, "oi": round(q["oi"]), "vol": round(q["vol"]),
                         "touch_lots": int(q["aq"] if sg > 0 else q["bq"]), "grade": liq(bi, K, t)[0]})
        o = {"kind": r["kind"], "views": list(r["views"]), "lots": r["lots"], "legs": legs, "calendar": r["cal"], "grade": r["grade"], "bound": r["bound"],
             "p_target": round(100 * r["p_target"], 1), "p_profit": round(100 * sum(p for p, x in zip(pr, pnl[:n]) if x > 0), 1),
             "max_profit": None if r["max_profit"] is None else round(r["max_profit"]), "max_loss": round(r["max_loss"]),
             "capital": round(r["capital"]), "margin_now": round(r["margin_now"]), "debit": round(r["debit"]), "cost": round(r["cost"]),
             "ev": round(sum(p * x for p, x in zip(pr, pnl[:n]))), "zones": zones, "breakevens": [round(x, 1) for x in cross(0)],
             "curve": [[round(S, 1), round(x)] for S, x in pts if a <= S <= b][::3]}
        if r["cal"]:
            s = r["rupees"](unit_pnl(r["legs"], IV_STRESS))[:n]
            o["p_target_iv"] = round(100 * sum(p for p, x in zip(pr, s) if x >= target), 1)
            o["max_profit_iv"] = round(max(s))
        return o

    recs = [out(r) for r in sorted(found.values(), key=lambda r: (-r["score"], -r["ev"]))[:TOP]]
    sh = [] if recs else [out(r) for r in sorted(short.values(), key=lambda r: -r["max_profit"])[:3]]
    return {"ok": True, "symbol": symbol, "spot": near.spot, "forward": round(near.F, 1), "expiry": near.expiry, "dte": round(near.dte, 2),
            "atm_iv": round(100 * near.atm_iv, 2), "sd": round(near.F * near.atm_iv * math.sqrt(near.T)), "lot": lot,
            "capital": capital, "target": target, "loss": loss, "view": view, "ceiling": round(100 * loss / (loss + target), 1),
            "recs": recs, "short": sh, "far": [_far_summary(b, near, gap) for b in fars], "rejected": rej, "cal_rejected": cal_rej,
            "quoted": all(b.quoted for b in books)}
