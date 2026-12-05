#!/usr/bin/env python3
"""
nse_wizard.py - Strategy wizard: capital, target and maximum loss in; CE / PE legs, strikes, expiry and lots out.

recommend(near, fars, ...) takes the served chains (the near expiry and the candidate far expiries for calendars) and
tries every structure in the Strategy tab's library that the liquid strikes allow. No I/O, no orders, no broker call. Served by /api/wizard,
shown at the top of the Strategy tab.

How a trade is judged, held to the exit (`hold`: the NEAR expiry, 15:15 today, or N more sessions):
  * entry at the touch (buy at the ask, sell at the bid), Zerodha charges, and half the spread again on every leg still
    open at the exit (a calendar's far leg; every leg before expiry);
  * an exit before expiry gets its share of the near expiry's variance on the trading clock (nse_pro_live: sessions,
    nights, weekends), the price density is narrowed to it and the legs are repriced on their smiles;
  * the chance of touching the target at any time before the exit comes from a lattice on the same variance (flat ATM
    vol), as the chance you could have booked it;
  * max loss is the structure's worst, held to expiry or to the exit, within a plausible move (WORST_BAND): beyond it
    only the exercise STT on a deep in-the-money wing keeps growing;
  * lots = the most that fit the capital, the loss cap and the liquidity of every leg;
  * the chance of reaching the target comes from the option prices themselves (the density implied by the near smile),
    so before costs every trade is worth about zero. It ranks trades by fit and cost. It is not an edge or a win rate.
  * that also bounds what can be asked for: P(target) <= loss / (loss + target), whatever the structure (`ceiling`).

Calendars: the far leg is revalued at the near expiry on the FORWARD vol between the two expiries (its own IV would
flatter the trade whenever the near week is rich). SEBI's circular of 1 Oct 2024 withdrew the calendar margin benefit on
expiry day and added 2% on short index options that day, so a calendar is sized on the naked short's margin.

Naked shorts (more calls or puts sold than bought: short straddle / strangle / guts, naked call or put, jade lizard,
front ratios, ladders, synthetics) are tried when `naked` is on (the default, Jason's choice): their loss has no floor, so
the max loss shown is the worst within WORST_BAND, not a cap, and their margin is the naked SPAN estimate.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta

import nse_pro_live as PL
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
HOLDS = ("expiry", "today", "1", "2", "3")                # exit: near expiry, 15:15 of today's session, or N sessions later
EXIT_HM = (15, 15)                                        # the Scalper's square-off time
WORST_BAND = (6.0, 0.08, 0.15)                            # max loss within ±6 sd of the move, at least ±8%, at most ±15%
TOUCH_STEPS = 48                                          # the touch / stop lattice: equal variance steps to the exit (cells: half a step's sd)
RISKS = ("stop", "cap")                                   # max loss is: a stop (lots fill the capital) or a hard cap on the worst case
STOP_COST = 0.25                                          # stop mode: the round trip's costs may use at most this share of the stop
STOP_TRY = 3                                              # stop mode: best candidates per kind (by the exit odds) run through the lattice
NEAR_TIE = 0.01                                           # stop mode: odds within 1 point of the best are a tie, settled by the lower gap risk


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


# ----------------------------------------------------------------------------- the exit time
def _close(d):
    return datetime(d.year, d.month, d.day, *EXIT_HM, tzinfo=PL.IST)


def _next_session(d):
    d += timedelta(days=1)
    while PL.no_session(d):
        d += timedelta(days=1)
    return d


def horizon(hold, now, exp_dt):
    """Exit time for `hold`: the expiry, 15:15 of today's session (the next one once today's has closed), or that plus
    N sessions; never after the expiry."""
    if hold == "expiry":
        return exp_dt
    d = now.date()
    if PL.no_session(d) or now >= _close(d):
        d = _next_session(d)
    for _ in range(0 if hold == "today" else int(hold)):
        d = _next_session(d)
    return min(_close(d), exp_dt)


def hold_share(now, h, exp_dt, clock=None):
    """Share of the near expiry's remaining variance that falls between now and h on the trading clock; None once the
    expiry has passed."""
    ue = PL.variance_units(now, exp_dt, clock)
    if ue <= 0:
        return None
    if h >= exp_dt:
        return 1.0
    return min(max((ue - PL.variance_units(h, exp_dt, clock)) / ue, 1e-4), 1.0)


def _narrow(px, pr, F, w):
    """The expiry density's prices pulled in to a horizon with share w of the variance (log deviations x sqrt(w)),
    re-centred on the forward."""
    if w >= 1:
        return list(px)
    a = math.sqrt(w)
    y = [F * (x / F) ** a for x in px]
    m = sum(p * v for p, v in zip(pr, y))
    return [v * F / m for v in y]


def _tiers(rs):
    """Stop mode's order: the best score, then everything within NEAR_TIE of it by gap risk (the worst case at those
    lots), then cost; repeat on the rest. With a stop the odds barely differ, the damage of a gap does."""
    rs, out = sorted(rs, key=lambda r: -r["score"]), []
    while rs:
        cut = rs[0]["score"] - NEAR_TIE
        out += sorted((r for r in rs if r["score"] >= cut), key=lambda r: (r["max_loss"], r["cost"]))
        rs = [r for r in rs if r["score"] < cut]
    return out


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
    """Yield (kind, views, legs); legs = [(book index, strike, CE/PE, signed lots per unit: +1 buy, -2 sell two)],
    book 0 = near. Every structure in the Strategy tab's library that options alone can build, over a range of strikes
    and widths; structures with a strike missing from a chain are left out here. The futures overlays (covered call,
    protective put) are a short put and a long call by parity, and a box spread has no view: none are built."""
    ks = near.strikes
    has = [set(ks)] + [set(b.strikes) for b in fars]
    atm = min(ks, key=lambda k: abs(k - near.F))
    sd = near.F * near.atm_iv * math.sqrt(near.T)
    n = max(3, min(25, math.ceil(2.2 * sd / gap)))
    st = max(1, round(n / 10))
    W = [w * st for w in (1, 2, 3, 4, 6, 8, 10)]
    offs = list(range(-2 * st, n + 1, st))
    pos = list(range(st, n + 1, st))
    mid = (-st, 0, st)

    def side_view(c, up="up", down="down"):                         # a centre near the money is a range view
        return "range" if abs(c) * gap <= 0.4 * sd else (up if c > 0 else down)

    def gen():
        for side, typ, opp, view in ((1, "CE", "PE", "up"), (-1, "PE", "CE", "down")):
            bull = side > 0
            for o in offs:
                K = atm + side * o * gap                                  # o > 0 = out of the money for `typ`
                yield ("Long call" if bull else "Long put"), (view, "move"), [(0, K, typ, 1)]
                yield ("Naked put" if bull else "Naked call"), (view,), [(0, atm - side * o * gap, opp, -1)]
                for w in W:
                    yield ("Bull call spread" if bull else "Bear put spread"), (view,), [(0, K, typ, 1), (0, K + side * w * gap, typ, -1)]
                    S = atm - side * o * gap                              # o > 0 = out of the money for `opp`
                    yield ("Bull put spread" if bull else "Bear call spread"), (view,), [(0, S, opp, -1), (0, S - side * w * gap, opp, 1)]
                for w in W[:4]:
                    J = K + side * w * gap
                    yield ("Call ratio backspread" if bull else "Put ratio backspread"), (view, "move"), [(0, K, typ, -1), (0, J, typ, 2)]
                    yield ("Call ratio spread" if bull else "Put ratio spread"), (view, "range"), [(0, K, typ, 1), (0, J, typ, -2)]
                    yield ("Bull call ladder" if bull else "Bear put ladder"), (view, "range"), [(0, K, typ, 1), (0, J, typ, -1), (0, J + side * w * gap, typ, -1)]
                    yield ("Bear call ladder" if bull else "Bull put ladder"), (view, "move"), [(0, K, typ, -1), (0, J, typ, 1), (0, J + side * w * gap, typ, 1)]
        for typ, name in (("CE", "call"), ("PE", "put")):
            for c in range(-n, n + 1, st):                                # butterflies centred anywhere in reach
                C, v = atm + c * gap, side_view(c)
                for w in W[:5]:
                    yield f"Long {name} butterfly", (v,), [(0, C - w * gap, typ, 1), (0, C, typ, -2), (0, C + w * gap, typ, 1)]
                for w in W[:4]:
                    for lo, hi in ((w, 2 * w), (2 * w, w)):
                        yield f"Broken-wing {name} butterfly", (v,), [(0, C - lo * gap, typ, 1), (0, C, typ, -2), (0, C + hi * gap, typ, 1)]
            for c in mid:
                C = atm + c * gap
                for w in W[1:]:
                    yield f"Short {name} butterfly", ("move",), [(0, C - w * gap, typ, -1), (0, C, typ, 2), (0, C + w * gap, typ, -1)]
        for c in mid:
            C = atm + c * gap
            yield "Long straddle", ("move",), [(0, C, "CE", 1), (0, C, "PE", 1)]
            yield "Short straddle", ("range",), [(0, C, "CE", -1), (0, C, "PE", -1)]
            yield "Strap", ("up", "move"), [(0, C, "CE", 2), (0, C, "PE", 1)]
            yield "Strip", ("down", "move"), [(0, C, "CE", 1), (0, C, "PE", 2)]
            yield "Synthetic long", ("up",), [(0, C, "CE", 1), (0, C, "PE", -1)]
            yield "Synthetic short", ("down",), [(0, C, "CE", -1), (0, C, "PE", 1)]
            for w in W[1:] + [14 * st]:
                yield "Iron fly", ("range",), [(0, C, "CE", -1), (0, C, "PE", -1), (0, C + w * gap, "CE", 1), (0, C - w * gap, "PE", 1)]
                yield "Reverse iron fly", ("move",), [(0, C, "CE", 1), (0, C, "PE", 1), (0, C + w * gap, "CE", -1), (0, C - w * gap, "PE", -1)]
        for i in pos[:4]:
            yield "Long guts", ("move",), [(0, atm - i * gap, "CE", 1), (0, atm + i * gap, "PE", 1)]
            yield "Short guts", ("range",), [(0, atm - i * gap, "CE", -1), (0, atm + i * gap, "PE", -1)]
        for o in pos:                                                     # two long butterflies either side of the money
            for w in W[:4]:
                if w <= o:
                    P, C = atm - o * gap, atm + o * gap
                    yield "Batman", ("move",), [(0, P - w * gap, "PE", 1), (0, P, "PE", -2), (0, P + w * gap, "PE", 1),
                                                (0, C - w * gap, "CE", 1), (0, C, "CE", -2), (0, C + w * gap, "CE", 1)]
        for i in pos:
            for j in pos:
                if abs(i - j) > 2 * st:
                    continue
                P, C = atm - i * gap, atm + j * gap
                yield "Long strangle", ("move",), [(0, C, "CE", 1), (0, P, "PE", 1)]
                yield "Short strangle", ("range",), [(0, C, "CE", -1), (0, P, "PE", -1)]
                for w in W:
                    yield "Iron condor", ("range",), [(0, C, "CE", -1), (0, C + w * gap, "CE", 1), (0, P, "PE", -1), (0, P - w * gap, "PE", 1)]
                for w in W[:4]:
                    yield "Reverse iron condor", ("move",), [(0, C, "CE", 1), (0, C + w * gap, "CE", -1), (0, P, "PE", 1), (0, P - w * gap, "PE", -1)]
                    yield "Long call condor", ("range",), [(0, P - w * gap, "CE", 1), (0, P, "CE", -1), (0, C, "CE", -1), (0, C + w * gap, "CE", 1)]
                    yield "Long put condor", ("range",), [(0, P - w * gap, "PE", 1), (0, P, "PE", -1), (0, C, "PE", -1), (0, C + w * gap, "PE", 1)]
        for i in [0] + pos:                                               # a short put financing a call spread, and its mirror
            for j in [0] + pos:
                if abs(i - j) > 2 * st:
                    continue
                P, C = atm - i * gap, atm + j * gap
                for w in W[:4]:
                    yield "Jade lizard", ("range", "up"), [(0, P, "PE", -1), (0, C, "CE", -1), (0, C + w * gap, "CE", 1)]
                    yield "Reverse jade lizard", ("range", "down"), [(0, C, "CE", -1), (0, P, "PE", -1), (0, P - w * gap, "PE", 1)]
        for fi in range(1, len(fars) + 1):
            for o in range(-min(n, 8 * st), min(n, 8 * st) + 1, st):
                K = atm + o * gap
                v = side_view(o)
                for typ, name in (("CE", "call"), ("PE", "put")):
                    yield "Calendar", (v,), [(0, K, typ, -1), (fi, K, typ, 1)]
                    for d in (-2 * st, -st, st, 2 * st):                 # the far leg a step or two either side
                        yield f"Diagonal {name} spread", (v,), [(0, K, typ, -1), (fi, K + d * gap, typ, 1)]
            for o in pos:
                C, P = atm + o * gap, atm - o * gap
                yield "Double calendar", ("range",), [(0, C, "CE", -1), (0, P, "PE", -1), (fi, C, "CE", 1), (fi, P, "PE", 1)]
                for d in (st, 2 * st):
                    yield "Double diagonal", ("range",), [(0, C, "CE", -1), (0, P, "PE", -1), (fi, C + d * gap, "CE", 1), (fi, P - d * gap, "PE", 1)]
    for kind, views, legs in gen():
        if all(K in has[bi] for bi, K, _, _ in legs):
            yield kind, views, legs


def undefined(legs):
    """True when more calls are sold than bought, or more puts (across expiries): the loss has no floor."""
    return any(sum(sg for _, _, t, sg in legs if t == typ) < 0 for typ in ("CE", "PE"))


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
            "ok": ok, "of": len(ks), "why": max(why, key=why.get) if why else ("" if b.quoted and near.quoted else "no live quotes")}


def recommend(near_d, fars_d, capital, target, loss, view="any", symbol="NIFTY", hold="expiry", now=None, clock=None, risk="stop",
              naked=True):
    """capital, target, loss in rupees; hold one of HOLDS; now (IST, aware) and the trading clock only matter when the
    exit is before expiry. risk: 'stop' = loss is a stop, lots fill the capital, ranked on the chance of the target
    before the stop; 'cap' = the structure's worst case stays within loss. Returns {ok, recs, short, ceiling, ...}.
    target None = unlimited: no target, ranked on the chance of a profit at the exit (with a stop: in profit at the exit
    and never stopped), among trades whose max profit is at least the risk (the stop, else the worst case) or uncapped. loss None = unlimited: no limit and no stop, lots set by the capital.
    naked: also try structures whose loss has no floor (their max loss is the worst within WORST_BAND)."""
    if not (capital > 0 and (target is None or target > 0) and (loss is None or loss > 0)):
        return {"ok": False, "msg": "capital, target and max loss must be above zero (or unlimited)"}
    if loss is not None and loss > capital:
        return {"ok": False, "msg": "max loss is larger than the capital"}
    if loss is None:
        risk = "cap" if risk in RISKS else risk                       # no stop to watch: the capital alone sets the size
    T = target if target is not None else math.inf
    if view not in VIEWS:
        return {"ok": False, "msg": "view must be one of " + ", ".join(VIEWS)}
    if risk not in RISKS:
        return {"ok": False, "msg": "risk must be one of " + ", ".join(RISKS)}
    if hold not in HOLDS:
        return {"ok": False, "msg": "hold must be one of " + ", ".join(HOLDS)}
    near = Book(near_d)
    lot = int(_f(near_d.get("lot_size")))
    if not near.spot or not lot or near.coef is None:
        return {"ok": False, "msg": "the chain has no usable prices yet"}
    fars = [b for b in (Book(d) for d in fars_d) if b.coef is not None and b.dte > near.dte + 0.5]
    gap = _f(near_d.get("strike_gap")) or 50.0
    books = [near] + fars

    # ---- the exit: share w of the near expiry's variance, calendar years th to it
    w, th, exp_day, label = 1.0, near.T, True, "the near expiry"
    if hold != "expiry":
        try:
            ed = _exp_date(near.expiry)
        except ValueError:
            return {"ok": False, "msg": "the near expiry has no date"}
        exp_dt = datetime(ed.year, ed.month, ed.day, 15, 30, tzinfo=PL.IST)
        now = now or datetime.now(PL.IST)
        h = horizon(hold, now, exp_dt)
        w = hold_share(now, h, exp_dt, clock)
        if w is None:
            return {"ok": False, "msg": f"the {near.expiry} expiry has passed: pick the next one"}
        th = min(max((h - now).total_seconds() / PL.YEAR_S, 0.0), near.T)
        exp_day = h.date() == ed
        if w < 1:
            label = h.strftime("%a %d-%b %H:%M")
    at_exp = w >= 1
    px, pr = near.density()
    n = len(px)

    def band(wv):
        k = min(max(WORST_BAND[0] * near.atm_iv * math.sqrt(near.T * wv), WORST_BAND[1]), WORST_BAND[2])
        return near.F * math.exp(-k), near.F * math.exp(k)

    def mk(pts, wv):
        lo, hi = band(wv)
        g = pts + near.strikes + [lo, hi]
        return g, [lo * (1 - 1e-9) <= S <= hi * (1 + 1e-9) for S in g]
    grids = {"e": mk(px, 1.0)}
    grids["h"] = grids["e"] if at_exp else mk(_narrow(px, pr, near.F, w), w)
    grid = grids["h"][0]

    # the far legs' vol: what is left of their variance after the near expiry's share w is spent, along their smile
    val_c, liq_c, den_c, fix_c = {}, {}, {}, {}

    def raw_val(bi, K, typ, S, wv, stress=1.0):
        """Leg value per unit at the point where share wv of the near variance is spent, for near forwards S."""
        b = books[bi]
        if bi == 0 and wv >= 1:
            return [max(x - K, 0.0) if typ == "CE" else max(K - x, 0.0) for x in S]
        if bi == 0:
            var, tr = b.vol(K) ** 2 * near.T * (1 - wv), near.T * (1 - wv)
        else:
            rem = max(b.atm_iv ** 2 * b.T - near.atm_iv ** 2 * near.T * wv, 0.0025 * (b.T - near.T * wv))
            var, tr = (b.vol(K) * stress) ** 2 / b.atm_iv ** 2 * rem, b.T - near.T * wv
        sv, up, df = math.sqrt(max(var, 1e-12)), b.F / near.F, math.exp(-R * tr)
        return [df * b76(x * up, K, 1.0, sv, typ) for x in S]

    def intrinsic(bi, K, typ, S, wv):
        """The part of raw_val that is not time value: the discounted payoff on the leg's own forward."""
        b = books[bi]
        tr = near.T * (1 - wv) if bi == 0 else b.T - near.T * wv
        up, df = b.F / near.F, math.exp(-R * tr)
        return [df * (max(x * up - K, 0.0) if typ == "CE" else max(K - x * up, 0.0)) for x in S]

    def anchor(bi, K, typ, wv):
        """Scale on the leg's TIME value that makes its expected value at wv (on the density narrowed to wv) its
        price now, carried at the rate: the smile held by strike is not a martingale on its own, and the gap would read
        as free edge (it did on calendars). Only time value is scaled: scaling the whole price bent deep in-the-money
        legs at extreme prices, so a spread's legs stopped offsetting (an iron condor closed today showed a 2.8 lakh
        best case). Expiring near legs need none: the density is the smile's own."""
        if bi == 0 and wv >= 1:
            return 1.0
        key = (bi, K, typ, wv)
        if key not in fix_c:
            if wv not in den_c:
                den_c[wv] = _narrow(px, pr, near.F, wv)
            raw, intr = raw_val(bi, K, typ, den_c[wv], wv), intrinsic(bi, K, typ, den_c[wv], wv)
            ei = sum(p * v for p, v in zip(pr, intr))
            et = sum(p * (v - i) for p, v, i in zip(pr, raw, intr))
            tgt = books[bi].q[(K, typ)]["mid"] * math.exp(R * near.T * wv)
            fix_c[key] = min(max((tgt - ei) / et, 0.0), 3.0) if et > 1e-9 else 1.0
        return fix_c[key]

    def leg_val(bi, K, typ, S, wv, stress=1.0):
        a = anchor(bi, K, typ, wv)
        if a == 1.0:
            return raw_val(bi, K, typ, S, wv, stress)
        return [i + a * (x - i) for x, i in zip(raw_val(bi, K, typ, S, wv, stress), intrinsic(bi, K, typ, S, wv))]

    def liq(bi, K, typ):
        key = (bi, K, typ)
        if key not in liq_c:
            liq_c[key] = books[bi].liq(K, typ)
        return liq_c[key]

    def unit_pnl(legs, g, wv, stress=1.0):
        """Points per unit after the entry at the touch and half the spread out on every leg still open at wv; plus STT
        on long near legs that expire in the money. g: a grid name ('e' at expiry, 'h' at the exit) or a price list."""
        S = grids[g][0] if isinstance(g, str) else g
        out = [0.0] * len(S)
        for bi, K, typ, sg in legs:
            q = books[bi].q[(K, typ)]
            if isinstance(g, str):
                key = (g, bi, K, typ, stress if bi else 1.0)
                if key not in val_c:
                    val_c[key] = leg_val(bi, K, typ, S, wv, stress if bi else 1.0)
                v = val_c[key]
            else:
                v = leg_val(bi, K, typ, S, wv, stress if bi else 1.0)
            expiring = bi == 0 and wv >= 1
            entry = q["ask"] if sg > 0 else q["bid"]
            half = 0.0 if expiring else (q["ask"] - q["bid"]) / 2
            keep = 1 - CHARGES["stt_sell"] if (expiring and sg > 0) else 1.0
            out = [o + sg * (x * keep - entry) - abs(sg) * half for o, x in zip(out, v)]
        return out

    def worst(u, g):
        return -min(x for x, m in zip(u, grids[g][1]) if m) * lot

    rej = {"liquidity": 0, "capital": 0, "loss cap": 0, "costs": 0, "target": 0, "reward under risk": 0, "no live quotes": 0}
    cal_rej, tally = {}, {}                                           # tally: per kind, how many tried and why each was dropped
    found, short = {}, {}
    for kind, views, legs in structures(near, fars, gap):
        cal = any(bi for bi, *_ in legs)
        if not (view == "any" or (cal if view == "cal" else view in views)):
            continue
        naked_leg = undefined(legs)
        if naked_leg and not naked:
            continue
        slot = (kind, max(bi for bi, *_ in legs)) if view == "cal" else kind
        tk = tally.setdefault(kind, {"tried": 0, "why": {}})
        tk["tried"] += 1

        def no(why, _t=tk):
            rej[why] += 1
            _t["why"][why] = _t["why"].get(why, 0) + 1
            if cal:
                cal_rej[why] = cal_rej.get(why, 0) + 1
        if cal and not all(books[bi].quoted for bi, *_ in legs):
            no("no live quotes")                                      # a calendar is the gap between two prices: stale LTPs invent it
            continue
        L = [liq(bi, K, typ) for bi, K, typ, _ in legs]
        if not all(g for g, _, _ in L):
            no("liquidity")
            continue
        buy = sum(sg * books[bi].q[(K, t)]["ask"] for bi, K, t, sg in legs if sg > 0) * lot
        sell = sum(-sg * books[bi].q[(K, t)]["bid"] for bi, K, t, sg in legs if sg < 0) * lot

        def charges(wv, _legs=legs, _b=buy, _s=sell):
            """(per lot, fixed) charges: the entry, plus closing at mid every leg still open at wv."""
            op = [(bi, K, t, sg) for bi, K, t, sg in _legs if not (bi == 0 and wv >= 1)]
            eb = sum(-sg * books[bi].q[(K, t)]["mid"] for bi, K, t, sg in op if sg < 0) * lot
            es = sum(sg * books[bi].q[(K, t)]["mid"] for bi, K, t, sg in op if sg > 0) * lot
            return est_charges(_b + eb, _s + es, 0), est_charges(0, 0, len(_legs) + len(op))
        ce, fe = charges(1.0)
        ch, fh = charges(w)
        debit = buy - sell
        matched = all(abs(sg) == 1 for *_, sg in legs) and sum(sg for *_, sg in legs) == 0   # verticals, irons, condors
        if len(legs) > 1 and not cal and matched and not 0.02 * gap * lot < abs(debit):
            no("target")                                              # nothing to earn (or a crossed, stale quote)
            continue
        ue = unit_pnl(legs, "e", 1.0)
        we = max(worst(ue, "e"), debit) if cal else worst(ue, "e")
        if we <= 0:                                                   # a free lunch is a stale quote
            no("liquidity")
            continue
        uh = ue if at_exp else unit_pnl(legs, "h", w)
        per_lot, fixed = we + ce, fe
        if not at_exp:                                                # the worst of holding to expiry and closing at the exit
            wh = max(worst(uh, "h"), debit) if cal else worst(uh, "h")
            per_lot, fixed = max(per_lot, wh + ch), max(fe, fh)
        by_loss = int((loss - fixed) // per_lot) if loss is not None else 10 ** 9
        # ---- margin for one lot: now, and at its worst (expiry day, when the hold reaches it)
        sp = [{"strike": K, "option_type": t, "action": "BUY" if sg > 0 else "SELL", "qty_lots": abs(sg), "iv": 100 * books[bi].vol(K),
               "premium": books[bi].q[(K, t)]["mid"]} for bi, K, t, sg in legs]
        shorts = sum(-sg for *_, sg in legs if sg < 0)                # short lots per unit
        iv0 = 100 * near.atm_iv
        if not shorts:
            now_m = peak = debit
        else:
            now_m = max(nse_span.margin_estimate(sp, near.spot, iv0, near.dte, lot, symbol)["total"], debit)
            peak = now_m
            if exp_day:
                if cal:
                    naked = nse_span.margin_estimate([x for x in sp if x["action"] == "SELL"], near.spot, iv0, near.dte, lot, symbol)["total"]
                    peak = max(now_m, debit + naked)
                peak += ELM_EXPIRY * near.spot * lot * shorts
        by_cap = int((capital - fixed) // (peak + ch))
        by_liq = min(c // abs(sg) for (_, _, c), (*_, sg) in zip(L, legs))
        rt = ch + lot * sum(abs(sg) * (0.5 if (bi == 0 and at_exp) else 1.0) * (books[bi].q[(K, t)]["ask"] - books[bi].q[(K, t)]["bid"]) for bi, K, t, sg in legs)
        if by_liq < 1:
            no("liquidity")
            continue
        if risk == "cap":
            lots = min(by_loss, by_cap, by_liq)
            if lots < 1:
                no("loss cap" if by_loss < 1 else "capital")
                continue
            bound = "liquidity" if lots < min(by_loss, by_cap) else ("loss cap" if by_loss <= by_cap else "capital")
        else:                                                         # the stop: costs must leave it room, the capital sets the size
            by_cost = int((STOP_COST * loss - fh) // rt) if rt > 0 else by_cap
            lots = min(by_cap, by_liq, by_cost)
            if lots < 1:
                no("capital" if by_cap < 1 else "costs")
                continue
            bound = "liquidity" if lots == by_liq < min(by_cap, by_cost) else ("costs" if by_cost < by_cap else "capital")

        def rupees(v, _l=lots, _c=ch, _f0=fh):
            return [_l * (x * lot - _c) - _f0 for x in v]
        pnl = rupees(uh)
        body = pnl[:n]
        p_t = sum(p for p, x in zip(pr, body) if (x >= target if target is not None else x > 0))
        # more calls (or puts) bought than sold: no cap on the profit (a put's cap, the index at 0, is no use)
        open_up = not cal and any(sum(sg for _, _, t, sg in legs if t == typ) > 0 for typ in ("CE", "PE"))
        max_p = None if open_up else max(pnl)
        rec = {"kind": kind, "views": views, "legs": legs, "lots": lots, "pnl": pnl, "p_target": p_t, "max_profit": max_p,
               "max_loss": lots * per_lot + fixed, "capital": lots * (peak + ch) + fixed, "margin_now": lots * now_m,
               "grade": "good" if all(g == "good" for g, _, _ in L) else "ok", "cal": cal, "debit": lots * debit,
               "cost": lots * rt + fh, "rupees": rupees, "exit_all": charges(0.0), "bound": bound, "naked": naked_leg}
        if target is None and max_p is not None and max_p < (loss if risk == "stop" else rec["max_loss"]):
            no("reward under risk")                                   # no target: at least 1:1, else 99% odds of pennies win
            continue
        if p_t < 0.005:
            no("target")
            if max_p is not None and max_p > 0 and (slot not in short or max_p > short[slot]["max_profit"]):
                short[slot] = rec
            continue
        rec["ev"] = sum(p * x for p, x in zip(pr, body))
        rec["score"] = p_t - (LIQ["ok_pen"] if rec["grade"] == "ok" else 0)
        keep = found.setdefault(slot, [])
        keep.append(rec)
        keep.sort(key=lambda r: (-round(r["score"], 3), -r["ev"]))
        del keep[1 if risk == "cap" else STOP_TRY:]

    sdh = near.F * near.atm_iv * math.sqrt(near.T * w)
    # the lattice: log near forward over ±6 sd of the move to the exit, equal variance steps, flat ATM vol, no drift
    sh = max(sdh / near.F, 1e-5)
    dv = sh * sh / TOUCH_STEPS
    dx = math.sqrt(dv) / 2
    half = math.ceil(6 * sh / dx)
    cells = 2 * half + 1
    lat_S = [near.F * math.exp((j - half) * dx) for j in range(cells)]
    bw = int(5 * math.sqrt(dv) / dx) + 1
    ker = [math.exp(-0.5 * (d * dx + dv / 2) ** 2 / dv) for d in range(-bw, bw + 1)]
    ker = [k / sum(ker) for k in ker]
    for k in range(1, TOUCH_STEPS + 1):
        grids[f"L{k}"] = (lat_S, None)

    def paths(r, stop=None):
        """On the lattice: (mass absorbed at the target, at the stop, mass still open at the exit, the open mass's P&L
        summed, the open mass in profit). At each step the P&L closes every leg (mid less half the spread, all charges); the last step is the
        exit itself. Without a stop the first is the chance the target is touched at all before the exit."""
        ca, fa = r["exit_all"]
        mass = [0.0] * cells
        mass[half] = 1.0
        hit = stp = ev = 0.0
        for k in range(1, TOUCH_STEPS + 1):
            new = [0.0] * cells
            for i, m in enumerate(mass):
                if m < 1e-12:
                    continue
                for d, kv in enumerate(ker, i - bw):
                    if 0 <= d < cells:
                        new[d] += m * kv
            u = unit_pnl(r["legs"], f"L{k}", w * k / TOUCH_STEPS)
            pnl = r["rupees"](u) if k == TOUCH_STEPS else [r["lots"] * (x * lot - ca) - fa for x in u]
            for j, x in enumerate(pnl):
                if new[j] and (x >= T or (stop is not None and x <= -stop)):
                    if x >= T:
                        hit += new[j]
                    else:
                        stp += new[j]
                    new[j] = 0.0
            mass = new
        return hit, stp, sum(mass), sum(m * x for m, x in zip(mass, pnl)), sum(m for m, x in zip(mass, pnl) if x > 0)

    def first(r):
        """(target first, stop first, neither by the exit) with the stop and target watched continuously (gaps aside).
        Marked at mid less the exit costs, the P&L is a martingale under the option prices, so
        p_first * target - p_stop * stop + E[P&L; still open] = -round-trip costs: exact however close the levels sit.
        The lattice only supplies the open part, which a coarse step barely changes (the hits it misses between steps
        are what a discrete watch gets wrong)."""
        ca, fa = r["exit_all"]
        c0 = r["lots"] * (ca + lot * sum(abs(sg) * (books[bi].q[(K, t)]["ask"] - books[bi].q[(K, t)]["bid"]) for bi, K, t, sg in r["legs"])) + fa
        _h, stp, p_open, e_open, win = paths(r, loss)
        if target is None:                                            # no target: in profit at the exit without being stopped
            return win, stp, p_open - win
        pf = min(max((loss * (1 - p_open) - e_open - c0) / (target + loss), 0.0), 1 - p_open)
        return pf, 1 - p_open - pf, p_open

    if risk == "stop":                                                # rank each kind's best few on target-before-stop
        for slot, keep in found.items():
            for r in keep:
                r["p_first"], r["p_stop"], r["p_open"] = first(r)
                r["score"] = r["p_first"] - (LIQ["ok_pen"] if r["grade"] == "ok" else 0)
            keep[:] = _tiers(keep)
            if keep and keep[0]["p_first"] < 0.005:                    # stopped or stuck nearly every time
                rej["target"] += len(keep)
                keep.clear()
    found = {slot: keep[0] for slot, keep in found.items() if keep}

    # prices on the grid are near forwards at the exit; shown as spot: the basis left at the exit
    dsp = (near.spot / near.F) ** ((near.T - th) / near.T) if near.T > 0 else 1.0

    def out(r):
        pnl, order = r["pnl"], sorted(range(len(grid)), key=lambda i: grid[i])
        pts = [(grid[i] * dsp, pnl[i]) for i in order]

        def cross(level):
            return [a + (level - x) / (y - x) * (b - a) for (a, x), (b, y) in zip(pts, pts[1:]) if (x - level) * (y - level) < 0]
        lev = target if target is not None else 0.0                  # unlimited target: where it is in profit
        zones, lo = [], (None if pts[0][1] >= lev else False)
        for c in cross(lev):
            if lo is False:
                lo = c
            else:
                zones.append([None if lo is None else round(lo), round(c)])
                lo = False
        if lo is not False:
            zones.append([None if lo is None else round(lo), None])
        sd = max(sdh, near.F * 0.002)
        far_out = lambda x: x is None or abs(x - near.spot) > 4.5 * sd  # noqa: E731  (exercise STT bends deep ITM spreads, far beyond any move)
        zones = [[None if far_out(a) else a, None if far_out(b) else b] for a, b in zones if not (far_out(a) and far_out(b) and (a or 0) > near.spot)]
        ks = [K for _, K, _, _ in r["legs"]]
        kinks = set(ks)                                               # a fly's peak or a backspread's trough sits on a strike: keep it
        a, b = min(near.spot - 3 * sd, min(ks) - gap), max(near.spot + 3 * sd, max(ks) + gap)
        legs = []
        for bi, K, t, sg in r["legs"]:
            q, bk = books[bi].q[(K, t)], books[bi]
            legs.append({"action": "BUY" if sg > 0 else "SELL", "qty": abs(sg), "option_type": t, "strike": K, "expiry": bk.expiry, "far": bool(bi),
                         "price": round(q["ask"] if sg > 0 else q["bid"], 2), "iv": round(100 * (bk.iv.get(K) or bk.vol(K)), 2),
                         "spread_pct": round(100 * (q["ask"] - q["bid"]) / q["mid"], 2) if q["two"] else None, "oi": round(q["oi"]), "vol": round(q["vol"]),
                         "touch_lots": int((q["aq"] if sg > 0 else q["bq"]) // abs(sg)), "grade": liq(bi, K, t)[0]})
        o = {"kind": r["kind"], "views": list(r["views"]), "lots": r["lots"], "legs": legs, "calendar": r["cal"], "grade": r["grade"], "bound": r["bound"],
             "naked": r["naked"],
             "p_target": round(100 * r["p_target"], 1), "p_touch": round(100 * max(paths(r)[0], r["p_target"]), 1) if target is not None else None,
             "p_profit": round(100 * sum(p for p, x in zip(pr, pnl[:n]) if x > 0), 1),
             "max_profit": None if r["max_profit"] is None else round(r["max_profit"]), "max_loss": round(r["max_loss"]),
             "capital": round(r["capital"]), "margin_now": round(r["margin_now"]), "debit": round(r["debit"]), "cost": round(r["cost"]),
             "ev": round(sum(p * x for p, x in zip(pr, pnl[:n]))), "zones": zones, "breakevens": [round(x, 1) for x in cross(0)],
             "curve": [[round(grid[i] * dsp, 1), round(pnl[i])] for j, i in enumerate(i for i in order if a <= grid[i] * dsp <= b) if j % 3 == 0 or grid[i] in kinks]}
        if risk == "stop":
            o.update(p_first=round(100 * r["p_first"], 1), p_stop=round(100 * r["p_stop"], 1), p_open=round(100 * r["p_open"], 1), stop=round(loss))
        if r["cal"]:
            s = r["rupees"](unit_pnl(r["legs"], "h", w, IV_STRESS))[:n]
            o["p_target_iv"] = round(100 * sum(p for p, x in zip(pr, s) if (x >= target if target is not None else x > 0)), 1)
            o["max_profit_iv"] = round(max(s))
        return o

    ranked = _tiers(found.values()) if risk == "stop" else sorted(found.values(), key=lambda r: (-r["score"], -r["ev"]))
    recs = [out(r) for r in ranked[:TOP]]
    # every kind tried, best first: its best trade (the full card past the top few) or why each try was dropped
    more, kinds = [out(r) for r in ranked[TOP:]], []
    for i, r in enumerate(ranked):
        t = tally.pop(r["kind"], None)
        if t is not None:
            kinds.append({"kind": r["kind"], "tried": t["tried"], "why": t["why"], "best": i, "naked": r["naked"]})
    kinds += [{"kind": k, "tried": t["tried"], "why": t["why"], "best": None} for k, t in sorted(tally.items(), key=lambda kv: -kv[1]["tried"])]
    sh = [] if recs else [out(r) for r in sorted(short.values(), key=lambda r: -r["max_profit"])[:3]]
    return {"ok": True, "symbol": symbol, "spot": near.spot, "forward": round(near.F, 1), "expiry": near.expiry, "dte": round(near.dte, 2),
            "atm_iv": round(100 * near.atm_iv, 2), "sd": round(sdh), "sd_expiry": round(near.F * near.atm_iv * math.sqrt(near.T)), "lot": lot,
            "risk": risk, "hold": hold, "exit": label, "at_expiry": at_exp, "expiry_day": exp_day, "var_share": round(w, 4),
            "capital": capital, "target": target, "loss": loss, "view": view, "ceiling": round(100 * loss / (loss + target), 1) if target and loss else None,
            "recs": recs, "more": more, "kinds": kinds, "naked": naked, "band_pct": round(100 * math.log(band(1.0)[1] / near.F), 1), "short": sh, "far": [_far_summary(b, near, gap) for b in fars], "rejected": rej, "cal_rejected": cal_rej,
            "quoted": all(b.quoted for b in books)}
