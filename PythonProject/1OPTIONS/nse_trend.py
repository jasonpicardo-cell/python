"""Trend rule: five trend followers vote on 1-minute index bars; four agreeing open a trend, a stop or a trail ends it.

The only direction read in this repo with an edge on nine years of data (trend_eval.py, Nifty; Bank Nifty is weaker).
Everything is decided on CLOSED 1-minute bars and filled at the next bar's open, live and in the backtest alike: both
run the functions below, so the live call and the tested one cannot drift apart.

Votes (+1 up, -1 down, 0 none): every one of them is read at every 1-minute close, on 1-minute bars only (2026-12-14,
Jason's request; the first version read 5 and 15-minute bars inside and did no better: trend_eval.py)
  band   price has left the range it usually covers by this time (14-session mean |move from the open|, stretched from the
         open or yesterday's close); ends when it falls back to the band or the day's average price.
  h60    close beyond the last 60 bars; ends beyond the other side's last 30.
  h120   the same over 120 / 60 bars.
  ema    EMA 45 against EMA 105, carried over from the sessions before.
  macd   MACD 240 / 520 / 180 against its signal line, carried over too. (12 / 26 / 9 on 1-minute bars is a coin flip.)
Entry    |sum| >= 4 and the other index's sum at least 1 the same way, 09:45 to 14:45.
Exit     a 1-minute close 0.25 day-sigmas against the entry, or 0.6 back from the best price; the votes turning to 3 the
         other way; 15:15. A day-sigma is India VIX's open / sqrt(252) x the day's open.
Re-entry the same way only after the sum has dropped under 2.
"""
import math
import time

IST, OPEN, N = 19800, 555, 375
BAND_DAYS, START = 14, 30
NEED, OTHER, REARM = 4, 1, 2
STOP, TRAIL = 0.25, 0.60
LAST_ENTRY, EXIT = 330, 360             # 14:45, 15:15
VOTERS = ("band", "h60", "h120", "ema", "macd")
DON = {"h60": (60, 30), "h120": (120, 60)}
EMAS, SIGNAL = (45, 105, 240, 520), 180
NAMES = {"band": "outside the day's usual range", "h60": "60-bar breakout", "h120": "120-bar breakout", "ema": "EMA 45/105", "macd": "MACD 240/520/180"}
ITM = 300                               # the contract: this many points in the money (at the money, decay and costs ate it all)
# trend_eval.py on 2018-01-01 to 2026-12-11; bp of the index, filled at the next bar's open, before costs. opt_pts: a model.
# real: net points a trade on the trades that fall in the recorded chains (replay/, Nov-Dec 2026) at their bid / ask; its
# standard error is about 20 points on NIFTY and 37 on BANKNIFTY, so it neither proves nor disproves the model
TESTED = {"NIFTY": {"win": 44, "avg_win": 41, "avg_loss": 23, "bp": 4.8, "t": 5.8, "since22": 4.9, "opt_pts": 4.0, "real": [18, -5.7]},
          "BANKNIFTY": {"win": 38, "avg_win": 53, "avg_loss": 25, "bp": 4.7, "t": 4.8, "since22": 2.7, "opt_pts": None, "real": [18, 5.8]}}
PAIR = {"NIFTY": "BANKNIFTY", "BANKNIFTY": "NIFTY"}


def _sgn(x):
    return (x > 0) - (x < 0)


def grid(bars):
    """One session's bars -> [(o, h, l, c)] per minute from 09:15 to its last bar (a missing minute repeats the last
    close). Accepts dicts or (t, o, h, l, c) rows. [] when the session does not start with a usable bar."""
    out = []
    for b in bars:
        t, o, h, lo, c = (b["t"], b["o"], b["h"], b["l"], b["c"]) if isinstance(b, dict) else b[:5]
        k = int((t + IST) % 86400 // 60) - OPEN
        if not 0 <= k < N or k < len(out):
            continue
        while len(out) < k:
            p = out[-1][3] if out else o
            out.append((p, p, p, p))
        out.append((o, h, lo, c))
    return out


def split_days(bars):
    """Bars of several sessions -> [(day number, grid)], oldest first."""
    by = {}
    for b in bars:
        by.setdefault(int(((b["t"] if isinstance(b, dict) else b[0]) + IST) // 86400), []).append(b)
    return [(d, g) for d, g in ((d, grid(sorted(v, key=lambda b: b["t"] if isinstance(b, dict) else b[0])))
                                for d, v in sorted(by.items())) if g]


def _step(e, c):
    """(EMA 45, 105, 240, 520, MACD signal) after one more 1-minute close."""
    if e is None:
        return (c,) * len(EMAS) + (0.0,)
    x = [v + 2 / (n + 1) * (c - v) for v, n in zip(e, EMAS)]
    return (*x, e[-1] + 2 / (SIGNAL + 1) * (x[2] - x[3] - e[-1]))


def ema_seed(days, seed=None):
    """The averages after the given complete sessions."""
    e = seed
    for g in days:
        for b in g:
            e = _step(e, b[3])
    return e


def band_sigma(days):
    """Mean |close / open - 1| at each minute over the last 14 sessions, or None when there are fewer."""
    days = days[-BAND_DAYS:]
    if len(days) < BAND_DAYS:
        return None
    return [sum(abs(g[min(m, len(g) - 1)][3] / g[0][0] - 1) for g in days) / BAND_DAYS for m in range(N)]


def votes(g, prev_close, sig, seed):
    """-> ({voter: [vote per minute]}, {voter: (level that turns it up, level that turns it down)} at the last bar)."""
    n, O = len(g), g[0][0]
    H, L, C = [b[1] for b in g], [b[2] for b in g], [b[3] for b in g]
    V, lv = {k: [0] * n for k in VOTERS}, {}
    if sig:
        top, bot, p, cum = max(O, prev_close or O), min(O, prev_close or O), 0, 0.0
        for m in range(n):
            cum += (H[m] + L[m] + C[m]) / 3
            if m >= START - 1:
                avg, up, dn = cum / (m + 1), top * (1 + sig[m]), bot * (1 - sig[m])
                if (p > 0 and C[m] < max(up, avg)) or (p < 0 and C[m] > min(dn, avg)):
                    p = 0
                if p == 0:
                    p = 1 if C[m] > up else -1 if C[m] < dn else 0
            V["band"][m] = p
        nx = min(N - 1, max(START - 1, n))
        lv["band"] = (top * (1 + sig[nx]), bot * (1 - sig[nx]))
    for k, (ln, ex) in DON.items():
        p = 0
        for m in range(ex, n):
            if (p > 0 and C[m] < min(L[m - ex:m])) or (p < 0 and C[m] > max(H[m - ex:m])):
                p = 0
            if p == 0 and m >= ln:
                p = 1 if C[m] > max(H[m - ln:m]) else -1 if C[m] < min(L[m - ln:m]) else 0
            V[k][m] = p
        if n >= ln:
            lv[k] = (max(H[n - ln:]), min(L[n - ln:]))           # what the next close is compared with
    e = seed
    for m in range(n):
        e = _step(e, C[m])
        V["ema"][m] = _sgn(e[0] - e[1]) if m >= 14 else 0
        V["macd"][m] = _sgn(e[2] - e[3] - e[4])
    if e:
        a = [2 / (x + 1) for x in EMAS]                          # the next close that makes each pair equal
        x = (e[1] * (1 - a[1]) - e[0] * (1 - a[0])) / (a[0] - a[1])
        y = (e[4] - e[2] * (1 - a[2]) + e[3] * (1 - a[3])) / (a[2] - a[3])
        lv["ema"], lv["macd"] = (x, x), (y, y)
    return V, lv


def total(V):
    return [sum(v) for v in zip(*(V[k] for k in VOTERS))]


def day_sigma(open_px, vix):
    return open_px * vix / 100 / math.sqrt(252)


def run(g, tot, oth, sg, stop=STOP, trail=TRAIL, need=NEED, other=OTHER):
    """The trades of one session: ([trade], side per minute as known at its close). A trade is a dict with the entry
    minute m (its fill bar), px (that bar's open; None until it exists), side, best, stop; and when closed x (exit
    minute), out, why. The last one has no `x` while it is open."""
    n, trades, side, t, arm = len(g), [], [], None, 0
    for m in range(n):
        x = tot[m]
        ox = oth[m] if m < len(oth) else 0
        if t and t["m"] <= m and m < EXIT:
            p = t["side"]
            if t["px"] is None:
                t["px"] = t["best"] = g[m][0]
            t["stop"] = max((t["px"] - p * stop * sg) * p, (t["best"] - p * trail * sg) * p) * p
            why = None
            if (g[m][3] - t["stop"]) * p <= 0:
                why = "trail" if (t["stop"] - t["px"]) * p > -stop * sg + 1e-9 else "stop"
            elif x * p <= 1 - need:
                why = "votes turned"
            elif m == EXIT - 1:
                why = "15:15"
            if why:
                t.update(x=m + 1, out=g[m + 1][0] if m + 1 < n else None, why=why)
                t, arm = None, p
            else:
                t["best"] = max(t["best"], g[m][1]) if p > 0 else min(t["best"], g[m][2])
                t["stop"] = max((t["px"] - p * stop * sg) * p, (t["best"] - p * trail * sg) * p) * p
        if arm and x * arm < REARM:
            arm = 0
        if t is None and START <= m < LAST_ENTRY and abs(x) >= need and ox * _sgn(x) >= other and _sgn(x) != arm:
            t = {"m": m + 1, "side": _sgn(x), "px": g[m + 1][0] if m + 1 < n else None, "best": None, "stop": None, "votes": x}
            t["best"] = t["px"]
            if t["px"] is not None:
                t["stop"] = t["px"] - t["side"] * stop * sg
            trades.append(t)
        side.append(t["side"] if t else 0)
    return trades, side


def trigger(V, lv, way):
    """The price beyond which NEED voters would agree that way at their next read: {"px", "now": votes already that way}."""
    xs, have = [], 0
    for k in VOTERS:
        if V[k] and V[k][-1] == way:
            have += 1
            xs.append(-math.inf)
        elif k in lv:
            xs.append(lv[k][0 if way > 0 else 1] * way)
    xs.sort()
    if len(xs) < NEED:
        return {"px": None, "now": have}
    v = xs[NEED - 1]
    return {"px": None if v == -math.inf else v * way, "now": have}


def read(bars, other_bars, vix, now=None):
    """The live read of one index from 1-minute bars of today and at least 15 earlier sessions (and the other index's).
    Bars still forming are dropped. Prices only; the server adds the contract."""
    now = now or time.time()
    today = int((now + IST) // 86400)
    res = []
    for bs in (bars, other_bars):
        ds = split_days([b for b in bs or [] if b["t"] + 60 <= now])
        old, cur = [g for d, g in ds if d < today], next((g for d, g in ds if d == today), None)
        if not cur:
            res.append(None)
            continue
        V, lv = votes(cur, old[-1][-1][3] if old else None, band_sigma(old), ema_seed(old))
        res.append((cur, V, lv, total(V), len(old)))
    a, b = res
    if not a:
        return {"ok": False, "msg": "no closed bar today yet"}
    if a[4] < BAND_DAYS or not vix:
        return {"ok": False, "msg": f"history not loaded ({a[4]} of {BAND_DAYS} sessions)" if vix else "no India VIX yet"}
    g, V, lv, tot, _n = a
    oth = b[3] if b else []
    sg = day_sigma(g[0][0], vix)
    trades, side = run(g, tot, oth, sg)
    t0 = today * 86400 - IST + OPEN * 60
    for t in trades:
        t["t"] = t0 + t["m"] * 60
        if "x" in t:
            t["xt"] = t0 + t["x"] * 60
        end = t.get("out") if "x" in t else g[-1][3]
        t["pts"] = None if t["px"] is None or end is None else round((end - t["px"]) * t["side"], 2)
    m = len(g) - 1
    return {"ok": True, "bar": t0 + m * 60, "min": m, "side": side[-1], "votes": {k: V[k][-1] for k in VOTERS}, "total": tot[-1],
            "other": oth[m] if m < len(oth) else (oth[-1] if oth else 0), "sigma": sg, "stop_pts": STOP * sg, "trail_pts": TRAIL * sg,
            "close": g[-1][3], "trades": trades, "up": trigger(V, lv, 1), "down": trigger(V, lv, -1),
            "window": START <= m < LAST_ENTRY, "done": m >= LAST_ENTRY and not side[-1]}
