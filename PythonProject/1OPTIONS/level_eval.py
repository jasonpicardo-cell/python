"""Support and resistance: when the index comes back to a level, does it hold or break? Tested on Kite's 1-minute index
bars since 2018 (archive/minutes_kite/, from nse_archive.py --backfill-minutes 2018-01-01).

    python3 level_eval.py            # about 3 minutes

Levels, each known at the minute it is used (no look-ahead):
    PDH / PDL / PDC   yesterday's high, low, close          PWH / PWL   the last 5 sessions' high and low
    OPEN              today's 09:15 open                     ORH / ORL   the first 15 minutes' high and low (from 09:30)
    HOD / LOD         today's high / low so far (a retest)   SWH / SWL   1-minute swing highs / lows (15 bars each side)
    R100 / R500       round numbers (NIFTY 100 / 500, BANKNIFTY 500 / 1000)
    RANDOM            the control: 4 arbitrary prices a day, PDC +/- up to 1.5 day-sigma. A real level must beat this.

An approach: a 1-minute close within NEAR of a level after price had been at least AWAY from it on the same side.
At that close, two barriers +/- X from it: "break" = a close X beyond, through the level's side, comes first; "hold" = a
close X back. No barrier in 60 minutes (or by 15:15): the side the price ends on. With no levels in the market this is
a coin toss, so the break rate of RANDOM shows the test's own 50%. Sizes are in day-sigmas (India VIX open / sqrt 252 x
the open), so they scale with volatility: NEAR 0.05, AWAY 0.3, X 0.25 (about 10, 60 and 50 NIFTY points at VIX 12).

Then a model of the break chance (logistic regression on what a trader sees at the touch: level kind, touches today,
speed of the approach, the day's range so far, the trend rule's votes, time, other levels nearby, India VIX), fitted on
2018-2023 and judged on 2024 on. A trade on it: the side it favours, in at the next bar's open, out at the next open
after the barrier close (or 60 min / 15:15). Before costs; the trend rule needs ~4 bp a trade just to pay for options.
"""
import math
import os
import random
import statistics as st
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nse_trend as T  # noqa: E402
import trend_eval as E  # noqa: E402

NEAR, AWAY, X, H = 0.05, 0.30, 0.25, 60
FIRST, LAST = 5, 330                  # decisions from 09:20 to 14:45
SWING = 15
ROUND = {"NIFTY": (100, 500), "BANKNIFTY": (500, 1000)}
SPLIT = date(2024, 1, 1)
KINDS = ("PDH", "PDL", "PDC", "PWH", "PWL", "OPEN", "ORH", "ORL", "HOD", "LOD", "SWH", "SWL", "R100", "R500", "RANDOM")


def outcome(g, m, s, sg):
    """(1 break / 0 hold, exit bar index, timed out) from the close of bar m; s = +1 when the break is upward."""
    c0, end = g[m][3], min(m + H, T.EXIT, len(g) - 2)
    for j in range(m + 1, end + 1):
        d = (g[j][3] - c0) * s
        if d >= X * sg:
            return 1, j, False
        if d <= -X * sg:
            return 0, j, False
    return int((g[end][3] - c0) * s > 0), end, True


def day_events(sym, i, days, tot, rng):
    d, g, vix = days[i]
    sg = T.day_sigma(g[0][0], vix)
    pg = days[i - 1][1]
    static = [("PDH", max(b[1] for b in pg)), ("PDL", min(b[2] for b in pg)), ("PDC", pg[-1][3]),
              ("PWH", max(max(b[1] for b in x[1]) for x in days[i - 5:i])), ("PWL", min(min(b[2] for b in x[1]) for x in days[i - 5:i]))]
    static += [("RANDOM", pg[-1][3] + sg * rng.choice((-1, 1)) * rng.uniform(0.15, 1.5)) for _ in range(4)]
    r1, r5 = ROUND[sym]
    armed, touches, sw_hi, sw_lo, out = {}, {}, [], [], []
    hod, lod = g[0][1], g[0][2]
    vt = tot.get(d) or [0] * T.N
    for m in range(1, min(len(g) - 1, T.EXIT)):
        c = g[m][3]
        lv = static + [("OPEN", g[0][0])]
        if m >= 15:
            lv += [("ORH", max(b[1] for b in g[:15])), ("ORL", min(b[2] for b in g[:15]))]
        lv += [("HOD", hod), ("LOD", lod)]
        k = m - SWING
        if k >= SWING:
            win = g[k - SWING:m + 1]
            if g[k][1] >= max(b[1] for b in win):
                sw_hi = (sw_hi + [g[k][1]])[-3:]
            if g[k][2] <= min(b[2] for b in win):
                sw_lo = (sw_lo + [g[k][2]])[-3:]
        lv += [("SWH", v) for v in sw_hi] + [("SWL", v) for v in sw_lo]
        for step, kind in ((r1, "R100"), (r5, "R500")):
            b = math.floor(c / step) * step
            lv += [(kind, b), (kind, b + step)]
        for kind, L in lv:
            key = (kind, round(L, 2))
            dist = c - L
            side = 1 if dist < 0 else -1                # +1: the level is above (resistance), a break is upward
            if abs(dist) >= AWAY * sg:
                armed[key] = side
            elif abs(dist) < NEAR * sg and armed.get(key) == side and FIRST <= m <= LAST:
                armed[key] = None
                n = touches.get(key, 0)
                touches[key] = n + 1
                y, j, to = outcome(g, m, side, sg)
                near = sum(1 for k2, L2 in lv if k2 != kind and abs(L2 - L) < 2 * NEAR * sg)
                out.append({"d": d, "sym": sym, "m": m, "kind": kind, "side": side, "y": y, "j": j, "to": to,
                            "touch": n, "speed": (c - g[max(0, m - 15)][3]) * side / sg,
                            "rng": (hod - lod) / sg, "fromopen": (c - g[0][0]) * side / sg, "votes": vt[m] * side,
                            "tod": m / T.N, "near": near, "vix": vix, "ext": int(L >= hod if side > 0 else L <= lod),
                            "ent": g[m + 1][0], "exi": g[min(j + 1, len(g) - 1)][0], "open": g[0][0]})
        hod, lod = max(hod, g[m][1]), min(lod, g[m][2])
    return out


def events(sym):
    days = E.load(sym)
    tot = E.all_votes(days)
    rng = random.Random(7)
    ev = []
    for i in range(5, len(days)):
        ev += day_events(sym, i, days, tot, rng)
    return ev


def tstat(xs, p=0.5):
    n = len(xs)
    return (sum(xs) / n - p) / math.sqrt(p * (1 - p) / n) if n else 0.0


def table(ev):
    print(f"{'level':7}{'approaches':>11}{'break % pre-2024':>18}{'break % 2024 on':>17}{'t vs 50%':>10}{'vs RANDOM':>11}")
    rand = [e["y"] for e in ev if e["kind"] == "RANDOM"]
    rb = sum(rand) / len(rand)
    for k in KINDS:
        a = [e["y"] for e in ev if e["kind"] == k and e["d"] < SPLIT]
        b = [e["y"] for e in ev if e["kind"] == k and e["d"] >= SPLIT]
        if not a or not b:
            continue
        allk = a + b
        print(f"{k:7}{len(allk):>11}{100 * sum(a) / len(a):>17.1f}%{100 * sum(b) / len(b):>16.1f}%{tstat(allk):>10.1f}"
              f"{tstat(allk, rb):>11.1f}")


FEATS = ("touch", "speed", "rng", "fromopen", "votes", "tod", "near", "vix", "ext", "side")


def xrow(e):
    x = [1.0] + [float(e[f]) for f in FEATS] + [float(e["kind"] == k) for k in KINDS[:-1]]
    x[1] = min(x[1], 4.0)
    return x


def fit(X_, y, l2=1.0):
    """Logistic regression by Newton steps on standardised inputs (numpy)."""
    import numpy as np
    A, t = np.asarray(X_, float), np.asarray(y, float)
    mu, sd = A.mean(0), A.std(0)
    mu[0], sd[0] = 0.0, 1.0
    sd[sd == 0] = 1.0
    Z = (A - mu) / sd
    w = np.zeros(A.shape[1])
    np.seterr(all="ignore")                          # macOS Accelerate's matmul raises spurious warnings; w is checked
    for _ in range(30):
        q = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (q - t) + l2 * w
        Hm = (Z * (q * (1 - q))[:, None]).T @ Z + l2 * np.eye(len(w))
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    assert np.isfinite(w).all()
    names = ["const", *FEATS, *KINDS[:-1]]
    fit.coef = sorted(zip(names, w), key=lambda x: -abs(x[1]))
    return lambda r: float(1 / (1 + np.exp(-(((np.asarray(r) - mu) / sd) @ w))))


def auc(p, y):
    pos = [a for a, t in zip(p, y) if t]
    neg = [a for a, t in zip(p, y) if not t]
    allp = sorted((a, t) for a, t in zip(p, y))
    rank, rs = 1, 0.0
    i = 0
    while i < len(allp):
        j = i
        while j < len(allp) and allp[j][0] == allp[i][0]:
            j += 1
        r = (rank + rank + j - i - 1) / 2
        rs += r * sum(1 for k in range(i, j) if allp[k][1])
        rank += j - i
        i = j
    return (rs - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def dedupe(ev):
    """One approach per index, minute and side (levels close together count once, with 'near' > 0)."""
    seen, out = set(), []
    for e in ev:
        k = (e["sym"], e["d"], e["m"], e["side"])
        if k not in seen and e["kind"] != "RANDOM":
            seen.add(k)
            out.append(e)
    return out


def model(ev):
    ev = dedupe(ev)
    tr = [e for e in ev if e["d"] < SPLIT]
    te = [e for e in ev if e["d"] >= SPLIT]
    f = fit([xrow(e) for e in tr], [e["y"] for e in tr])
    p = [f(xrow(e)) for e in te]
    y = [e["y"] for e in te]
    base = sum(e["y"] for e in tr) / len(tr)
    bs = st.fmean((a - t) ** 2 for a, t in zip(p, y))
    b0 = st.fmean((base - t) ** 2 for t in y)
    print(f"\nModel of the break chance, fitted 2018-2023 ({len(tr)} approaches), judged 2024 on ({len(te)}):")
    print(f"  AUC {auc(p, y):.3f} (0.5 = no skill)   Brier {bs:.4f} vs {b0:.4f} for the base rate {100 * base:.1f}%"
          f"   skill {100 * (1 - bs / b0):+.2f}%")
    order = sorted(range(len(p)), key=lambda i: p[i])
    print("  strongest inputs (standardised):", ", ".join(f"{k} {v:+.3f}" for k, v in fit.coef[:6]))
    print("  by tenth of the predicted chance:  predicted -> happened")
    for q in range(10):
        idx = order[q * len(order) // 10:(q + 1) * len(order) // 10]
        print(f"    {100 * st.fmean(p[i] for i in idx):5.1f}% -> {100 * st.fmean(y[i] for i in idx):5.1f}%   ({len(idx)})")
    for thr in (0.55, 0.60, 0.65):
        by = {}
        for e, a in zip(te, p):
            if a >= thr or a <= 1 - thr:
                s = e["side"] * (1 if a >= thr else -1)
                by.setdefault((e["sym"], e["d"]), []).append((e["exi"] - e["ent"]) * s / e["open"] * 1e4)
        flat = [x for v in by.values() for x in v]
        per = [sum(v) for v in by.values()]
        t = st.fmean(per) / (st.pstdev(per) / math.sqrt(len(per))) if len(per) > 2 and st.pstdev(per) else 0
        print(f"  trade it at {100 * thr:.0f}% / {100 - 100 * thr:.0f}%: {len(flat)} trades, {st.fmean(flat) if flat else 0:+.2f} bp a trade"
              f" before costs, t {t:.1f} on {len(per)} dates")


def main():
    global NEAR, AWAY, X
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=X, help="barrier, day-sigmas")
    ap.add_argument("--near", type=float, default=NEAR)
    ap.add_argument("--away", type=float, default=AWAY)
    a = ap.parse_args()
    NEAR, AWAY, X = a.near, a.away, a.x
    print(f"NEAR {NEAR}  AWAY {AWAY}  X {X} day-sigma")
    ev = []
    for sym in E.SYMS:
        e = events(sym)
        print(f"\n== {sym}: {len(e)} approaches ==")
        table(e)
        ev += e
    model(ev)


if __name__ == "__main__":
    main()
