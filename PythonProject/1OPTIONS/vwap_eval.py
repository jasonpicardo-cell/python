"""Distance from VWAP: does NIFTY / BANKNIFTY move back towards its VWAP or further away? Kite 1-minute index bars since
2018 (archive/minutes_kite/), the page's equal-weight VWAP (nse_autotrade.vwap_bands, twin of _vwapBands), read from the
09:20 close (the first 5 bars) to 14:45, every 5 minutes.

    python3 vwap_eval.py             # about a minute

Distance is measured two ways: in day-sigmas (India VIX open / sqrt 252 x the open) and in the VWAP band's own sigma
(the bands drawn on the chart). At each read:
  * first passage: barriers +/- X day-sigma from the close; "towards" = the barrier on VWAP's side is closed beyond first
    (60 minutes / 15:15 max, else the side it ends on). With no pull either way this is 50% (a random walk gives 50%).
  * the move towards VWAP over 15 / 30 / 60 minutes, in at the next bar's open, out at an open, in basis points of the
    day's open. t-statistics are on each date's SUM (reads within a day overlap; a mean per date weights days by their future).
Periods: 2018-2023 to look, 2024 on to judge. A model of the "towards" chance (distance, band sigma, time, VWAP slope,
the trend rule's votes, the day's range so far, distance from the open) is fitted on the first and judged on the second.
The trend rule needs ~4 bp a trade before costs just to pay for in-the-money options.
"""
import math
import os
import statistics as st
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nse_autotrade as A  # noqa: E402
import nse_trend as T  # noqa: E402
import trend_eval as E  # noqa: E402

FIRST, LAST, EVERY = 5, 330, 5
X, H = 0.25, 60
HOR = (15, 30, 60)
SPLIT = date(2024, 1, 1)
DB = (0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 99)          # day-sigma buckets
ZB = (0, 0.5, 1.0, 1.5, 2.0, 2.5, 99)                 # band-sigma buckets
TB = ((5, 45, "09:20-10:00"), (45, 165, "10:00-12:00"), (165, 270, "12:00-13:45"), (270, 331, "13:45-14:45"))


def first_passage(g, m, s, sg, x=X):
    """1 when a close x*sg towards side s comes before one x*sg the other way (60 min / 15:15 max, else the end side)."""
    c0, end = g[m][3], min(m + H, T.EXIT, len(g) - 2)
    for j in range(m + 1, end + 1):
        d = (g[j][3] - c0) * s
        if d >= x * sg:
            return 1
        if d <= -x * sg:
            return 0
    return int((g[end][3] - c0) * s > 0)


def day_reads(sym, d, g, vix, votes=None, x=X):
    sg = T.day_sigma(g[0][0], vix)
    vw, sd = A.vwap_bands([{"h": b[1], "l": b[2], "c": b[3]} for b in g])
    out, hi, lo = [], g[0][1], g[0][2]
    for m in range(len(g) - 1):
        hi, lo = max(hi, g[m][1]), min(lo, g[m][2])
        if not (FIRST <= m <= LAST and m % EVERY == 0) or m + 2 >= len(g):
            continue
        c, dist = g[m][3], g[m][3] - vw[m]
        if dist == 0:
            continue
        s = -1 if dist > 0 else 1                              # +1: VWAP is above, towards = up
        r = {"sym": sym, "d": d, "m": m, "s": s, "dsig": abs(dist) / sg, "z": abs(dist) / sd[m] if sd[m] else 0.0,
             "y": first_passage(g, m, s, sg, x), "slope": (vw[m] - vw[max(0, m - 15)]) * s / sg,
             "votes": (votes[m] if votes else 0) * s, "rng": (hi - lo) / sg, "fromopen": (c - g[0][0]) * s / sg, "tod": m / T.N}
        for h in HOR:
            e = min(m + 1 + h, T.EXIT, len(g) - 1)
            r[f"f{h}"] = (g[e][0] - g[m + 1][0]) * s / g[0][0] * 1e4
        out.append(r)
    return out


def reads(sym, x=X):
    days = E.load(sym)
    tot = E.all_votes(days)
    out = []
    for d, g, vix in days:
        out += day_reads(sym, d, g, vix, tot.get(d), x)
    return out


def per_date_t(rs, key):
    """(mean per read, t on per-date SUMS, dates). Not the mean of per-date means: how many far reads a day has depends on
    whether price later stays far, so per-date means weight days by their future (a random walk then shows +9 bp)."""
    by = {}
    for r in rs:
        by.setdefault((r["sym"], r["d"]), []).append(r[key])
    per = [sum(v) for v in by.values()]
    mean = st.fmean(r[key] for r in rs) if rs else 0.0
    if len(per) < 3 or not st.pstdev(per):
        return mean, 0.0, len(per)
    return mean, st.fmean(per) / (st.pstdev(per) / math.sqrt(len(per))), len(per)


def bucket_table(rs, field, edges, label):
    print(f"\n  by distance in {label}        towards first        towards over 30 min, bp (t)          60 min, bp (t)")
    print(f"  {'':14}{'n':>7}{'2018-23':>10}{'2024 on':>9}{'2018-23':>17}{'2024 on':>17}{'2018-23':>16}{'2024 on':>15}")
    for a, b in zip(edges, edges[1:]):
        sub = [r for r in rs if a <= r[field] < b]
        if len(sub) < 50:
            continue
        pre = [r for r in sub if r["d"] < SPLIT]
        post = [r for r in sub if r["d"] >= SPLIT]
        cells = []
        for part in (pre, post):
            cells.append(f"{100 * st.fmean(r['y'] for r in part):.1f}%" if part else "-")
        f = []
        for k in ("f30", "f60"):
            for part in (pre, post):
                m, t, _ = per_date_t(part, k) if part else (0, 0, 0)
                f.append(f"{m:+.2f} ({t:+.1f})")
        rng_ = f"{a:g}-{b:g}" if b < 99 else f"{a:g}+"
        print(f"  {rng_:14}{len(sub):>7}{cells[0]:>10}{cells[1]:>9}{f[0]:>17}{f[1]:>17}{f[2]:>16}{f[3]:>15}")


def time_table(rs):
    print("\n  far from VWAP (>= 0.35 day-sigma) by time of day:   towards first   30 min bp (t), 2018-23 | 2024 on")
    for a, b, lab in TB:
        sub = [r for r in rs if a <= r["m"] < b and r["dsig"] >= 0.35]
        pre = [r for r in sub if r["d"] < SPLIT]
        post = [r for r in sub if r["d"] >= SPLIT]
        if not pre or not post:
            continue
        m1, t1, _ = per_date_t(pre, "f30")
        m2, t2, _ = per_date_t(post, "f30")
        print(f"  {lab:13}{len(sub):>7}   {100 * st.fmean(r['y'] for r in pre):5.1f}% | {100 * st.fmean(r['y'] for r in post):5.1f}%"
              f"   {m1:+.2f} ({t1:+.1f}) | {m2:+.2f} ({t2:+.1f})")


FEATS = ("dsig", "z", "slope", "votes", "rng", "fromopen", "tod")


def model(rs):
    import numpy as np
    np.seterr(all="ignore")                              # macOS Accelerate's matmul raises spurious warnings; w is checked
    tr = [r for r in rs if r["d"] < SPLIT]
    te = [r for r in rs if r["d"] >= SPLIT]

    def X_(part):
        a = np.array([[1.0] + [min(float(r[f]), 6.0) for f in FEATS] for r in part])
        return a
    A_, t = X_(tr), np.array([r["y"] for r in tr], float)
    mu, sd = A_.mean(0), A_.std(0)
    mu[0], sd[0] = 0.0, 1.0
    Z = (A_ - mu) / sd
    w = np.zeros(Z.shape[1])
    for _ in range(30):
        q = 1 / (1 + np.exp(-Z @ w))
        step = np.linalg.solve((Z * (q * (1 - q))[:, None]).T @ Z + np.eye(len(w)), Z.T @ (q - t) + w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    assert np.isfinite(w).all()
    p = 1 / (1 + np.exp(-((X_(te) - mu) / sd) @ w))
    y = np.array([r["y"] for r in te], float)
    base = t.mean()
    bs, b0 = float(((p - y) ** 2).mean()), float(((base - y) ** 2).mean())
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    auc = (ranks[y == 1].sum() - (y == 1).sum() * ((y == 1).sum() + 1) / 2) / ((y == 1).sum() * (y == 0).sum())
    print(f"\n  model of 'towards first', fitted 2018-2023 ({len(tr)} reads), judged 2024 on ({len(te)}):")
    print(f"    AUC {auc:.3f} (0.5 = none)   Brier skill {100 * (1 - bs / b0):+.2f}% vs the base rate {100 * base:.1f}%")
    print("    inputs (standardised):", ", ".join(f"{k} {v:+.3f}" for k, v in sorted(zip(("const",) + FEATS, w), key=lambda x: -abs(x[1]))))
    for q in range(5):
        idx = order[q * len(order) // 5:(q + 1) * len(order) // 5]
        part = [te[i] for i in idx]
        m30, t30, _ = per_date_t(part, "f30")
        print(f"    fifth {q + 1}: predicted {100 * p[idx].mean():5.1f}% -> {100 * y[idx].mean():5.1f}%   towards over 30 min {m30:+.2f} bp (t {t30:+.1f})")


def main():
    global X
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=X, help="first-passage barrier, day-sigmas")
    X = ap.parse_args().x
    allr = []
    for sym in E.SYMS:
        rs = reads(sym, X)
        allr += rs
        print(f"\n== {sym}: {len(rs)} reads, barrier {X} day-sigma; towards first = back to VWAP's side ==")
        bucket_table(rs, "dsig", DB, "day-sigma")
        bucket_table(rs, "z", ZB, "band sigma")
        time_table(rs)
        model(rs)


if __name__ == "__main__":
    main()
