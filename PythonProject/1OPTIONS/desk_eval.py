"""Pro-desk clues for the day's direction, tested on Kite's 1-minute index bars since 2018 (archive/minutes_kite/) and
NSE's daily closes incl. India VIX (archive/index_daily.csv).

    python3 desk_eval.py             # about a minute

Each clue gives a side (+1 up / -1 down) at a time it is known; the result is the index move on that side from the next
bar's open to a later open, in basis points of the day's open. t-statistics are on each date's SUM (a mean per date lets
the future weigh the days; see vwap_eval.py). 2018-2023 to look, 2024 on to judge. Before costs: the trend rule needs
~4 bp a trade just to pay for in-the-money options; futures pay ~5 bp in STT alone.

  GAP        the open vs yesterday's close, in day-sigmas (India VIX open / sqrt 252). Fade from the 09:16 or 09:20
             open: out after a close back at yesterday's close or as far the gap's way (equal odds with no pull), else
             15:15; "back N% first" is that race. Also: the gap filled (yesterday's close touched) by 15:15, vs what a random walk with
             how often price got as far from the open the gap's own way (the mirror: equal odds with no pull).
  VIXCHG     yesterday's India VIX close-to-close change (NSE's daily VIX open is about the previous close, so the
             overnight move cannot be read). Side = against the VIX move, 09:16 to 15:15.
  CLOSELOC   where yesterday closed in its range: top fifth = up, bottom fifth = down, 09:16 to 15:15.
  YDAY       yesterday's open-to-close sign, 09:16 to 15:15.
  MORNING    09:15 to 12:00 move beyond 0.3 day-sigma: same side 12:01 to 15:15 (does a morning trend carry on?).
  LEADLAG    every 5 minutes, the other index's last 15 minutes minus this one's (each in its own day-sigma), beyond 0.15:
             side = the other index's way (the laggard catches up?), 15 and 30 minutes.
"""
import math
import os
import statistics as st
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nse_archive as R  # noqa: E402
import nse_trend as T  # noqa: E402
import trend_eval as E  # noqa: E402

SPLIT = date(2024, 1, 1)
END = T.EXIT                                   # 15:15
NOON = 165                                     # 12:00


def stat(rows):
    """rows [(date, bp)] -> (n, mean bp, t on per-date sums, dates)."""
    if not rows:
        return 0, 0.0, 0.0, 0
    by = {}
    for d, x in rows:
        by[d] = by.get(d, 0.0) + x
    per = list(by.values())
    sd = st.pstdev(per) if len(per) > 2 else 0
    return len(rows), st.fmean(x for _, x in rows), (st.fmean(per) / (sd / math.sqrt(len(per))) if sd else 0.0), len(per)


def line(tag, rows):
    pre = [r for r in rows if r[0] < SPLIT]
    post = [r for r in rows if r[0] >= SPLIT]
    a, b = stat(pre), stat(post)
    yrs = {}
    for d, x in rows:
        yrs.setdefault(d.year, []).append(x)
    pos = sum(1 for v in yrs.values() if st.fmean(v) > 0)
    print(f"  {tag:44}{a[0]:>6} {a[1]:+6.2f} bp (t {a[2]:+5.1f})  |{b[0]:>6} {b[1]:+6.2f} bp (t {b[2]:+5.1f})   years up {pos}/{len(yrs)}")


def mv(g, a, b, s):
    a, b = min(a, len(g) - 1), min(b, len(g) - 1)
    return (g[b][0] - g[a][0]) * s / g[0][0] * 1e4


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def gap_trade(g, pc, sg, e0=1):
    """In at bar e0's open against the gap; out at the next open after a close back at yesterday's close (pc) or as far
    the gap's way (the mirror), else 15:15. -> (gap in day-sigmas at entry, bp, 1 back first / 0 mirror / None)."""
    ent = g[e0][0]
    gz = (ent - pc) / sg
    if gz == 0:
        return 0.0, 0.0, None
    s, mir, out, w = (-1 if gz > 0 else 1), 2 * ent - pc, g[END][0], None
    for k in range(e0, END):
        c = g[k][3]
        if (c - pc) * s >= 0:
            w, out = 1, g[k + 1][0]
            break
        if (c - mir) * s <= 0:
            w, out = 0, g[k + 1][0]
            break
    return gz, (out - ent) * s / g[0][0] * 1e4, w


def clues(sym, days, other, vixd, trend_side=None):
    mo_in, mo_out = [], []
    print(f"\n== {sym} ==   {'':40}2018-2023                    |  2024 on")
    gap, gapb, fill, vg, cl, yd, mo, ll15, ll30 = {}, [], [], [], [], [], [], [], []
    for i in range(1, len(days)):
        d, g, vix = days[i]
        pg = days[i - 1][1]
        sg = T.day_sigma(g[0][0], vix)
        pc = pg[-1][3]
        gz = (g[0][0] - pc) / sg
        for e0 in (1, 5):
            z, bp, w = gap_trade(g, pc, sg, e0)
            for lo, hi in ((0.1, 0.3), (0.3, 0.6), (0.6, 99)):
                if lo <= abs(z) < hi:
                    gap.setdefault((e0, lo, hi), []).append((d, bp, w))
        if abs(gz) >= 0.1:
            mir = 2 * g[0][0] - pc                              # as far from the open, the gap's own way
            hit = any((b[2] <= pc) if gz > 0 else (b[1] >= pc) for b in g[:END + 1])
            far = any((b[1] >= mir) if gz > 0 else (b[2] <= mir) for b in g[:END + 1])
            fill.append((d, hit, far))
        pv = vixd.get(days[i - 2][0]) if i >= 2 else None
        tv = vixd.get(days[i - 1][0])
        if pv and tv and pv[3] > 0 and tv[3] > 0:
            x = math.log(tv[3] / pv[3])
            if abs(x) >= 0.05:
                vg.append((d, mv(g, 1, END, -1 if x > 0 else 1)))
        h, lo_ = max(b[1] for b in pg), min(b[2] for b in pg)
        if h > lo_:
            loc = (pc - lo_) / (h - lo_)
            if loc >= 0.8 or loc <= 0.2:
                cl.append((d, mv(g, 1, END, 1 if loc >= 0.8 else -1)))
        if pc != pg[0][0]:
            yd.append((d, mv(g, 1, END, 1 if pc > pg[0][0] else -1)))
        m = (g[NOON][3] - g[0][0]) / sg
        if abs(m) >= 0.3:
            sd_ = 1 if m > 0 else -1
            mo.append((d, mv(g, NOON + 1, END, sd_)))
            if trend_side is not None:
                (mo_in if trend_side.get(d, [0] * T.N)[NOON] == sd_ else mo_out).append((d, mv(g, NOON + 1, END, sd_)))
        og = other.get(d)
        if og:
            osg = T.day_sigma(og[1][0][0], og[2])
            for k in range(15, 330, 5):
                if k >= len(og[1]) - 1 or k + 31 >= len(g):
                    break
                div = (og[1][k][3] - og[1][k - 15][3]) / osg - (g[k][3] - g[k - 15][3]) / sg
                if abs(div) >= 0.15:
                    s2 = 1 if div > 0 else -1
                    ll15.append((d, mv(g, k + 1, k + 16, s2)))
                    ll30.append((d, mv(g, k + 1, k + 31, s2)))
    for (e0, lo, hi), rows in sorted(gap.items()):
        ws = [r[2] for r in rows if r[2] is not None]
        line(f"GAP {'09:16' if e0 == 1 else '09:20'} {lo:g}-{hi:g} sigma, back {100 * st.fmean(ws):.0f}% first", [r[:2] for r in rows])
    for lab, part in (("2018-23", [f for f in fill if f[0] < SPLIT]), ("2024 on", [f for f in fill if f[0] >= SPLIT])):
        print(f"  GAP filled by 15:15 ({lab}): {100 * st.fmean(f[1] for f in part):.1f}%; as far the gap's way: {100 * st.fmean(f[2] for f in part):.1f}% ({len(part)} gaps)")
    line("VIXCHG against yesterday's VIX change >= 5%", vg)
    line("CLOSELOC yesterday's close in top / bottom 5th", cl)
    line("YDAY yesterday's open-to-close side", yd)
    line("MORNING 09:15-12:00 >= 0.3 sigma, then on", mo)
    if trend_side is not None:
        line("  ... the trend rule already in, same side", mo_in)
        line("  ... the trend rule not in that way", mo_out)
    line("LEADLAG laggard follows the other, 15 min", ll15)
    line("LEADLAG laggard follows the other, 30 min", ll30)


def main():
    vixd = {d: v for (d, ix), v in R.read_daily(HERE).items() if ix == "India VIX"}
    data = {s: E.load(s) for s in E.SYMS}
    for sym in E.SYMS:
        other = {d: (d, g, v) for d, g, v in data[T.PAIR[sym]]}
        days, tot = data[sym], E.all_votes(data[sym])
        otot = E.all_votes(data[T.PAIR[sym]])
        none = [0] * T.N
        side = {d: T.run(g, tot[d], otot.get(d, none), T.day_sigma(g[0][0], v))[1] for i, (d, g, v) in enumerate(days) if i >= 20}
        clues(sym, days, other, vixd, side)


if __name__ == "__main__":
    main()
