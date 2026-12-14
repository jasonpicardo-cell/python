"""Backtest of the trend rule (nse_trend.py, the same functions the live server runs) on Kite's 1-minute index bars.

    python3 nse_archive.py --backfill-minutes 2018-01-01   # once: the bars, into archive/minutes_kite/
    python3 trend_eval.py                                  # everything, about 4 minutes
    python3 trend_eval.py --quick                          # the shipped rule by period and year only

  * The shipped rule by period and by year, in basis points of the open, filled at the next bar's open. t-statistics are on
    one figure per date (a day's trades are not independent).
  * Walk-forward: each year trades the setting that was best on the years before it.
  * Two controls. "No-trend world": every minute's move gets a random sign, so nothing trends and the rule must make zero;
    anything else is a bug in the test. "Random side": the real market, the rule's entry times and exits, a coin for the side.
  * Option trades, modelled: Black-Scholes at India VIX (constant IV), charges from nse_trade.est_charges, and the bid-ask
    spread measured on 12 recorded days, 11 Nov to 11 Dec 2026 (book_ticks/). A model, not fills: on the 18 NIFTY trades that
    fall in the recorded chains (300 points in the money) the real quotes gave -6 points a trade against the model's -3, with a
    standard error near 20.
The rule was picked after looking at every year here, so the walk-forward figure is the fair one, and only sessions after
14 Dec 2026 (replay/_trend_log.jsonl, written live with real bid / ask) are truly unseen.
"""
import argparse
import itertools
import math
import os
import random
import statistics as st
import sys
from datetime import date, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import drive_eval as D  # noqa: E402
import nse_archive as R  # noqa: E402
import nse_trade as NT  # noqa: E402
import nse_trend as T  # noqa: E402

SYMS = ("NIFTY", "BANKNIFTY")
PERIODS = (("2018-21", date(2018, 1, 1), date(2022, 1, 1)), ("2022-23", date(2022, 1, 1), date(2024, 1, 1)),
           ("2024 on", date(2024, 1, 1), date(2100, 1, 1)))
LOT = {"NIFTY": 65, "BANKNIFTY": 30}
# bid-ask spread in points by how far in the money the strike is, NIFTY, 12 recorded days
SPREAD = ((-200, 0.20), (-100, 0.25), (0, 0.35), (100, 0.45), (200, 0.65), (300, 0.90), (400, 1.25))


def load(sym, root=HERE):
    """[(date, grid, vix open)] of the full sessions."""
    vix = {d: v[0] for (d, ix), v in R.read_daily(root).items() if ix == "India VIX" and v[0] > 0}
    out, last = [], 15.0
    for d, rows in sorted(R.read_minutes_kite(root, sym).items()):
        if len(rows) < 330 or D.mins(rows[0][0]) != 555 or D.mins(rows[-1][0]) < 915:
            continue
        g = T.grid(rows)
        while len(g) < T.N:
            g.append((g[-1][3],) * 4)
        last = vix.get(d, last)
        out.append((d, g, last))
    return out


def all_votes(days):
    """{date: total per minute}"""
    out, e = {}, None
    for i, (d, g, _v) in enumerate(days):
        prev = days[i - 1][1][-1][3] if i else None
        out[d] = T.total(T.votes(g, prev, T.band_sigma([x[1] for x in days[max(0, i - T.BAND_DAYS):i]]), e)[0])
        e = T.ema_seed([g], e)
    return out


def play(days, tot, oth, flip=None, **kw):
    """[(date, bp, trade, index in days)]"""
    out, none = [], [0] * T.N
    for i, (d, g, vix) in enumerate(days):
        if i < 20:
            continue
        for t in T.run(g, tot[d], oth.get(d, none), T.day_sigma(g[0][0], vix), **kw)[0]:
            out.append((d, (t["out"] - t["px"]) * t["side"] / g[0][0] * 1e4, t, i))
    return out


def day_t(r):
    by = {}
    for x in r:
        by[x[0]] = by.get(x[0], 0.0) + x[1]
    v = list(by.values())
    return st.mean(v) / st.stdev(v) * math.sqrt(len(v)) if len(v) > 2 else 0.0


def show(name, r, unit="bp"):
    if len(r) < 3:
        return
    w, l = [x[1] for x in r if x[1] > 0], [-x[1] for x in r if x[1] <= 0]
    print(f"  {name:40s} n={len(r):5d}  win {100 * len(w) / len(r):3.0f}%  avg win {st.mean(w or [0]):5.1f} / loss {st.mean(l or [0]):5.1f}"
          f"  mean {st.mean(x[1] for x in r):+6.2f} {unit}  t {day_t(r):+5.2f}", flush=True)


def no_trend(days, rng):
    out = []
    for d, g, v in days:
        lv, b = g[0][0], []
        pc = lv
        for o, h, l, c in g:
            r = [x / pc for x in (o, h, l, c)]
            if rng.random() < 0.5:
                r = [1 / r[0], 1 / r[2], 1 / r[1], 1 / r[3]]
            b.append(tuple(lv * x for x in r))
            lv, pc = b[-1][3], c
        out.append((d, b, v))
    return out


def random_side(days, trades, rng):
    """The rule's entry times and price exits with a coin for the side (no exit on votes)."""
    out = []
    for d, _bp, t, i in trades:
        g, sg, p = days[i][1], T.day_sigma(days[i][1][0][0], days[i][2]), rng.choice((-1, 1))
        e = best = g[t["m"]][0]
        x = T.EXIT
        for m in range(t["m"], T.EXIT):
            if (g[m][3] - max((e - p * T.STOP * sg) * p, (best - p * T.TRAIL * sg) * p) * p) * p <= 0:
                x = m + 1
                break
            best = max(best, g[m][1]) if p > 0 else min(best, g[m][2])
        out.append((d, (g[x][0] - e) * p / g[0][0] * 1e4))
    return out


def option(sym, days, x, itm, lots=2):
    """P&L in premium points of buying the option `itm` points in the money, after charges and the spread."""
    d, _bp, t, i = x
    g, vix = days[i][1], days[i][2]
    ex, sd = D.expiry(sym, d), t["side"]
    full = sum(1 for j in range(1, (ex - d).days + 1) if (d + timedelta(days=j)).weekday() < 5)
    yr = lambda m: (full + 0.75 * (T.N - m) / T.N) / 252                 # a quarter of a day's variance is overnight
    k = round(t["px"] / 100) * 100 - sd * itm
    a, b = D.bs(t["px"], k, yr(t["m"]), vix / 100, sd), D.bs(t["out"], k, yr(t["x"]), vix / 100, sd)
    q = LOT[sym] * lots
    spr = min(SPREAD, key=lambda s: abs(s[0] - itm))[1] * (1 if sym == "NIFTY" else 3)
    return b - a - spr - NT.est_charges(a * q, b * q, 2) / q


def synthetic(sym, days, x, lots=2):
    """The same trade as a synthetic future: buy the ATM option of the trend's side, sell the ATM option of the other.
    Moves point for point with the index and hardly decays, but carries a naked short option and a futures-sized margin."""
    d, _bp, t, i = x
    vix, sd, ex = days[i][2], t["side"], D.expiry(sym, d)
    full = sum(1 for j in range(1, (ex - d).days + 1) if (d + timedelta(days=j)).weekday() < 5)
    k, q, net = round(t["px"] / 100) * 100, LOT[sym] * lots, 0.0
    spr = 0.35 * (1 if sym == "NIFTY" else 5)
    for cp, w in ((sd, 1), (-sd, -1)):
        a, b = (D.bs(p, k, (full + 0.75 * (T.N - m) / T.N) / 252, vix / 100, cp) for p, m in ((t["px"], t["m"]), (t["out"], t["x"])))
        a, b = max(0.05, a + w * spr / 2), max(0.05, b - w * spr / 2)
        net += w * (b - a) - NT.est_charges((a if w > 0 else b) * q, (b if w > 0 else a) * q, 2) / q
    return net


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    days = {s: load(s) for s in SYMS}
    if not all(days.values()):
        print("no bars: run  python3 nse_archive.py --backfill-minutes 2018-01-01")
        return 1
    tot = {s: all_votes(days[s]) for s in SYMS}
    base = {}
    for s in SYMS:
        o = tot[T.PAIR[s]]
        r = base[s] = play(days[s], tot[s], o)
        print(f"\n== {s}: {len(days[s])} sessions, {days[s][0][0]} to {days[s][-1][0]}")
        show("shipped rule", r)
        for lab, p0, p1 in PERIODS:
            show(f"  {lab}", [x for x in r if p0 <= x[0] < p1])
        for y in sorted({x[0].year for x in r}):
            show(f"  {y}", [x for x in r if x[0].year == y])
        for side, nm in ((1, "up"), (-1, "down")):
            show(f"  trends {nm}", [x for x in r if x[2]["side"] == side])
        for itm in (0, 100, 200, 300, 400):
            for lab, p0, p1 in PERIODS:
                show(f"buy the option {itm} ITM, {lab}", [(x[0], option(s, days[s], x, itm)) for x in r if p0 <= x[0] < p1], "pts")
        for lab, p0, p1 in PERIODS:
            show(f"synthetic future (ATM), {lab}", [(x[0], synthetic(s, days[s], x)) for x in r if p0 <= x[0] < p1], "pts")
    if a.quick:
        return 0
    rng = random.Random(7)
    for s in SYMS:
        print(f"\n== {s}: controls")
        m = [st.mean(x[1] for x in random_side(days[s], base[s], rng)) for _ in range(20)]
        print(f"  random side, same entry times: mean {st.mean(m):+.2f} bp, best of 20 {max(m):+.2f} (the rule {st.mean(x[1] for x in base[s]):+.2f})")
    res = {s: [] for s in SYMS}
    for _ in range(4):
        w = {s: no_trend(days[s], rng) for s in SYMS}
        tw = {s: all_votes(w[s]) for s in SYMS}
        for s in SYMS:
            res[s].append(st.mean(x[1] for x in play(w[s], tw[s], tw[T.PAIR[s]])))
    for s in SYMS:
        print(f"  no-trend world {s}: " + ", ".join(f"{x:+.2f}" for x in res[s]) + " bp (must scatter around 0)")
    cells = list(itertools.product((3, 4, 5), (0.25, 0.35, 0.5), (0.45, 0.6, 9.0), (-9, 1)))
    for s in SYMS:
        r = {c: play(days[s], tot[s], tot[T.PAIR[s]], need=c[0], stop=c[1], trail=c[2], other=c[3]) for c in cells}
        print(f"\n== {s}: walk-forward over {len(cells)} settings; {sum(st.mean(x[1] for x in v) > 0 for v in r.values())} of them made money")
        oos = []
        for y in range(2020, max(x[0].year for x in base[s]) + 1):
            c = max(cells, key=lambda c: day_t([x for x in r[c] if x[0].year < y]))
            z = [x for x in r[c] if x[0].year == y]
            oos += z
            show(f"  {y}: need {c[0]}, stop {c[1]}, trail {c[2]}, other {c[3]}", z)
        show("  all, chosen on earlier years only", oos)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
