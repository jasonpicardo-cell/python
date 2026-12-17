"""Opening-range breakout (ORB) with a VWAP filter, tested on Kite's 1-minute index bars since 2018 (archive/minutes_kite/).

    python3 orb_eval.py            # everything, a few minutes
    python3 orb_eval.py --quick    # the rule, one change at a time, width buckets, Auto Trade's ORB; no walk-forward

The rule (Jason's, 2026-12-17):
  * the range is the first `orm` minutes (5: 09:15-09:19 bars, i.e. 09:15-09:20).
  * long on a 1-minute CLOSE above the range high while that close is above VWAP (equal-weight, as everywhere on the
    page: nse_autotrade.vwap_bands); short on a close below the low and below VWAP. Filled at the NEXT bar's open.
  * stop at the middle of the range, or the other side of it when the range is small. Then a target of k x the risk
    (k 1.5 / 2), or a trail k x the risk behind the best price.
  * skip the day when the range is unusually wide.
"Small" and "wide" are percentiles of the range width in day-sigmas (India VIX open / sqrt 252 x the open) over the 250
sessions BEFORE the day (60 at least): known at the time, and they follow the market from 2018 to now. Not said in the
rule and so chosen here: one trade per side per day, entries until 11:00, out at 15:15. Each is varied below.

Fills: entry at the next bar's open. A target is a resting limit (filled at the target, or at the open when a bar opens
beyond it). The stop is read on 1-minute CLOSES and filled at the next open (as trend_eval.py; the server watches ticks,
so `fill="touch"`, filled at the stop price, is also shown, and it flatters: no slippage). When one bar touches the
target and the close-stop, the target came first (it is touched inside the bar, the stop only at its close).
Figures in basis points of the day's open, before costs; t on each date's SUM (see vwap_eval.py). The trend rule needs
~4 bp a trade to pay for in-the-money options; futures pay ~5 bp in STT alone. Options are modelled as trend_eval.py's
(Black-Scholes at India VIX, measured spreads, charges): a model, not fills.

RESULT (2026-12-17, 2018-01 to 2026-12-11; 2018-2023 | 2024 on, bp a trade before costs):
  NIFTY      the rule (1.5R)  -0.5 (t -0.7) | -1.4 (t -1.6), win 41-42%, positive in 2 of 9 years; 2R / trail no better.
  BANKNIFTY  the rule         -2.8 (t -2.5) | -1.3 (t -1.1), positive in 2 of 9 years.
  As options (model): -3.5 to -6 points a trade NIFTY, -9 to -12 BANKNIFTY, ATM or 300 ITM; no year positive.
  The VWAP filter never changes a trade: VWAP at the first break sits inside the range, and with one trade per side it
  never sees a later one. Skipping wide days does not help: by width, no bucket is reliably positive. Targets hurt; the
  only versions above zero hold to 15:15 (NIFTY +1.7 | +1.7, t 1.2-1.4) or use a 15/30-minute range, all under t 2 and
  below costs. Walk-forward over 144 settings picks a 15-min range, stop only, out 15:15: +3.4 bp (t 2.0) to 2023,
  +0.5 (t 0.4) NIFTY / +0.7 (t 0.4) BANKNIFTY since 2024. Auto Trade's shipped ORB 15 / 30: +2 to +5 bp to 2023,
  +0.6 to +2.1 (t 0.4-1.3) since 2024: no tested edge either. The trend rule (from 09:45) is almost never in by then
  (11 of 2,500 trades), so the two hardly overlap. No-trend world: -0.9 to +0.3 bp (the test reads zero when it should).
  Verdict: no edge; do not add ORB entry marks.
"""
import argparse
import itertools
import math
import os
import random
import statistics as st
import sys
from datetime import date, datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nse_autotrade as A  # noqa: E402
import nse_trend as T  # noqa: E402
import trend_eval as E  # noqa: E402

SPLIT = date(2024, 1, 1)
EXIT = T.EXIT                                   # 15:15
ROLL, ROLL_MIN = 250, 60                        # sessions behind the width percentiles
RULE = {"orm": 5, "vwap": True, "stop": "auto", "small": 30, "exit": ("tgt", 1.5), "skip": 90, "until": 105,
        "once": "side", "fill": "close"}        # until 105 = entries on closes before 11:00


def vwap_eq(g):
    """The page's equal-weight index VWAP at each minute's close."""
    return A.vwap_bands([{"h": b[1], "l": b[2], "c": b[3]} for b in g])[0]


def width(g, orm, sg):
    return (max(b[1] for b in g[:orm]) - min(b[2] for b in g[:orm])) / sg


def limits(wz, pct):
    """{day index: the pct-th percentile of the widths of the ROLL sessions before it} (None until ROLL_MIN of them)."""
    out = {}
    for i in range(len(wz)):
        prev = sorted(wz[max(0, i - ROLL):i])
        out[i] = prev[min(len(prev) - 1, int(pct / 100 * len(prev)))] if len(prev) >= ROLL_MIN else None
    return out


def sim(g, j0, s, px, stop, R, cfg):
    """One position from its fill bar j0. -> trade dict: m (fill bar), px, side, R, x (exit fill bar), out, why, nm (the
    first bar whose close may open the next trade)."""
    kind, k = cfg["exit"] if cfg["exit"] != "eod" else ("eod", 0.0)
    touch = cfg.get("fill") == "touch"
    tgt = px + s * k * R if kind == "tgt" else None
    best, stop0 = px, stop

    def done(x, out, why, nm):
        if why == "stop" and (stop - stop0) * s > 1e-9:
            why = "trail"
        return {"m": j0, "px": px, "side": s, "R": R, "x": x, "out": out, "why": why, "nm": nm}

    for j in range(j0, EXIT):
        o, h, lo, c = g[j]
        if touch and (o - stop) * s <= 0:
            return done(j, o, "stop", j)
        if tgt is not None and (o - tgt) * s >= 0:
            return done(j, o, "target", j)
        if touch and ((lo if s > 0 else h) - stop) * s <= 0:
            return done(j, stop, "stop", j)
        if tgt is not None and ((h if s > 0 else lo) - tgt) * s >= 0:
            return done(j, tgt, "target", j)
        if not touch and (c - stop) * s <= 0:
            return done(j + 1, g[j + 1][0], "stop", j)
        best = max(best, h) if s > 0 else min(best, lo)
        if kind == "trail":
            stop = max(stop * s, (best - s * k * R) * s) * s
    return done(EXIT, g[EXIT][0], "15:15", EXIT)


def day_trades(g, sg, cfg, vw=None, lim=(None, None)):
    """The ORB trades of one session. lim = (small, wide) range widths in day-sigmas, known before the day."""
    orm = cfg["orm"]
    hi, lo = max(b[1] for b in g[:orm]), min(b[2] for b in g[:orm])
    mid, wz = (hi + lo) / 2, (hi - lo) / sg
    small, wide = lim
    if cfg.get("skip") and wide is not None and wz > wide:
        return []
    if cfg["vwap"] and vw is None:
        vw = vwap_eq(g)
    far = cfg["stop"] == "far" or (cfg["stop"] == "auto" and small is not None and wz < small)
    out, fired, m = [], set(), orm
    while m < min(cfg["until"], EXIT - 1):
        c = g[m][3]
        s = 1 if c > hi else -1 if c < lo else 0
        if s and s not in fired and (not cfg["vwap"] or (c - vw[m]) * s > 0):
            px = g[m + 1][0]
            stop = (lo if s > 0 else hi) if far else mid
            if (px - stop) * s > 0:                      # a fill already beyond the stop is no trade
                fired.update((1, -1) if cfg.get("once") == "first" else (s,))
                t = sim(g, m + 1, s, px, stop, (px - stop) * s, cfg)
                out.append(t)
                m = max(t["nm"], m + 1)
                continue
        m += 1
    return out


class Ctx:
    """Per-symbol caches: VWAP per day, width limits per (orm, pct)."""

    def __init__(self, days):
        self.days, self.vw, self.lim = days, [None] * len(days), {}

    def vwap(self, i):
        if self.vw[i] is None:
            self.vw[i] = vwap_eq(self.days[i][1])
        return self.vw[i]

    def limit(self, orm, pct, i):
        if not pct:
            return None
        if (orm, pct) not in self.lim:
            wz = [width(g, orm, T.day_sigma(g[0][0], v)) for _d, g, v in self.days]
            self.lim[(orm, pct)] = limits(wz, pct)
        return self.lim[(orm, pct)][i]


def play(ctx, cfg):
    """[(date, bp, trade, day index)] from the first session with ROLL_MIN sessions behind it."""
    out = []
    for i, (d, g, vix) in enumerate(ctx.days):
        if i < ROLL_MIN:
            continue
        lim = (ctx.limit(cfg["orm"], cfg["small"], i) if cfg["stop"] == "auto" else None, ctx.limit(cfg["orm"], cfg.get("skip"), i))
        for t in day_trades(g, T.day_sigma(g[0][0], vix), cfg, ctx.vwap(i) if cfg["vwap"] else None, lim):
            out.append((d, (t["out"] - t["px"]) * t["side"] / g[0][0] * 1e4, t, i))
    return out


def autotrade_orb(g, d, orm):
    """Auto Trade's ORB (nse_autotrade.orb_series, the shipped code): the side it wants at each close, held from the next
    bar's open; out at 15:15."""
    t0 = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()) - T.IST + T.OPEN * 60
    want = A.orb_series([{"t": t0 + 60 * m, "o": b[0], "h": b[1], "l": b[2], "c": b[3]} for m, b in enumerate(g[:EXIT])], orb_min=orm)
    out, cur = [], None
    for m in range(1, EXIT + 1):
        p = want[m - 1] if m < EXIT else 0
        if cur and cur["side"] != p:
            cur.update(x=m, out=g[m][0], why="15:15" if m == EXIT else "mid")
            out.append(cur)
            cur = None
        if p and cur is None:
            cur = {"m": m, "px": g[m][0], "side": p, "R": None}
    return out


def stat(rows):
    """rows [(date, bp, ...)] -> (n, mean, t on per-date sums, win %)."""
    if len(rows) < 3:
        return len(rows), 0.0, 0.0, 0.0
    by = {}
    for r in rows:
        by[r[0]] = by.get(r[0], 0.0) + r[1]
    per = list(by.values())
    sd = st.pstdev(per)
    t = st.fmean(per) / (sd / math.sqrt(len(per))) if sd else 0.0
    return len(rows), st.fmean(r[1] for r in rows), t, 100 * sum(r[1] > 0 for r in rows) / len(rows)


def line(tag, rows, unit="bp"):
    a = stat([r for r in rows if r[0] < SPLIT])
    b = stat([r for r in rows if r[0] >= SPLIT])
    yrs = {}
    for r in rows:
        yrs.setdefault(r[0].year, []).append(r[1])
    up = sum(st.fmean(v) > 0 for v in yrs.values())
    print(f"  {tag:46}{a[0]:>6} {a[1]:+6.2f} {unit} t {a[2]:+5.1f} w {a[3]:3.0f}% |{b[0]:>6} {b[1]:+6.2f} {unit} t {b[2]:+5.1f} w {b[3]:3.0f}%  yrs up {up}/{len(yrs)}", flush=True)


def head(sym, ctx):
    print(f"\n== {sym}: {len(ctx.days)} sessions {ctx.days[0][0]} to {ctx.days[-1][0]}")
    print(f"  {'':46}{'2018-2023':^38}|{'2024 on':^38}")


def cfg_of(**kw):
    c = dict(RULE)
    c.update(kw)
    return c


VARIANTS = (
    ("THE RULE: 5 min, VWAP, stop mid / far if small, 1.5R", {}),
    ("  target 2R", {"exit": ("tgt", 2.0)}),
    ("  trail 1R from the best", {"exit": ("trail", 1.0)}),
    ("  trail 0.5R", {"exit": ("trail", 0.5)}),
    ("  no target, stop only, out 15:15", {"exit": "eod"}),
    ("  no VWAP filter", {"vwap": False}),
    ("  stop always mid", {"stop": "mid"}),
    ("  stop always the far side", {"stop": "far"}),
    ("  no wide-day skip", {"skip": None}),
    ("  skip the widest 20%", {"skip": 80}),
    ("  entries until 10:30", {"until": 75}),
    ("  entries until 13:00", {"until": 225}),
    ("  first break only", {"once": "first"}),
    ("  stop filled at the touch (flatters)", {"fill": "touch"}),
    ("  15-min range", {"orm": 15}),
    ("  15-min range, trail 1R", {"orm": 15, "exit": ("trail", 1.0)}),
    ("  30-min range", {"orm": 30}),
)


def report(sym, ctx, trend_side=None):
    head(sym, ctx)
    base = None
    for tag, kw in VARIANTS:
        r = play(ctx, cfg_of(**kw))
        line(tag, r)
        if base is None:
            base = r
    n_days = len(ctx.days) - ROLL_MIN
    why = {}
    for x in base:
        why[x[2]["why"]] = why.get(x[2]["why"], 0) + 1
    rs = [(x[2]["out"] - x[2]["px"]) * x[2]["side"] / x[2]["R"] for x in base]
    print(f"  the rule: {len(base) / n_days:.2f} trades a session, exits " + ", ".join(f"{k} {100 * v / len(base):.0f}%" for k, v in sorted(why.items()))
          + f", mean {st.fmean(rs):+.3f} R, risk median {st.median(x[2]['R'] / ctx.days[x[3]][1][0][0] * 1e4 for x in base):.1f} bp")
    for s, nm in ((1, "longs"), (-1, "shorts")):
        line(f"  {nm}", [x for x in base if x[2]["side"] == s])
    # does a wide range mean the move is done? the rule without the skip, by the range's rolling width percentile
    print("  by the 5-min range's width vs the 250 sessions before (rule without the skip):")
    r = play(ctx, cfg_of(skip=None))
    for lo_p, hi_p in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 90), (90, 101)):
        sel = []
        for x in r:
            i = x[3]
            g, v = ctx.days[i][1], ctx.days[i][2]
            wz = width(g, 5, T.day_sigma(g[0][0], v))
            a = ctx.limit(5, lo_p, i) if lo_p else -1
            b = ctx.limit(5, hi_p, i) if hi_p <= 100 else 1e9
            if a is not None and b is not None and a <= wz < b:
                sel.append(x)
        line(f"    width pct {lo_p}-{min(hi_p, 100)}", sel)
    for orm in (15, 30):
        ar = []
        for i, (d, g, vix) in enumerate(ctx.days):
            if i >= ROLL_MIN:
                ar += [(d, (t["out"] - t["px"]) * t["side"] / g[0][0] * 1e4, t, i) for t in autotrade_orb(g, d, orm)]
        line(f"AUTO TRADE ORB {orm} (shipped orb_series)", ar)
    for itm in (0, 300):
        line(f"the rule as {itm} ITM options (model)", [(x[0], E.option(sym, ctx.days, x, itm)) for x in base], "pt")
    if trend_side is not None:
        agree, none_, opp = [], [], []
        for x in base:
            ts = trend_side.get(x[0])
            w = ts[x[2]["m"] - 1] if ts else 0
            (agree if w == x[2]["side"] else opp if w == -x[2]["side"] else none_).append(x)
        line("the rule, trend rule already in that way", agree)
        line("the rule, trend rule flat", none_)
        line("the rule, trend rule in the other way", opp)
    return base


CELLS = list(itertools.product((5, 15), ("mid", "far", "auto"), (("tgt", 1.5), ("tgt", 2.0), ("trail", 1.0), "eod"),
                               (None, 80, 90), (105, 225)))


def walk_forward(sym, ctx):
    res = {c: play(ctx, cfg_of(orm=c[0], stop=c[1], exit=c[2], skip=c[3], until=c[4])) for c in CELLS}
    pre = sum(stat([x for x in v if x[0] < SPLIT])[1] > 0 for v in res.values())
    post = sum(stat([x for x in v if x[0] >= SPLIT])[1] > 0 for v in res.values())
    print(f"\n== {sym}: walk-forward over {len(CELLS)} settings (VWAP on); {pre} made money 2018-23, {post} since 2024")
    oos = []
    for y in range(2020, max(x[0].year for x in res[CELLS[0]]) + 1):
        c = max(CELLS, key=lambda c: stat([x for x in res[c] if x[0].year < y])[2])
        z = [x for x in res[c] if x[0].year == y]
        oos += z
        n, m, t, w = stat(z)
        print(f"  {y}: orm {c[0]}, stop {c[1]}, exit {c[2]}, skip {c[3]}, until {c[4]}: n {n}, {m:+.2f} bp, t {t:+.1f}, win {w:.0f}%")
    line("all years, each on the setting best before it", oos)
    best = max(CELLS, key=lambda c: stat([x for x in res[c] if x[0] < SPLIT])[2])
    line(f"best of 2018-23 {best}", res[best])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    data = {s: E.load(s) for s in E.SYMS}
    if not all(data.values()):
        print("no bars: run  python3 nse_archive.py --backfill-minutes 2018-01-01")
        return 1
    side = {}
    if not a.quick:
        tot = {s: E.all_votes(data[s]) for s in E.SYMS}
        for s in E.SYMS:
            none = [0] * T.N
            side[s] = {d: T.run(g, tot[s][d], tot[T.PAIR[s]].get(d, none), T.day_sigma(g[0][0], v))[1]
                       for i, (d, g, v) in enumerate(data[s]) if i >= 20}
    ctx = {s: Ctx(data[s]) for s in E.SYMS}
    for s in E.SYMS:
        report(s, ctx[s], side.get(s))
    if a.quick:
        return 0
    rng = random.Random(11)
    for s in E.SYMS:
        m = [stat(play(Ctx(E.no_trend(data[s], rng)), RULE))[1] for _ in range(3)]
        print(f"\n  no-trend world {s}, the rule: " + ", ".join(f"{x:+.2f}" for x in m) + " bp (must scatter around 0)")
    for s in E.SYMS:
        walk_forward(s, ctx[s])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
