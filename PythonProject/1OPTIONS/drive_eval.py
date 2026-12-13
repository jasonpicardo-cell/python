"""Backtest the opening drive (the Home tab's day type, nse_autotrade.day_type_series) on years of 1-minute index bars.

    python3 nse_archive.py --backfill-minutes 2018-01-01   # once: the bars (Kite), into archive/minutes_kite/
    python3 drive_eval.py                                  # everything
    python3 drive_eval.py --split 2024-01-01               # choose settings before this date, judge them after it

What is measured
  * The rule as shipped: |first-hour move| >= drive_threshold(open, VIX's open) at 10:15. Continuation = from the close
    of the last bar before 10:15 to the 15:15 bar, in the drive's direction, in basis points of the open. The drive
    itself is NOT counted: "still above the open at the close" is true on most drive days by construction.
  * Other read times and thresholds: the best cell before --split is reported on the days after it, untouched.
  * What the labels advise: VWAP fades on range days, holding on after 'trend-broken', stops.
  * DRIVE as option trades: priced with Black-Scholes at India VIX (constant IV, so no vega), a cost per leg, the
    expiry calendar of the time. A model, not fills: auto_eval.py's DRIVE configs use recorded bid / ask.
NIFTY and BANKNIFTY drive together on most days, so pooled figures average the two per date first.
"""
import argparse
import collections
import math
import os
import statistics as st
import sys
from datetime import date, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nse_archive as R  # noqa: E402
import nse_autotrade as A  # noqa: E402

SYMS = ("NIFTY", "BANKNIFTY")
EXIT = 15 * 60 + 15
READS = (9 * 60 + 45, 10 * 60, 10 * 60 + 15, 10 * 60 + 30, 11 * 60)
KS = (0.4, 0.6, 0.8, 1.0, 1.3)
IV_MULT = {"NIFTY": 1.0, "BANKNIFTY": 1.15}      # assumed ATM IV over India VIX
STEP, WING, LEG_COST = {"NIFTY": 50, "BANKNIFTY": 100}, {"NIFTY": 200, "BANKNIFTY": 500}, {"NIFTY": 2.0, "BANKNIFTY": 6.0}


def mins(t):
    return (t + 19800) % 86400 // 60


def load(sym, root=HERE):
    """[(date, bars, vix_open)]: full sessions only (09:15 start, traded past 15:15; no Muhurat or half days)."""
    vix = {d: v[0] for (d, ix), v in R.read_daily(root).items() if ix == "India VIX" and v[0] > 0}
    out = []
    for d, rows in R.read_minutes_kite(root, sym).items():
        if len(rows) < 330 or mins(rows[0][0]) != A.OPEN_MIN or mins(rows[-1][0]) < EXIT:
            continue
        out.append((d, [{"t": t, "o": o, "h": h, "l": lo, "c": c, "v": 0} for t, o, h, lo, c in rows], vix.get(d)))
    return out


def drive(d, bars, vix, read=A.DRIVE_END, k=None):
    """One day's read: entry (the close before `read`), move, threshold, and the bars after it up to the exit."""
    i = next(j for j, b in enumerate(bars) if mins(b["t"]) >= read)
    o, e = bars[0]["o"], bars[i - 1]["c"]
    thr = A.drive_threshold(o, vix) * (1.0 if k is None else k / A.DRIVE_K)
    post = [b for b in bars[i:] if mins(b["t"]) <= EXIT]
    mv = e - o
    return {"day": d, "o": o, "e": e, "mv": mv, "dir": 1 if mv > 0 else -1, "trend": abs(mv) >= thr, "post": post,
            "x": post[-1]["c"], "vix": vix, "bp": (post[-1]["c"] - e) * (1 if mv > 0 else -1) / o * 1e4}


def stats(r):
    n = len(r)
    if n < 2:
        return {"n": n, "win": None, "mean": None, "t": None}
    sd = st.stdev(r)
    return {"n": n, "win": 100 * sum(x > 0 for x in r) / n, "mean": st.mean(r), "t": st.mean(r) / sd * math.sqrt(n) if sd else 0.0}


def show(name, r, unit="bp"):
    s = stats(r)
    print(f"  {name:62s} n={s['n']:5d}" + ("" if s["win"] is None else
          f"  win {s['win']:3.0f}%  mean {s['mean']:+7.1f} {unit}  t {s['t']:+5.2f}"))


def pooled(by_sym):
    """Both indices' continuation averaged per date."""
    by = collections.defaultdict(list)
    for rows in by_sym.values():
        for x in rows:
            if x["trend"]:
                by[x["day"]].append(x["bp"])
    return {d: st.mean(v) for d, v in by.items()}


def stopped(x, frac):
    """Continuation with a stop at `frac` of the drive given back, read on bar closes."""
    for b in x["post"]:
        if (b["c"] - x["e"]) * x["dir"] <= -frac * abs(x["mv"]):
            return (b["c"] - x["e"]) * x["dir"] / x["o"] * 1e4
    return x["bp"]


def playbook(days):
    """Every VWAP-sigma trade by (day type at entry, style): [(date, bp of the open)]."""
    out = collections.defaultdict(list)
    for d, bars, vix in days:
        sides, sty = A.vwap_series(bars, vix, fades=True)
        dts = A.day_type_series(bars, vix=vix)
        pos, e, key = 0, 0.0, None
        for i, b in enumerate(bars):
            want = sides[i] if mins(b["t"]) < EXIT else 0
            if want != pos:
                if pos:
                    out[key].append((d, (b["c"] - e) * pos / bars[0]["o"] * 1e4))
                pos, e, key = want, b["c"], (dts[i][0], sty[i])
    return out


def _cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(s, k, t, v, cp):
    sd = v * math.sqrt(max(t, 1e-9))
    d1 = math.log(s / k) / sd + sd / 2
    return s * _cdf(d1) - k * _cdf(d1 - sd) if cp > 0 else k * _cdf(sd - d1) - s * _cdf(-d1)


def expiry(sym, d):
    """The nearest expiry traded then: weekly Thursday, Tuesday from Sep 2025; BANKNIFTY weekly ended 13 Nov 2024 (monthly
    since). Holiday shifts and BANKNIFTY's 2023-24 Wednesdays are ignored."""
    wd = 1 if d >= date(2025, 9, 1) else 3
    if sym == "NIFTY" or d <= date(2024, 11, 13):
        return d + timedelta(days=(wd - d.weekday()) % 7)
    y, m = d.year, d.month
    while True:
        last = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
        last -= timedelta(days=(last.weekday() - wd) % 7)
        if last >= d:
            return last
        y, m = y + (m == 12), m % 12 + 1


def structures(sym, x):
    """{structure: P&L in index points} for one drive day, 10:15 to 15:15, after costs. Needs a VIX."""
    ex, d = expiry(sym, x["day"]), x["day"]
    full = sum(1 for i in range(1, (ex - d).days + 1) if (d + timedelta(days=i)).weekday() < 5)
    t0, t1 = (full + 1 - A.FIRST_HOUR_VAR) / 252, (full + 0.06) / 252
    v, s, cp, c = x["vix"] / 100 * IV_MULT[sym], STEP[sym], x["dir"], LEG_COST[sym]
    k = round(x["e"] / s) * s

    def chg(strike, typ):
        return bs(x["x"], strike, t1, v, typ) - bs(x["e"], strike, t0, v, typ)
    itm, far = k - cp * WING[sym], k + cp * WING[sym]
    return {"index itself": (x["x"] - x["e"]) * cp - c / 2, "buy ATM": chg(k, cp) - c, "buy ITM": chg(itm, cp) - c,
            "debit spread ATM / OTM": chg(k, cp) - chg(far, cp) - 2 * c,
            "credit spread ATM / OTM, other side": chg(itm, -cp) - chg(k, -cp) - 2 * c}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="2024-01-01")
    a = ap.parse_args(argv)
    split = date.fromisoformat(a.split)
    days = {s: load(s) for s in SYMS}
    if not all(days.values()):
        print("no bars: run  python3 nse_archive.py --backfill-minutes 2018-01-01")
        return 1
    ship = {s: [drive(*x) for x in days[s]] for s in SYMS}
    books = {}
    for s in SYMS:
        r = ship[s]
        print(f"\n== {s}: {len(r)} sessions {r[0]['day']} to {r[-1]['day']}, {sum(x['vix'] is None for x in r)} without VIX")
        show("trend days (shipped rule)", [x["bp"] for x in r if x["trend"]])
        show("  drive up", [x["bp"] for x in r if x["trend"] and x["dir"] > 0])
        show("  drive down", [x["bp"] for x in r if x["trend"] and x["dir"] < 0])
        show("range days, the small move's way", [x["bp"] for x in r if not x["trend"]])
        for y in sorted({x["day"].year for x in r}):
            show(f"  trend days {y}", [x["bp"] for x in r if x["trend"] and x["day"].year == y])
        for f in (1.0, 0.5, 0.3):
            show(f"stop at {f:.0%} of the drive given back", [stopped(x, f) for x in r if x["trend"]])
        br = []
        for x in r:
            b = next((b for b in x["post"] if (b["c"] - x["o"]) * x["dir"] <= 0), None) if x["trend"] else None
            if b:
                br.append((x["x"] - b["c"]) * x["dir"] / x["o"] * 1e4)
        show("after 'trend-broken', the drive's way", br)
        books[s] = playbook(days[s])
        for key, v in sorted(books[s].items(), key=str):
            show(f"VWAP playbook, {key[0]} day, {key[1]} trades", [b for _d, b in v])
    p = pooled(ship)
    print("\n== both indices, averaged per date")
    show("all", list(p.values()))
    show(f"before {split}", [v for d, v in p.items() if d < split])
    show(f"from {split}", [v for d, v in p.items() if d >= split])

    for key in sorted({k for b in books.values() for k in b}, key=str):
        # a day's trades are not independent, so one figure per date: the SUM of its trades (their mean would count a
        # day of one long winner as much as a day of six small losers), averaged over the indices that traded
        one = collections.defaultdict(lambda: collections.defaultdict(float))
        for sym, b in books.items():
            for d, v in b.get(key, ()):
                one[d][sym] += v
        by = {d: st.mean(v.values()) for d, v in one.items()}
        for lab, keep in ((f"before {split}", lambda d: d < split), (f"from {split}", lambda d: d >= split)):
            show(f"VWAP {key[0]}/{key[1]}, all the day's trades, {lab}", [v for d, v in by.items() if keep(d)])

    print(f"\n== read time x threshold: pooled mean bp (t) before {split}; best cell judged after it")
    cells = {}
    for rd in READS:
        line = []
        for k in KS:
            q = pooled({s: [drive(*x, read=rd, k=k) for x in days[s]] for s in SYMS})
            tr, te = [v for d, v in q.items() if d < split], [v for d, v in q.items() if d >= split]
            cells[(rd, k)] = (stats(tr), stats(te))
            line.append(f"{stats(tr)['mean']:+6.1f} ({stats(tr)['t']:+.1f})")
        print(f"  {rd // 60:02d}:{rd % 60:02d}  " + "  ".join(f"k={k}: {c}" for k, c in zip(KS, line)))
    best = max(cells, key=lambda c: cells[c][0]["t"])
    for nm, c in (("best before the split", best), ("shipped", (A.DRIVE_END, A.DRIVE_K))):
        te = cells[c][1]
        print(f"  {nm}: read {c[0] // 60:02d}:{c[0] % 60:02d}, k={c[1]} -> after the split n={te['n']} win {te['win']:.0f}% mean {te['mean']:+.1f} bp t {te['t']:+.2f}")

    print("\n== DRIVE as option trades, modelled (index points, after costs)")
    for s in SYMS:
        for lab, keep in ((f"before {split}", lambda d: d < split), (f"from {split}", lambda d: d >= split)):
            agg = collections.defaultdict(list)
            for x in ship[s]:
                if x["trend"] and x["vix"] and keep(x["day"]):
                    for k, v in structures(s, x).items():
                        agg[k].append(v)
            for k, v in agg.items():
                show(f"{s} {lab}: {k}"[:80], v, "pts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
