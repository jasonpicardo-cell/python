#!/usr/bin/env python3
"""
nse_tgchart.py
==============
The phone bot's /chart picture: one session of candles (the index, or an option of the current expiry) as a square
SVG, turned into a PNG by macOS Quick Look (qlmanage, part of the OS: no new library). Bright theme, as the page.

Drawn: candles, EMA 5 / 13 (the Scalper's defaults), the equal-weight VWAP on an index (nse_autotrade.vwap_bands, the
twin of the page's line), the previous close, the day's high / low, your phone alerts (armed amber, fired grey) and,
on a contract you hold, your entry, stop and target. No signal marks: plain indicators and levels only.
"""
from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional

S = 1080                                   # Quick Look renders a square
UP, DN, FLAT = "#16a34a", "#dc2626", "#94a3b8"
EF, ES, VW = "#2563eb", "#ea580c", "#7c3aed"
AMB, DIM, INK, MUTED, GRID = "#d97706", "#9ca3af", "#111827", "#6b7280", "#e5e7eb"
HALO = ' stroke="#ffffff" stroke-width="4" paint-order="stroke"'          # labels stay readable over candles


def _e(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _ema(vals: List[float], n: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(vals)
    if len(vals) < n:
        return out
    prev = sum(vals[:n]) / n
    out[n - 1] = prev
    k = 2.0 / (n + 1)
    for i in range(n, len(vals)):
        prev = vals[i] * k + prev * (1 - k)
        out[i] = prev
    return out


def _fmt(v: float, dec: int) -> str:
    return f"{v:,.{dec}f}"


def _ticks(lo: float, hi: float, n: int = 6) -> List[float]:
    import math
    span = max(hi - lo, 1e-9)
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    v = math.ceil(lo / step) * step
    out = []
    while v <= hi + 1e-9:
        out.append(round(v, 6))
        v += step
    return out


def chart_svg(bars: List[Dict[str, Any]], title: str, tf: int = 1, prev_close: Optional[float] = None, vwap: Optional[List[float]] = None,
              lines: Optional[List[Dict[str, Any]]] = None, now: Optional[float] = None) -> str:
    """bars: one session, {t (epoch s), o, h, l, c}. lines: {price, label, col, dash}."""
    lines = lines or []
    n = len(bars)
    dec = 1 if bars and bars[-1]["c"] >= 1000 else 2
    L, R, T, B = 14, 92, 96, 46
    W, H = S - L - R, S - T - B
    lo = min(b["l"] for b in bars)
    hi = max(b["h"] for b in bars)
    span = max(hi - lo, hi * 0.0008)
    flo, fhi = lo, hi
    for p in [prev_close] + [ln["price"] for ln in lines]:      # stretch for levels near the day's range; mark the rest at the edge
        if p and lo - 0.35 * span <= p <= hi + 0.35 * span:
            flo, fhi = min(flo, p), max(fhi, p)
    pad = (fhi - flo) * 0.06 or 1.0
    flo, fhi = flo - pad, fhi + pad
    y = lambda v: T + H * (1 - (v - flo) / (fhi - flo))     # noqa: E731
    slots = max(n, int(375 / max(1, tf)))                       # the whole session's width, so the day fills left to right
    step = W / slots
    x = lambda i: L + step * (i + 0.5)                          # noqa: E731
    bw = max(1.0, min(14.0, step * 0.7))
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{S}" height="{S}" viewBox="0 0 {S} {S}" font-family="Helvetica, Arial, sans-serif">',
         f'<rect width="{S}" height="{S}" fill="#ffffff"/>']
    for v in _ticks(flo, fhi):
        yy = y(v)
        s.append(f'<line x1="{L}" x2="{L + W}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>'
                 f'<text x="{L + W + 8}" y="{yy + 5:.1f}" font-size="17" fill="{MUTED}">{_fmt(v, dec)}</text>')
    for i, b in enumerate(bars):                                # time axis: every 30 min (1-5 min bars) or hour
        m = ((b["t"] + 19800) % 86400) // 60
        every = 30 if tf <= 5 else 60
        if (m - 555) % every == 0:
            s.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{T}" y2="{T + H}" stroke="{GRID}"/>'
                     f'<text x="{x(i):.1f}" y="{T + H + 28}" font-size="16" fill="{MUTED}" text-anchor="{"start" if x(i) < L + 30 else "middle"}">{m // 60:02d}:{m % 60:02d}</text>')
    s.append(f'<rect x="{L}" y="{T}" width="{W}" height="{H}" fill="none" stroke="{GRID}"/>')
    if prev_close:
        yy = y(prev_close)
        if not T <= yy <= T + H:                                 # a gap day: say where it is instead of squashing the candles
            s.append(f'<text x="{L + W - 6}" y="{(T + 20 if yy < T else T + H - 10):.1f}" font-size="16" fill="{MUTED}" text-anchor="end"{HALO}>'
                     f'{"▲" if yy < T else "▼"} prev close {_fmt(prev_close, dec)}</text>')
        else:
            s.append(f'<line x1="{L}" x2="{L + W}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{MUTED}" stroke-dasharray="2 5"/>'
                     f'<text x="{L + W - 6}" y="{yy - 6:.1f}" font-size="16" fill="{MUTED}" text-anchor="end"{HALO}>prev close {_fmt(prev_close, dec)}</text>')
    for b_i, b in enumerate(bars):
        col = FLAT if b["c"] == b["o"] else UP if b["c"] > b["o"] else DN
        cx = x(b_i)
        top, bot = y(max(b["o"], b["c"])), y(min(b["o"], b["c"]))
        s.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(b["h"]):.1f}" y2="{y(b["l"]):.1f}" stroke="{col}" stroke-width="{1.2 if bw < 4 else 1.5}"/>'
                 f'<rect x="{cx - bw / 2:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{max(1.0, bot - top):.1f}" fill="{col}"/>')
    closes = [b["c"] for b in bars]

    def path(vals, col, wd, dash=""):
        pts = [f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals) if v is not None]
        if len(pts) > 1:
            s.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{wd}"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>')
    path(_ema(closes, 5), EF, 1.8)
    path(_ema(closes, 13), ES, 1.8)
    if vwap:
        path(vwap, VW, 2.4)
    for ln in lines:                                            # alerts, entry / stop / target
        p, col = ln["price"], ln.get("col") or AMB
        yy = y(p)
        if yy < T or yy > T + H:
            yy = T + 14 if yy < T else T + H - 14
            s.append(f'<text x="{L + 8}" y="{yy + 5:.1f}" font-size="16" fill="{col}"{HALO}>{"▲" if p > fhi else "▼"} {_e(ln["label"])} {_fmt(p, dec)}</text>')
            continue
        s.append(f'<line x1="{L}" x2="{L + W}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.6" stroke-dasharray="{ln.get("dash") or "7 5"}"/>'
                 f'<text x="{L + 8}" y="{yy - 6:.1f}" font-size="16" fill="{col}"{HALO}>{_e(ln["label"])}</text>'
                 f'<rect x="{L + W + 2}" y="{yy - 11:.1f}" width="{R - 4}" height="22" fill="{col}"/>'
                 f'<text x="{L + W + 7}" y="{yy + 6:.1f}" font-size="16" fill="#ffffff" font-weight="bold">{_fmt(p, dec)}</text>')
    last = bars[-1]["c"]
    yy = y(last)
    s.append(f'<line x1="{L}" x2="{L + W}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{INK}" stroke-width="1" stroke-dasharray="1 3"/>'
             f'<rect x="{L + W + 2}" y="{yy - 12:.1f}" width="{R - 4}" height="24" fill="{INK}"/>'
             f'<text x="{L + W + 7}" y="{yy + 6:.1f}" font-size="17" fill="#ffffff" font-weight="bold">{_fmt(last, dec)}</text>')
    chg = f" · {last - prev_close:+,.{dec}f} ({(last / prev_close - 1) * 100:+.2f}%)" if prev_close else ""
    when = time.strftime("%d %b %H:%M", time.gmtime((now or time.time()) + 19800))
    s.append(f'<text x="{L}" y="36" font-size="30" font-weight="bold" fill="{INK}">{_e(title)}  {_fmt(last, dec)}'
             f'<tspan fill="{UP if prev_close and last >= prev_close else DN if prev_close else INK}" font-size="24">{_e(chg)}</tspan></text>'
             f'<text x="{L}" y="68" font-size="18" fill="{MUTED}">{tf} min · {when} IST · H {_fmt(hi, dec)} · L {_fmt(lo, dec)} · '
             f'<tspan fill="{EF}">EMA 5</tspan> <tspan fill="{ES}">EMA 13</tspan>{f" <tspan fill={chr(34)}{VW}{chr(34)}>VWAP eq</tspan>" if vwap else ""}</text>')
    s.append("</svg>")
    return "".join(s)


def svg_to_png(svg: str, timeout: float = 20.0) -> Optional[bytes]:
    """PNG bytes via macOS Quick Look; None where qlmanage is missing or fails."""
    ql = shutil.which("qlmanage") or ("/usr/bin/qlmanage" if os.path.exists("/usr/bin/qlmanage") else None)
    if not ql:
        return None
    d = tempfile.mkdtemp(prefix="tgchart-")
    try:
        src = os.path.join(d, "chart.svg")
        with open(src, "w", encoding="utf-8") as f:
            f.write(svg)
        subprocess.run([ql, "-t", "-s", str(S), "-o", d, src], capture_output=True, timeout=timeout)
        out = src + ".png"
        if not os.path.exists(out):
            return None
        with open(out, "rb") as f:
            return f.read()
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        shutil.rmtree(d, ignore_errors=True)
