#!/usr/bin/env python3
"""
nse_chain_server.py
====================

A tiny local HTTP API that wraps nse_options_strategy.py's fetcher and
analysis logic, so the interactive HTML dashboard (nse_dashboard.html) can
pull live option-chain data and strategy reads via a normal browser fetch().

WHY THIS EXISTS
---------------
A webpage cannot call NSE's API directly: browsers enforce CORS, and
NSE doesn't allow cross-origin requests from arbitrary pages. The TLS-
impersonation trick (curl_cffi) that gets past NSE's bot detection only
works in a real Python process too — JS in a browser can't fake its own
TLS handshake. So this script runs ON YOUR MACHINE, does the actual NSE
fetch + analysis server-side (exactly like nse_options_strategy.py does),
and serves the result as JSON with permissive CORS headers so the
dashboard (opened as a local HTML file, a different "origin") can read it.

REQUIRES
--------
    nse_options_strategy.py, nse_strategy_engine.py, nse_lot_sizes.py,
    nse_history_store.py, and nse_alerts.py must all be in the SAME FOLDER
    as this file.

USAGE
-----
    pip install requests curl_cffi
    python3 nse_chain_server.py                 # serves on http://127.0.0.1:8765
    python3 nse_chain_server.py --port 9000      # custom port

Then open nse_dashboard.html in your browser (just double-click it).
On first run this also writes a template alert_config.json (Telegram
alerts) — see nse_alerts.py's docstring for setup. Historical snapshots
get written to ./history/ automatically, no setup needed.

ENDPOINTS
---------
    GET /api/chain?symbol=NIFTY&expiry=24-Jun-2026&band=12
        -> full JSON: spot, atm, pcr, max_pain, support/resistance walls,
           sentiment, OI build-up flags, the FULL strike chain (`strikes`,
           not band-limited — `band` only affects support/resistance/flag
           detection), `strategies` (sorted by POP), and `india_vix`.
           `symbol` can be ANY NSE F&O symbol now — index or stock, not
           just the original 4 indices. `expiry` is optional (defaults to
           nearest). `band` is optional (defaults to 12).
           Also includes: `iv_rank` (flat 0-100, from ./history — needs
           ≥5 days of data), `futures_price` + `futures_dte` (nearest-month
           futures for the basis card, best-effort, cached 30s).

    GET /api/oi-timeline?symbol=NIFTY
        -> {"strikes":[...], "times":["09:18",...], "ce":[[dOI,...]...],
           "pe":[[...]...]} — 3-min dOI-per-strike grid for the dashboard's
           OI Flow heatmap. Populated automatically while /api/chain is
           polled (piggybacks on chain fetches, no extra NSE calls); holds
           ~6.5h in memory, resets on server restart.

    POST /api/notify   {"message": "..."}
        -> relays a dashboard alert to Telegram via alert_config.json
           (rate-limited 1/5s; returns {"sent": bool, "reason"?}).

    GET /api/replay-dates?symbol=NIFTY          -> recorded session dates
    GET /api/replay-index?symbol=NIFTY&date=YYYY-MM-DD -> snapshot timestamps
    GET /api/replay-snap?symbol=NIFTY&date=...&i=N     -> one full snapshot
        Session recorder: one chain snapshot/min saved to ./replay/ while
        /api/chain is polled. Powers the dashboard's Replay mode.

    GET /api/ltp-history?symbol=NIFTY&strike=24000&side=CE
        -> {"points":[{"t":epoch,"ltp":...}]} — 1-min LTP samples of one
           strike/side, collected automatically while /api/chain is polled.
           Powers the per-leg mini price charts in the Builder.

    GET /api/history?symbol=NIFTY&days=1
        -> {"points": [{"t":..., "spot":..., "pcr":..., "atm_iv":...,
           "max_pain":..., "support":..., "resistance":..., "india_vix":...}]}
           Persisted across server restarts and browser reloads.

    GET /api/vix
        -> {"india_vix": 13.28}

    GET /api/fno-symbols
        -> {"symbols": [...], "count": N} — every symbol currently in
           NSE's F&O list, fetched live (not hardcoded).

    GET /api/health
        -> {"status": "ok"} — quick check that the server is up.
"""

from __future__ import annotations

import argparse
import csv as _csv_mod
import gzip as _gzip
import hashlib as _hashlib
import io as _io_mod
import json
import sys
import itertools
import threading
from urllib.parse import quote as _urlquote
import time
import concurrent.futures
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import nse_access as _acc      # HTTPS + the login that outside (non-LAN) clients must pass
import nse_trade as _trade_mod # the Scalping tab's order engine (paper by default)
import nse_trend as _trend_mod    # the tested trend rule (trend_eval.py): live read, forward log, Auto Trade's TREND
import nse_autotrade as _auto_mod # Auto Trade: follows the Trend Target Ribbon, server side
from urllib.parse import urlparse, parse_qs

try:
    from nse_options_strategy import (
        NSESession,
        NSEFetchError,
        parse_chain,
        find_atm_strike,
        infer_strike_gap,
        support_resistance,
        compute_pcr,
        compute_payout_distribution,
        classify_buildups,
        iv_skew_read,
        days_to_expiry,
        generate_strategies,
    )
    from nse_strategy_engine import build_strategy_list, LOT_SIZES
    import nse_lot_sizes
    import nse_history_store
    import nse_alerts
    import nse_paper_trades
    import nse_drafts
    import nse_span
    import nse_fno_movers
except ImportError as e:
    print(
        f"[ERROR] Could not import a required module ({e}) — make sure "
        "nse_options_strategy.py, nse_strategy_engine.py, nse_lot_sizes.py, "
        "nse_history_store.py, and nse_alerts.py are all in the SAME FOLDER "
        "as nse_chain_server.py.",
        file=sys.stderr,
    )
    sys.exit(1)

# Simple in-process guard so a misbehaving frontend (e.g. an over-eager
# auto-refresh) can't hammer NSE faster than its rate limit tolerates.
# Tuned for a 5s frontend poll: cache expires just under that interval so
# steady polling gets fresh data almost every time, while a burst of rapid
# requests (multiple tabs, quick expiry/symbol switching) still gets
# throttled. NOTE: polling NSE every 5s is meaningfully more aggressive
# than the original 30s default — if you see renewed 403s after running
# this for a while, that's NSE's rate limiting kicking back in; back off
# the frontend's auto-refresh interval if so.
MIN_SECONDS_BETWEEN_FETCHES = 3.0
CACHE_TTL_SECONDS = 4.0
_last_fetch_time = 0.0
_cache: dict[str, tuple[float, dict]] = {}

# Track intraday OHLC for each symbol (populated from chain fetches + allIndices)
_session_ohlc: dict[str, dict] = {}   # symbol → {open,high,low,close,prev_close,date}

# A single module-level NSESession that stays warm across requests.
# The option-chain endpoint populates it on every successful fetch.
# The movers endpoint reuses it to avoid paying the 2-second warm-up
# cost on a session that's already live.
_shared_fetcher: NSESession | None = None
_shared_fetcher_ts: float = 0.0
_SHARED_FETCHER_MAX_AGE = 270  # seconds — NSE cookies typically expire in ~5 min

# India VIX is symbol-independent (same value regardless of which index/stock
# you're viewing) and changes slowly relative to the option chain — cache it
# separately with a longer TTL so we're not re-fetching it on every poll.
VIX_CACHE_TTL_SECONDS = 15.0
_vix_cache: dict = {"value": None, "fetched_at": 0.0}

# ── Server telemetry ─────────────────────────────────────────────────────────
_SERVER_START_TIME: float = time.time()

# ── 15-minute OI momentum snapshots ─────────────────────────────────────────
# Separate from the session baseline — records a periodic snapshot every
# 15 minutes so we can show "what changed in the last 15 minutes" per strike,
# which is far more actionable for scalping than the session total.
_oi_snapshots: dict[str, list] = {}
_OI_SNAPSHOT_INTERVAL = 900  # 15 minutes

def _record_oi_snapshot(symbol: str, strikes: list) -> None:
    now = time.time()
    sym = symbol.upper()
    snaps = _oi_snapshots.setdefault(sym, [])
    if snaps and (now - snaps[-1]["ts"]) < _OI_SNAPSHOT_INTERVAL:
        return
    snaps.append({
        "ts": now,
        "oi": {s.strike: {"ce": s.ce_oi or 0, "pe": s.pe_oi or 0} for s in strikes},
    })
    if len(snaps) > 20:   # keep up to 5 hours of snapshots
        snaps.pop(0)

def _get_15m_oi_delta(symbol: str, strikes: list) -> dict:
    """Return {strike: (ce_15m, pe_15m)} vs the snapshot ≥15 min ago."""
    sym  = symbol.upper()
    snaps = _oi_snapshots.get(sym, [])
    now  = time.time()
    ref  = next((s for s in reversed(snaps) if (now - s["ts"]) >= _OI_SNAPSHOT_INTERVAL), None)
    if not ref:
        return {}
    result: dict[int, tuple[int, int]] = {}
    for s in strikes:
        prev = ref["oi"].get(s.strike, {"ce": 0, "pe": 0})
        result[s.strike] = ((s.ce_oi or 0) - prev["ce"], (s.pe_oi or 0) - prev["pe"])
    return result


# ── OI flow timeline (heatmap feed) ──────────────────────────────────────────
# Finer-grained than the 15-min snapshots: one column every 3 minutes storing
# ΔOI per strike vs the previous column. Piggybacks on chain fetches (no extra
# NSE calls), served via GET /api/oi-timeline?symbol=NIFTY in the grid shape
# the dashboard's heatmap expects.
# ── Session replay recorder ─────────────────────────────────────────────────
# Writes one full chain snapshot per minute to ./replay/SYMBOL_YYYY-MM-DD.jsonl
# so the dashboard can scrub back through the day after close. ~20-60KB/min.
import os as _os
# ══════════════════════════════════════════════════════════════════════
# .env LOADER
# Reads a .env file sitting next to this script and puts the values into
# the environment BEFORE anything else reads them. Precedence stays sane:
# a variable already exported in the shell wins over the file, and command
# line flags win over both.
# Loaded before anything below reads a setting: the session bounds are fixed at import.
# Candidate names for the settings file, in priority order. ".env" is the
# convention, but a plain "env" is common on machines where a leading dot makes
# the file awkward to see or edit - and silently loading nothing because of a
# filename is a miserable thing to debug, so accept both and say which was used.
_ENV_NAMES = ("env", ".env", ".env.local", "env.txt", ".env.txt")


def _find_dotenv() -> str:
    here = _os.path.dirname(_os.path.abspath(__file__))
    found = [n for n in _ENV_NAMES if _os.path.exists(_os.path.join(here, n))]
    if len(found) > 1:
        # A silent trap: edit the wrong one and your change simply never takes
        # effect, with nothing to indicate why. Say which is being used.
        print(f"[env] WARNING: multiple settings files present ({', '.join(found)}). "
              f"Using '{found[0]}' - edits to the others are IGNORED. "
              f"Delete or rename the spares to avoid confusion.")
    return _os.path.join(here, found[0]) if found else ""


def _load_dotenv(path: str = None) -> int:
    path = path or _os.environ.get("NSE_ENV_FILE") or _find_dotenv()
    if not path or not _os.path.exists(path):
        here = _os.path.dirname(_os.path.abspath(__file__))
        print(f"[env] no settings file found in {here} "
              f"(looked for: {', '.join(_ENV_NAMES)})")
        return 0
    n = 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in _os.environ:      # shell wins over the file
                    _os.environ[k] = v
                    n += 1
    except Exception as e:  # noqa: BLE001
        print(f"[env] could not read {path}: {e}")
        return 0
    if n:
        print(f"[env] loaded {n} setting(s) from {_os.path.basename(path)}")
    return n


_load_dotenv()

# ══════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════
# SESSION BOUNDS — updated for the Closing Auction Session (CAS)
#
# From 3 August 2026, SEBI's CAS changed the end of the trading day:
#   * continuous trading in F&O-eligible CASH stocks ends 15:15, then those
#     stocks go into a 20-minute auction that sets their closing price
#   * EQUITY DERIVATIVES keep trading until 15:40 - ten minutes past the old
#     close - so index options are live after the cash market has stopped
#   * the Nifty close is now derived from CAS equilibrium prices, which is why
#     3 August saw a ~200-point move in the final minutes
#
# Index options themselves are NOT in the auction; they trade continuously to
# 15:40. So a dashboard that stops at 15:30 silently drops the last ten
# minutes of options trading from candles, OI flow, alerts and every archive
# the historical panels read - during a window where price discovery is
# unusually active because the underlying close is landing.
# ══════════════════════════════════════════════════════════════════════
SESSION_OPEN_MIN = 9 * 60 + 15         # 09:15 IST
SESSION_END_MIN = int(_os.environ.get("NSE_SESSION_END_MIN", 15 * 60 + 40))   # env sets 945 (15:45) from 7 Dec 2026
CAS_CASH_CUTOFF_MIN = 15 * 60 + 15     # F&O cash stocks stop continuous trade
SESSION_LEN_MIN = SESSION_END_MIN - SESSION_OPEN_MIN                          # 390 at 15:45


def _in_session(mins: int) -> bool:
    """True for a minute inside the derivatives trading day (09:15-15:40)."""
    return SESSION_OPEN_MIN <= mins < SESSION_END_MIN


def _envbool_g(name: str, default: bool) -> bool:
    v = _os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")

# ══════════════════════════════════════════════════════════════════════
# RUN SETTINGS — edit these if you start the server by pressing ▶ Run in an
# IDE (PyCharm/VS Code) instead of typing a command line.
#
# Command-line flags, when given, always WIN over these values, so the two
# ways of starting the server never fight each other. Environment variables
# (NSE_LAN, NSE_POLL, NSE_PORT, NSE_POLL_INTERVAL, NSE_CHAIN_TTL) sit in
# between: they override these defaults but yield to explicit flags.
# ══════════════════════════════════════════════════════════════════════
# Market-data adapter: "nse" (scrape, polled), or a broker feed (streamed):
# "fyers", "zerodha" (Kite Connect) or "arrow".
# Set DATA_SOURCE in .env; this is only the fallback when .env is absent.
RUN_DATA_SOURCE = _os.environ.get("DATA_SOURCE", "nse").strip().lower()
if RUN_DATA_SOURCE in ("kite", "zerodha-kite"):
    RUN_DATA_SOURCE = "zerodha"
# Brokers served by an adapter with the Fyers adapter's interface. Every
# broker-specific branch below goes through _broker(), so adding one is a
# new adapter file plus an entry here - nothing else in the server changes.
BROKER_SOURCES = ("fyers", "zerodha")
_BROKER_NAMES = {"fyers": "Fyers", "zerodha": "Zerodha", "arrow": "Arrow", "nse": "NSE"}
BROKER_NAME = _BROKER_NAMES.get(RUN_DATA_SOURCE, RUN_DATA_SOURCE)
# per broker: token-file env var, default token file, login script, auto-login switch
_BROKER_LOGIN = {
    "fyers": ("FYERS_TOKEN_FILE", ".fyers_token", "fyers_login.py", "NSE_FYERS_AUTO_LOGIN"),
    "zerodha": ("ZERODHA_TOKEN_FILE", ".zerodha_token", "zerodha_login.py", "NSE_ZERODHA_AUTO_LOGIN"),
}


def _is_broker() -> bool:
    return RUN_DATA_SOURCE in BROKER_SOURCES


def _broker():
    """The active broker adapter module (Fyers or Zerodha)."""
    if RUN_DATA_SOURCE == "zerodha":
        import nse_adapter_zerodha as _m
    else:
        import nse_adapter_fyers as _m
    return _m

RUN_LAN = True            # True  -> reachable from other computers (binds 0.0.0.0)
                          # False -> this machine only (127.0.0.1)
RUN_PORT = 8765
RUN_POLL = "NIFTY,BANKNIFTY"   # symbols kept warm in the background; "" to disable.
                               # With polling on, NSE sees one request per symbol
                               # per cycle no matter how many browsers are open.
RUN_POLL_INTERVAL = 5.0   # seconds between background polls per symbol
RUN_TTL = 8.0             # seconds a cached chain counts as fresh
RUN_REFRESH_WEIGHTS = False  # fetch live index constituent weights at startup.
                             # Off by default because it costs an NSE round
                             # trip on every boot; turn it on after a quarterly
                             # rebalance (Mar/Jun/Sep/Dec) or when a
                             # constituent changes, then turn it back off.
RUN_RECONCILE = True       # periodically re-check today's candles for holes,
                           # fill them, and upgrade Yahoo-filled minutes to NSE
                           # data once the authoritative feed recovers
RUN_RECONCILE_INTERVAL = 300.0   # seconds between sweeps

RUN_KEEP_AWAKE = True     # stop the OS suspending this process when the
                          # machine is locked or idle (macOS caffeinate /
                          # Windows SetThreadExecutionState / systemd-inhibit)

# ── Alert engine (server-side detection, streamed to every browser) ──
# Tuned for Nifty. The two gates are ANDed, and the original 8%/3% pair was
# mismatched: 8% OI on a 400k-contract strike means 32,000 contracts inside
# two minutes (a news spike, not positioning), while 3% on a 40-rupee option
# is 1.2 points, which tick noise crosses constantly. Loosening OI and
# tightening premium lets real position building through and keeps jitter out.
RUN_ALERT_OI_PCT = 3.0     # min |open-interest change| %
RUN_ALERT_PREM_PCT = 6.0   # min |premium change| % (both must be crossed)
RUN_ALERT_NEAR_PCT = 1.5   # only strikes within this % of spot. Nifty moves
                           # ~0.6-1% a session, so +/-1.5% (about 15 strikes)
                           # covers what price can reach; wider drags in thin
                           # strikes whose small OI base trips the % gate cheaply
RUN_ALERT_WINDOW = 90.0    # seconds between the two compared snapshots
RUN_ALERT_COOLDOWN = 300.0 # per strike+side, seconds before it can fire again
RUN_ALERT_CLOSING = True   # also announce unwinding and short covering, not
                           # just freshly-opened positions. Closing flow at a
                           # level price is approaching is often the earlier
                           # signal - a wall being abandoned precedes the break.
RUN_ALERT_MIN_OI = 4000    # absolute contract floor, to reject THIN strikes
                           # only. A 3% move on a 150k-OI strike is just 4,500
                           # contracts, so a floor above ~9,000 cancels the
                           # percentage gate and the two filters fight each
                           # other into silence. 4,000 is about 53 lots.
RUN_ALERT_MAX = 6          # extra same-category events per cycle (all 4
                           # categories always get through regardless)

# ══════════════════════════════════════════════════════════════════════
# ALERT STREAM — the server detects alerts and PUSHES them to browsers.
#
# Previously each browser watched the chain itself and then argued over who
# should speak. That had too many moving parts: different refresh timings,
# per-machine toggles, claims taken by muted tabs. Now:
#   * the server compares consecutive chain snapshots and raises the events
#   * every connected browser holds an open SSE connection (so the server
#     knows exactly which systems are live, and how many tabs each has)
#   * for each alert the server elects ONE tab per machine as the speaker and
#     marks the payload accordingly, so audio never overlaps on a PC while
#     every separate computer still announces once
# ══════════════════════════════════════════════════════════════════════
_sse_clients: list = []          # [{"id","ip","q","ts"}]
_sse_lock = threading.Lock()
_flow_prev: dict = {}            # symbol -> {"ts":, "m": {strike: (ce_oi, pe_oi, ce_ltp, pe_ltp)}}
_flow_fired: dict = {}           # dedupe key -> ts
ALERT_CFG = {
    "oi_pct": float(_os.environ.get("NSE_ALERT_OI_PCT", RUN_ALERT_OI_PCT)),
    "prem_pct": float(_os.environ.get("NSE_ALERT_PREM_PCT", RUN_ALERT_PREM_PCT)),
    "near_pct": float(_os.environ.get("NSE_ALERT_NEAR_PCT", RUN_ALERT_NEAR_PCT)),
    # Band for flow alerts, in sigma of the expected session move. 1.5 covers
    # the strikes price can realistically reach plus the walls just beyond,
    # and excludes the far wings where most activity is spread legs and
    # margin-relief hedges rather than a directional view.
    "sigma_mult": float(_os.environ.get("NSE_FLOW_SIGMA", 1.5)),
    "window": float(_os.environ.get("NSE_ALERT_WINDOW", RUN_ALERT_WINDOW)),
    "cooldown": float(_os.environ.get("NSE_ALERT_COOLDOWN", RUN_ALERT_COOLDOWN)),
    # ceiling on EXTRA same-category events; distinct categories always pass
    "max_per_cycle": int(_os.environ.get("NSE_ALERT_MAX", RUN_ALERT_MAX)),
    "min_oi": float(_os.environ.get("NSE_ALERT_MIN_OI", RUN_ALERT_MIN_OI)),
    # emit closing flow (unwinding / short covering) as well as fresh positions
    "closing_flow": _os.environ.get("NSE_ALERT_CLOSING", str(RUN_ALERT_CLOSING)).strip().lower()
                    in ("1", "true", "yes", "on"),
}

_sse_seq = itertools.count(1)

def _sse_register(ip: str):
    import queue as _q
    # monotonic counter, not a timestamp: two tabs connecting in the same
    # millisecond used to collide and both be elected speaker.
    cl = {"id": f"{ip}#{next(_sse_seq)}", "ip": ip, "q": _q.Queue(maxsize=50),
          "ts": time.time(), "seq": next(_sse_seq)}
    with _sse_lock:
        _sse_clients.append(cl)
    return cl

def _sse_unregister(cl):
    with _sse_lock:
        try:
            _sse_clients.remove(cl)
        except ValueError:
            pass

_sse_last = {"ts": 0.0, "type": ""}


def _sse_broadcast(event: dict):
    """Send an event to every client, electing one speaker per machine."""
    _sse_last.update(ts=time.time(), type=str(event.get("type") or ""))
    with _sse_lock:
        by_ip = {}
        for cl in _sse_clients:
            by_ip.setdefault(cl["ip"], []).append(cl)
        # the oldest connection on each machine is that machine's speaker
        speakers = {ip: sorted(cls, key=lambda x: x["seq"])[0]["id"] for ip, cls in by_ip.items()}
        targets = list(_sse_clients)
    for cl in targets:
        payload = dict(event)
        payload["speak"] = (speakers.get(cl["ip"]) == cl["id"])
        payload["client_id"] = cl["id"]
        try:
            cl["q"].put_nowait(payload)
        except Exception:
            pass          # slow client: drop rather than block the detector

_m920: dict = {}          # symbol -> frozen levels for the day
_m920_fired: dict = {}    # "symbol|label" -> ts

def _ist_minutes(ts=None):
    g = time.gmtime((ts or time.time()) + 5 * 3600 + 1800)
    return g.tm_hour * 60 + g.tm_min, time.strftime("%Y-%m-%d", g)

def _price_at_920(symbol: str, day: str):
    """The index price at 09:20 IST today, for a freeze that runs late.

    Returns (price, source) or (None, reason). Tries the 1-minute Fyers
    history first - one request, once per symbol per day - then the server's
    own per-minute tick archive.
    """
    def _ist_min(ts):
        g = time.gmtime(ts + 5 * 3600 + 1800)
        return g.tm_hour * 60 + g.tm_min
    if _is_broker():
        try:
            _fy9 = _broker()
            best = None
            for c in _fy9.fetch_candles(symbol, 1, 1) or []:
                m = _ist_min(c["t"])
                if m == 559:                       # the 09:19 bar closes at 09:20
                    return float(c["c"]), f"{RUN_DATA_SOURCE} 09:19 close"
                if m < 560:
                    best = float(c["c"])
            if best:
                return best, f"{RUN_DATA_SOURCE}, last bar before 09:20"
        except Exception as e:  # noqa: BLE001
            print(f"[9:20] {symbol}: history lookup failed ({e})")
    try:
        path = _os.path.join(_TICK_DIR, f"{symbol}_{day}.csv")
        best = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.strip().split(",")
                if len(p) < 2:
                    continue
                ts, px = float(p[0]), float(p[1])
                m = _ist_min(ts)
                if 555 <= m < 560:
                    best = px                      # last sample before 09:20
                elif m >= 560 and best is None:
                    return px, "tick archive, first sample after 09:20"
        if best:
            return best, "tick archive"
    except Exception:
        pass
    return None, "none"


def _m920_levels(symbol: str, data: dict):
    """Freeze the 09:20 reference lines once per day, per symbol."""
    mins, day = _ist_minutes()
    cur = _m920.get(symbol)
    if cur and cur["day"] == day:
        return cur
    if mins < 560:                     # before 09:20 IST
        return None
    spot, iv = data.get("underlying_value"), data.get("atm_iv")
    if not spot or not iv:
        return None
    # Anchor on the price AT 09:20, not the price at whatever moment this first
    # runs. It froze on the first fetch after 09:20, so an index nobody had
    # opened - or any index after a mid-session restart - got levels built on
    # the afternoon price (FINNIFTY froze at 14:40 today). Late freezes now
    # look the 09:20 price up; the live spot is used only when it IS 09:20.
    src = "live"
    if mins > 561:
        px920, src = _price_at_920(symbol, day)
        if px920:
            spot = px920
        else:
            src = "LATE - no 09:20 price found, using current spot"
    sigma = spot * (iv / 100.0) * (1.0 / 365.0) ** 0.5
    lv = {"day": day, "spot920": spot, "sigma": sigma, "iv": iv, "src": src,
          "EOR+1": spot + sigma, "EOR": spot + 0.5 * sigma,
          "EOS": spot - 0.5 * sigma, "EOS-1": spot - sigma}
    _m920[symbol] = lv
    print(f"[9:20] {symbol} frozen: spot {spot:.1f} sigma {sigma:.1f} "
          f"EOR {lv['EOR']:.0f} EOS {lv['EOS']:.0f} [{src}]")
    return lv

def _m920_detect(symbol: str, data: dict):
    """Raise a touch alert when spot reaches a frozen 09:20 line.

    The fired-history lives HERE, not in each browser: previously every system
    kept its own cooldown map, so a machine that had already seen a touch
    stayed silent while another announced it — alerts appeared to work on some
    systems and not others.
    """
    lv = _m920_levels(symbol, data)
    spot = data.get("underlying_value")
    if not lv or not spot:
        return
    tol = max(4.0, spot * 0.0006)
    now = time.time()
    for lab in ("EOR+1", "EOR", "EOS", "EOS-1"):
        v = lv[lab]
        if abs(spot - v) > tol:
            continue
        key = f"{symbol}|{lab}"
        if now - _m920_fired.get(key, 0) < 600:
            continue
        _m920_fired[key] = now
        kind = "resistance extension" if lab == "EOR+1" else "resistance" if lab == "EOR" \
            else "support" if lab == "EOS" else "support extension"
        spoken = lab.replace("+1", " plus one").replace("-1", " minus one")
        _sse_broadcast({
            "type": "m920", "symbol": symbol, "ts": now, "label": lab,
            "level": round(v, 1), "spot": round(spot, 1), "kind": kind,
            "text": f"Price touching {spoken} at {int(round(v))}, the nine twenty {kind} line",
        })

# ── candle helpers shared by every client ─────────────────────────────
def _sess_bucket(ts, mins: int) -> int:
    """Start of the N-minute bucket holding ts, counted from 09:15 IST.

    Epoch alignment only happens to put 09:15 on a boundary for 1, 3, 5 and
    15 minutes (09:15 IST is 13,500 s into the UTC day); 2- and 10-minute bars
    would start at 09:14 and 09:10. Anchoring on the session open is right for
    every interval and identical to the old result for the four that worked."""
    step = int(mins) * 60
    ts = int(ts)
    anchor = (ts + 19800) // 86400 * 86400 - 19800 + 555 * 60
    return anchor + (ts - anchor) // step * step


def _aggregate_candles(rows, interval: int):
    """Build N-minute candles from 1-minute ones, buckets aligned to 09:15 IST."""
    if not rows or interval <= 1:
        return rows or []
    step = interval * 60
    out, cur = [], None
    for cd in rows:
        b = _sess_bucket(cd["t"], interval)
        if cur is None or cur["t"] != b:
            if cur:
                out.append(cur)
            cur = {"t": b, "o": cd["o"], "h": cd["h"], "l": cd["l"], "c": cd["c"],
                   "v": cd.get("v", 0) or 0, "n": cd.get("n", 1) or 1}
        else:
            cur["h"] = max(cur["h"], cd["h"]); cur["l"] = min(cur["l"], cd["l"])
            cur["c"] = cd["c"]; cur["v"] = (cur["v"] or 0) + (cd.get("v", 0) or 0)
            cur["n"] += cd.get("n", 1) or 1
    if cur:
        out.append(cur)
    return out


_archive_lock = threading.Lock()
_archive_last: dict = {}      # symbol -> (day, last minute written, last close)

def _archive_minutes(symbol: str, rows) -> None:
    """Keep the on-disk minute archive current from the 1-minute history.

    It used to be rewritten by EVERY /api/intraday-candles request - so each
    open browser rewrote the whole file every five seconds, two requests at
    once raced on the same temp file, and a chart on 5-minute bars wrote
    5-minute closes into minute slots. Now: 1-minute data only, under a lock,
    a unique temp file, and only when a new minute (or a changed last close)
    has actually arrived.
    """
    if not rows:
        return
    try:
        day = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 5 * 3600 + 1800))
        today = [cd for cd in rows
                 if time.strftime("%Y-%m-%d", time.gmtime(cd["t"] + 5 * 3600 + 1800)) == day]
        if not today:
            return
        last_m, last_c = int(today[-1]["t"] // 60), today[-1]["c"]
        with _archive_lock:
            if _archive_last.get(symbol) == (day, last_m, last_c):
                return
            apath_f = _os.path.join(_TICK_DIR, f"{symbol}_{day}.csv")
            _os.makedirs(_TICK_DIR, exist_ok=True)
            existing = {}
            if _os.path.exists(apath_f):
                with open(apath_f, encoding="utf-8") as fh:
                    for line in fh:
                        p = line.strip().split(",")
                        if len(p) >= 2:
                            try:
                                existing[int(float(p[0]) // 60)] = float(p[1])
                            except Exception:
                                pass
            for cd in today:
                existing[int(cd["t"] // 60)] = cd["c"]
            tmp = f"{apath_f}.{threading.get_ident()}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                for m in sorted(existing):
                    fh.write(f"{m * 60},{existing[m]}\n")
            _os.replace(tmp, apath_f)
            _archive_last[symbol] = (day, last_m, last_c)
    except Exception as e:  # noqa: BLE001
        print(f"[fyers] archive write failed: {e}")


# ══════════════════════════════════════════════════════════════════════
# INDICATOR WARM-UP: the previous trading session(s) of 1-minute bars
# ══════════════════════════════════════════════════════════════════════
# EMAs, RSI, ATR and the Trend Target Ribbon all need history before their
# first value means anything. Seeded at 09:15 from nothing, an EMA 50 is
# guessing for the first hour and the ribbon cannot flip until ~40 bars in.
# The chart is sent the previous session(s) as warm-up bars: indicators run
# over them, only today is drawn.
#
# API cost is bounded and small. A completed session never changes, so each
# one is fetched ONCE (one history call per symbol per session) and kept on
# disk; the server also saves today's own bars after the close, so tomorrow's
# warm-up usually costs nothing at all. Weekends and NSE trading holidays are
# skipped without asking the broker; a weekday the broker returns empty for
# (an unlisted holiday) is skipped too and not re-asked for 15 minutes.
_NSE_HOLIDAYS_BUILTIN = {
    # NSE equity / F&O trading holidays 2026 (NSE circular, Dec 2025)
    "2026-01-15", "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26",
    "2026-09-14", "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24",
    "2026-12-25",
}
_WARM_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "warm_cache")
_warm_mem: dict = {}          # (symbol, day) -> 1-minute bars of that session
_warm_miss: dict = {}         # (symbol, day) -> time an empty answer came back
_warm_lock = threading.Lock()
_warm_sym_locks: dict = {}
_warm_stats = {"broker_calls": 0, "disk_hits": 0, "saved_close": 0, "last": ""}


def _nse_holidays() -> set:
    """Built-in NSE holidays plus any listed in NSE_HOLIDAYS (comma separated
    YYYY-MM-DD) - so next year's list, or a special closure, is one env line."""
    extra = {d.strip() for d in (_os.environ.get("NSE_HOLIDAYS") or "").split(",") if d.strip()}
    return _NSE_HOLIDAYS_BUILTIN | extra


def _is_trading_day(day: str) -> bool:
    try:
        import datetime as _dt
        wd = _dt.date(*(int(x) for x in day.split("-"))).weekday()
    except Exception:
        return False
    return wd < 5 and day not in _nse_holidays()


def _shift_day(day: str, n: int) -> str:
    y, m, d = (int(x) for x in day.split("-"))
    import datetime as _dt
    return (_dt.date(y, m, d) + _dt.timedelta(days=n)).isoformat()


def _prev_trading_days(base: str, limit: int = 12, max_back: int = 30) -> list:
    """Up to `limit` trading days strictly before `base`, newest first."""
    out, d = [], base
    for _ in range(max_back):
        d = _shift_day(d, -1)
        if _is_trading_day(d):
            out.append(d)
            if len(out) >= limit:
                break
    return out


def _warm_days_cfg() -> int:
    try:
        return max(0, min(5, int(_os.environ.get("NSE_WARM_DAYS", "2"))))
    except ValueError:
        return 2


def _warm_path(symbol: str, day: str) -> str:
    return _os.path.join(_WARM_DIR, f"{symbol}_{day}.json")


def _warm_write(symbol: str, day: str, bars: list) -> None:
    try:
        _os.makedirs(_WARM_DIR, exist_ok=True)
        path = _warm_path(symbol, day)
        tmp = f"{path}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"symbol": symbol, "day": day, "bars": bars}, fh, separators=(",", ":"))
        _os.replace(tmp, path)
        # keep two weeks; older sessions are never asked for
        cutoff = time.time() - 15 * 86400
        for f in _os.listdir(_WARM_DIR):
            fp = _os.path.join(_WARM_DIR, f)
            if f.endswith(".json") and _os.path.getmtime(fp) < cutoff:
                _os.remove(fp)
    except Exception as e:  # noqa: BLE001
        print(f"[warm] could not save {symbol} {day}: {e}")


def _session_bars(symbol: str, day: str) -> list:
    """1-minute OHLCV for one COMPLETED session: memory, then disk, then one
    broker history call. Never asks the broker for today or a non-trading day."""
    key = (symbol, day)
    with _warm_lock:
        if key in _warm_mem:
            return _warm_mem[key]
        miss = _warm_miss.get(key)
    if miss and time.time() - miss < 900:
        return []
    path = _warm_path(symbol, day)
    if _os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                bars = json.load(fh).get("bars") or []
            if bars:
                with _warm_lock:
                    _warm_mem[key] = bars
                _warm_stats["disk_hits"] += 1
                return bars
        except Exception:
            pass
    if not _is_broker() or day >= _ctx_day() or not _is_trading_day(day):
        return []
    try:
        _warm_stats["broker_calls"] += 1
        raw = _broker().fetch_candles(symbol, 1, 1, on_date=day) or []
    except Exception as e:  # noqa: BLE001
        print(f"[warm] {symbol} {day}: history failed: {e}")
        raw = []
    bars = [{"t": int(b["t"]), "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"],
             "v": b.get("v", 0) or 0} for b in raw if b.get("c")]
    with _warm_lock:
        if bars:
            _warm_mem[key] = bars
            _warm_miss.pop(key, None)
            if len(_warm_mem) > 60:
                for k in list(_warm_mem)[:20]:
                    _warm_mem.pop(k, None)
        else:
            _warm_miss[key] = time.time()
    if bars and len(bars) >= 300:          # a full session: keep it for good
        _warm_write(symbol, day, bars)
    print(f"[warm] {symbol} {day}: {len(bars)} bar(s) from {RUN_DATA_SOURCE}"
          f"{' - empty (holiday or no data), skipped' if not bars else ''}")
    return bars


def _warm_bars(symbol: str, base_day: str, n: int):
    """The `n` trading sessions before base_day, oldest first, as one list of
    1-minute bars plus the dates used. Skips sessions that come back empty."""
    if n <= 0:
        return [], []
    with _warm_lock:
        lk = _warm_sym_locks.setdefault(symbol, threading.Lock())
    with lk:                                   # one fetch per symbol at a time
        got = []
        for day in _prev_trading_days(base_day, limit=n + 4):
            bars = _session_bars(symbol, day)
            if bars:
                got.append((day, bars))
                if len(got) >= n:
                    break
    got.reverse()
    days = [d for d, _ in got]
    out = [b for _, bs in got for b in bs]
    _warm_stats["last"] = f"{symbol} {', '.join(days) or 'none'}"
    return out, days


def _warm_save_today(symbol: str, rows) -> None:
    """After the close, today's own 1-minute bars become tomorrow's warm-up -
    saved from data already fetched for the chart, so it costs no API call."""
    try:
        if not rows:
            return
        day = _ctx_day()
        g = time.gmtime(time.time() + 19800)
        if g.tm_hour * 60 + g.tm_min < 15 * 60 + 45 or not _is_trading_day(day):
            return
        if (symbol, day) in _warm_mem or _os.path.exists(_warm_path(symbol, day)):
            return
        bars = [{"t": int(b["t"]), "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"],
                 "v": b.get("v", 0) or 0} for b in rows
                if time.strftime("%Y-%m-%d", time.gmtime(b["t"] + 19800)) == day]
        if len(bars) < 300:
            return
        with _warm_lock:
            _warm_mem[(symbol, day)] = bars
        _warm_write(symbol, day, bars)
        _warm_stats["saved_close"] += 1
        print(f"[warm] saved today's {len(bars)} bars for {symbol} - tomorrow's warm-up needs no API call")
    except Exception as e:  # noqa: BLE001
        print(f"[warm] could not save today's session: {e}")


# ══════════════════════════════════════════════════════════════════════
# PARTICIPANT-WISE OPEN INTEREST (NSE archives, published after the close)
# ══════════════════════════════════════════════════════════════════════
_POI_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "participant_oi")
_POI_URLS = ("https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d}.csv",
             "https://archives.nseindia.com/content/nsccl/fao_participant_oi_{d}.csv")
_poi_miss: dict = {}            # day -> time a download found nothing (retried after 10 min)
_poi_lock = threading.Lock()
_POI_COLS = {                   # normalised header -> field
    "futureindexlong": "fut_idx_long", "futureindexshort": "fut_idx_short",
    "futurestocklong": "fut_stk_long", "futurestockshort": "fut_stk_short",
    "optionindexcalllong": "opt_idx_call_long", "optionindexputlong": "opt_idx_put_long",
    "optionindexcallshort": "opt_idx_call_short", "optionindexputshort": "opt_idx_put_short",
    "optionstockcalllong": "opt_stk_call_long", "optionstockputlong": "opt_stk_put_long",
    "optionstockcallshort": "opt_stk_call_short", "optionstockputshort": "opt_stk_put_short",
    "totallongcontracts": "total_long", "totalshortcontracts": "total_short",
}


def _poi_parse(txt: str):
    """Rows keyed Client / DII / FII / Pro / TOTAL, columns found by NAME (the
    file has a title line above the header, and spacing that varies)."""
    import re as _re
    norm = lambda x: _re.sub(r"[^a-z]", "", str(x).lower())
    hdr, out = None, {}
    for line in (txt or "").splitlines():
        parts = [p.strip().strip('"') for p in line.split(",")]
        if hdr is None:
            if parts and norm(parts[0]) == "clienttype":
                hdr = [_POI_COLS.get(norm(h)) for h in parts]
            continue
        who = {"client": "Client", "dii": "DII", "fii": "FII", "pro": "Pro", "total": "TOTAL"}.get(norm(parts[0]))
        if not who:
            continue
        row = {}
        for k, v in zip(hdr[1:], parts[1:]):
            if k:
                try:
                    row[k] = float(v.replace(",", "") or 0)
                except ValueError:
                    row[k] = 0.0
        if "fut_idx_long" in row:
            out[who] = row
    return out if {"FII", "Client"} <= set(out) else None


def _poi_get(day: str):
    """One session's file: disk, else one NSE download (kept for good)."""
    path = _os.path.join(_POI_DIR, f"{day}.json")
    if _os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh), False
        except Exception:
            pass
    m = _poi_miss.get(day)
    if m and time.time() - m < 600:
        return None, False
    d = f"{day[8:10]}{day[5:7]}{day[0:4]}"
    sess = _warm_nse_fetcher()
    got = None
    for u in _POI_URLS:
        try:
            r = (sess.session if sess else __import__("requests")).get(
                u.format(d=d), timeout=12,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
                         "Referer": "https://www.nseindia.com/all-reports-derivatives"})
            if r.status_code == 200:
                got = _poi_parse(r.text)
                if got:
                    break
        except Exception:
            continue
    if not got:
        _poi_miss[day] = time.time()
        return None, True
    try:
        _os.makedirs(_POI_DIR, exist_ok=True)
        tmp = f"{path}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(got, fh)
        _os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001
        print(f"[participant-oi] could not cache {day}: {e}")
    return got, True


def _poi_series(n: int, want: str = None):
    """The last `n` published sessions up to `want` (default: today if it is
    out, else the session before), oldest first. Weekends and NSE holidays
    are skipped without asking; a day not yet published is retried later."""
    today = _ctx_day()
    end = want or today
    days = ([end] if _is_trading_day(end) else []) + _prev_trading_days(end, limit=n + 3, max_back=n * 2 + 20)
    series, dl, cached = [], 0, 0
    with _poi_lock:
        for day in days:
            if day > today:
                continue
            if day == today:
                lt = time.gmtime(time.time() + 19800)
                if lt.tm_hour * 60 + lt.tm_min < 17 * 60 + 30:      # not out before ~17:30
                    continue
            g, fresh = _poi_get(day)
            if fresh:
                dl += 1
                time.sleep(0.25)                                     # gentle on the archive
            elif g:
                cached += 1
            if g:
                series.append({"date": day, "rows": g})
            if len(series) >= n:
                break
    series.reverse()
    return {"series": series, "downloaded": dl, "cached": cached,
            "why": None if series else "No participant OI file could be fetched (NSE unreachable or not yet published)."}


def _sse_broadcast_ticks(event: dict) -> None:
    """Fan price ticks out to every connected tab.

    Deliberately different from _sse_broadcast: no speaker election (every
    browser wants prices, only one should speak alerts) and a full queue is
    skipped rather than waited on, so one slow laptop cannot stall the feed
    for everyone.
    """
    _sse_last.update(ts=time.time(), type="ticks")
    with _sse_lock:
        targets = list(_sse_clients)
    if not targets:
        return
    # Serialised ONCE for all clients. Each tab's thread used to json.dumps
    # the same batch itself, four times a second, so every extra browser
    # added a full encode of the whole tick batch - under the GIL, competing
    # with the thread receiving ticks from Fyers.
    raw = f"data: {json.dumps(event)}\n\n".encode()
    ev2 = {"__raw": raw}
    for cl in targets:
        try:
            cl["q"].put_nowait(ev2)
        except Exception:
            pass


def _bs_delta(S: float, K: float, T: float, sigma: float, is_call: bool,
              r: float = 0.07) -> float:
    """Black-Scholes delta. The standard formula, not an approximation.

    An earlier version used a tanh curve fitted by eye. Tested against this it
    was accurate near expiry and out by as much as 0.28 further out - which
    would have introduced a fresh systematic bias while claiming to remove one.
    The closed form costs a logarithm and an error function, which is nothing
    at this call rate, and it is exactly right at every strike and expiry.
    """
    try:
        if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
            # at expiry delta is a step: 1 for an in-the-money call, else 0
            itm = S > K if is_call else S < K
            return (1.0 if itm else 0.0) if is_call else (-1.0 if itm else 0.0)
        d1 = (_math.log(S / K) + (r + sigma * sigma / 2.0) * T) / (sigma * _math.sqrt(T))
        # Self-contained on purpose: the only _norm_cdf in this file is nested
        # inside another function and invisible from here. Reaching for a name
        # that exists somewhere in the file is exactly the mistake that has
        # bitten this code repeatedly.
        nd1 = 0.5 * (1.0 + _math.erf(d1 / _math.sqrt(2.0)))
        return nd1 if is_call else nd1 - 1.0
    except Exception:  # noqa: BLE001
        return 0.0


def _flow_detect(symbol: str, data: dict):
    """Compare this snapshot with the last one and raise flow alerts."""
    try:
        strikes = data.get("strikes") or []
        spot = data.get("underlying_value")
        if not strikes or not spot:
            return
        now = time.time()
        # spot is stored so the next pass can tell how much of a premium move
        # the underlying already explains
        # Bid and ask are stored so the classifier can ask WHERE the premium
        # settled rather than only which way it moved. A print at the offer and
        # a print at the bid are the same premium change from opposite
        # initiators, and premium direction alone cannot separate them.
        snap = {"ts": now, "spot": spot,
                "q": {s.get("strike"): (s.get("ce_bid") or 0, s.get("ce_ask") or 0,
                                        s.get("pe_bid") or 0, s.get("pe_ask") or 0)
                      for s in strikes if s.get("strike")},
                "m": {s.get("strike"): (s.get("ce_oi") or 0, s.get("pe_oi") or 0,
                                                   s.get("ce_ltp") or 0, s.get("pe_ltp") or 0)
                                 for s in strikes if s.get("strike")}}
        prev = _flow_prev.get(symbol)
        if not prev:
            _flow_prev[symbol] = snap
            return
        if now - prev["ts"] < ALERT_CFG["window"]:
            return
        _flow_prev[symbol] = snap
        events = []
        # ── restrict to strikes that MATTER today ────────────────────
        # A fixed percentage is the wrong band, and it is wrong differently on
        # each instrument: 1.5% is 2.2 sigma on Nifty but 1.85 on BankNifty,
        # so the same setting reaches strikes Nifty will not see all day while
        # barely covering BankNifty.
        #
        # Far OTM flow is also poor signal regardless of width. Much of it is
        # spread legs and margin-relief hedges - a seller buying a far wing to
        # convert a naked short into a spread - which says nothing about
        # direction. Those strikes generate alerts that cannot be traded.
        #
        # The band is now the expected move: one sigma for the session, times
        # a multiplier that defaults to 1.5 so the walls just beyond reach are
        # still covered. It scales with volatility and with the instrument
        # without anyone maintaining a table.
        _sig_day = float(data.get("atm_iv") or 12.0) / 100.0
        _T_day = max(1e-6, float(data.get("dte") or 1.0) * (252.0 / 365.0) / 252.0)
        _sigma_pts = spot * _sig_day * _math.sqrt(min(_T_day, (252.0 / 365.0) / 252.0))
        _mult = float(_os.environ.get("NSE_FLOW_SIGMA", ALERT_CFG.get("sigma_mult", 1.5)))
        # never tighter than a couple of strikes, never wider than the old
        # fixed band - a guard against a bad IV print collapsing or exploding it
        _band = max(spot * 0.0035, min(spot * ALERT_CFG["near_pct"] / 100.0,
                                       _sigma_pts * _mult))
        for k, (ce, pe, cl_, pl) in snap["m"].items():
            if abs(k - spot) > _band:
                continue
            p = prev["m"].get(k)
            if not p:
                continue
            for side, oi_now, oi_old, l_now, l_old in (
                ("CE", ce, p[0], cl_, p[2]), ("PE", pe, p[1], pl, p[3])):
                if not oi_old or not l_old or not l_now:
                    continue
                oi_pct = (oi_now - oi_old) / oi_old * 100
                pr_pct = (l_now - l_old) / l_old * 100
                if abs(oi_pct) < ALERT_CFG["oi_pct"] or abs(pr_pct) < ALERT_CFG["prem_pct"]:
                    continue
                if abs(oi_now - oi_old) < ALERT_CFG.get("min_oi", 0):
                    continue          # too few contracts to be worth saying
                # Four flow types, not two. OI RISING is a new position being
                # opened; OI FALLING is an existing one being closed, and that
                # is the other half of the story - a wall being unwound as
                # price approaches it is often more actionable than fresh
                # writing somewhere far away. The client could ask for these
                # ("also unwinding/covering") but the server never sent them,
                # so the setting did nothing whenever the stream was live.
                # ── separate DEMAND from the delta effect ─────────────
                # "premium up = buying" ignores that an option's price moves
                # with the underlying whether or not anyone trades it. A put
                # with delta -0.42 gains 5% on a 10-point dip from delta alone,
                # so a routine pullback inside a rising session was announced
                # as "fresh put buying" - bearish - while the trend was up.
                # That is the behaviour reported.
                #
                # What the underlying already explains is not evidence of
                # demand; only the EXCESS is. There are no Greeks server-side,
                # so delta is approximated from moneyness - crude, but the
                # sign and rough magnitude are all this needs, and it is far
                # closer than assuming zero.
                d_spot = spot - prev.get("spot", spot)
                expected_pct = None
                if abs(d_spot) > 0.01 and l_old:
                    # Exact Black-Scholes delta - the standard formula, with
                    # no fitted constants to be wrong about.
                    _sig = float(data.get("atm_iv") or 12.0) / 100.0
                    _T = max(1e-6, float(data.get("dte") or 1.0) * (252.0 / 365.0) / 252.0)
                    dlt = _bs_delta(spot, k, _T, _sig, side == "CE")
                    expected_pct = (dlt * d_spot) / l_old * 100.0
                # ── direct read, when the book is available ───────────
                # Premium direction is an INFERENCE about who initiated. Where
                # the trade actually settled in the spread is an OBSERVATION of
                # it: near the ask means the buyer paid up, near the bid means
                # the seller accepted less. This replaces the inference rather
                # than supplementing it, and marks the event so the difference
                # is visible rather than assumed.
                aggressor = None
                _q = (snap.get("q") or {}).get(k)
                if _q:
                    _bid, _ask = (_q[0], _q[1]) if side == "CE" else (_q[2], _q[3])
                    if _ask > _bid > 0:
                        # position in the spread: 0 at the bid, 1 at the offer
                        pos = (l_now - _bid) / (_ask - _bid)
                        # only call it when the print is decisively one side;
                        # mid-market says nobody was in a hurry
                        if pos >= 0.65:
                            aggressor = "buy"
                        elif pos <= 0.35:
                            aggressor = "sell"
                if aggressor is not None:
                    buying = aggressor == "buy"
                    source = "book"
                elif expected_pct is not None:
                    excess = pr_pct - expected_pct
                    # the excess must be a real share of the move, not rounding
                    # noise sitting on top of a large delta effect
                    if abs(excess) < max(1.5, abs(expected_pct) * 0.35):
                        continue        # the underlying explains it: no signal
                    buying = excess > 0
                    source = "delta-adjusted premium"
                else:
                    buying = pr_pct > 0
                    source = "raw premium"
                opening = oi_pct > 0
                if opening:
                    # Standard OI/price interpretation, in the usual terms:
                    #   price up   + OI up   = long buildup
                    #   price down + OI up   = short buildup
                    #   price up   + OI down = short covering
                    #   price down + OI down = long unwinding
                    # "Long buildup in calls" is what a desk would say, and it
                    # states what happened rather than asserting who did it.
                    _inst = 'call' if side == 'CE' else 'put'
                    kind = f"{'long buildup' if buying else 'short buildup'} in {_inst}s"
                    # Two names on purpose. The desk term is precise and right
                    # for the screen and the log; the plain one is what a voice
                    # alert needs, because "long buildup in calls" has to be
                    # translated mid-trade and "call buying" does not.
                    # "call buying" is the standard shorthand for buyer-
                    # initiated flow, and it is what a voice alert can convey
                    # in two words. The why-clause carries the precision.
                    spoken = f"{_inst} {'buying' if buying else 'selling'}"
                    cat = ("ce" if side == "CE" else "pe") + ("Buy" if buying else "Sell")
                    # Say WHY, in one clause, and no bullish / bearish word: these
                    # flows did not call direction in bias_eval.py.
                    # Honest phrasing. Open interest rising creates one long
                    # AND one short - buying and selling are the same event
                    # from two sides, so "calls were bought" describes nothing.
                    # What the premium direction reveals is who was the
                    # AGGRESSOR: if premium rose as OI rose, buyers had to lift
                    # the offer to get filled; if it fell, sellers had to hit
                    # the bid. That is an inference from price pressure, not an
                    # observation of intent, and the wording now says so.
                    why = {
                        ("CE", True):  "buyers lifting the offer, positioning for upside",
                        ("CE", False): "sellers hitting the bid, resistance forming above",
                        ("PE", True):  "buyers lifting the offer, protection or downside bets",
                        ("PE", False): "sellers hitting the bid, support forming below",
                    }[(side, buying)]
                    # New positions are a stronger signal than positions being
                    # closed: someone is putting capital at risk on a view.
                    strength = "strong"
                else:
                    # premium up while OI falls = short covering; premium down
                    # while OI falls = long unwinding. Same standard table.
                    # premium up while OI falls = shorts buying back (covering)
                    # premium down while OI falls = longs giving up (unwinding)
                    covering = buying
                    side_word = "call" if side == "CE" else "put"
                    kind = f"{side_word} {'short covering' if covering else 'long unwinding'}"
                    spoken = f"{side_word} {'writers buying back' if covering else 'longs closing'}"
                    # Falling OI destroys a contract, so again both sides are
                    # closing. The premium direction says which of them was in
                    # more of a hurry to get out.
                    why = {
                        ("CE", True):  "shorts in a hurry to cover, resistance being removed",
                        ("CE", False): "longs in a hurry to exit, upside bets abandoned",
                        ("PE", True):  "shorts in a hurry to cover, support being withdrawn",
                        ("PE", False): "longs in a hurry to exit, downside bets abandoned",
                    }[(side, covering)]
                    # Closing positions says less than opening them: it tells
                    # you a view is being exited, not that a new one is held.
                    strength = "moderate"
                    cat = "cover" if covering else "unwind"
                if cat in ("cover", "unwind") and not ALERT_CFG.get("closing_flow", True):
                    continue
                fk = f"{symbol}|{k}|{side}"
                if now - _flow_fired.get(fk, 0) < ALERT_CFG["cooldown"]:
                    continue
                events.append({"fk": fk, "cat": cat, "strike": k, "side": side, "kind": kind,
                               "why": why, "strength": strength, "spoken": spoken,
                               "source": source,
                               "oi_pct": round(oi_pct, 1), "pr_pct": round(pr_pct, 1)})
        if not events:
            return
        # round-robin by category so calls are never crowded out by puts
        events.sort(key=lambda e: -abs(e["oi_pct"]))
        seen, ordered = set(), []
        for e in events:
            if e["cat"] not in seen:
                seen.add(e["cat"]); ordered.append(e)
        ordered += [e for e in events if e not in ordered]
        # Never drop a whole category: everything in the round-robin head (one
        # event per distinct category) is always emitted, and max_per_cycle
        # only limits the EXTRA same-category events after that. Previously a
        # cap of 3 silently killed the 4th category every cycle, which is why
        # one of call/put buying/selling could go permanently unheard.
        head = len(seen)
        limit = max(head, ALERT_CFG["max_per_cycle"])
        for e in ordered[:limit]:
            _flow_fired[e["fk"]] = now
            _sse_broadcast({
                "type": "flow", "symbol": symbol, "ts": now,
                "text": (f"{e['kind']} at {int(e['strike'])}, open interest up "
                         f"{abs(e['oi_pct']):.0f} percent, premium "
                         f"{'up' if e['pr_pct'] > 0 else 'down'} {abs(e['pr_pct']):.0f} percent"),
                **e})
    except Exception as ex:  # noqa: BLE001
        print(f"[alerts] detect failed: {ex}")

# ══════════════════════════════════════════════════════════════════════
# SHARED CHAIN CACHE — one NSE request serves every connected browser.
#
# Without this, five open tabs meant five identical NSE fetches every
# refresh: wasteful, slower, and a fast route to NSE rate-limiting or an
# IP block. Now the server owns the data:
#   * every /api/chain response is cached per (symbol, expiry, band)
#   * a request inside the freshness window is served from memory, with
#     no network call at all
#   * when the cache IS stale, ONE request does the fetch while the others
#     wait on the same lock and then read the result (request coalescing),
#     so a simultaneous refresh by ten clients still makes one NSE call
#   * an optional background poller keeps hot symbols warm on its own, so
#     clients almost always hit a warm cache
# ══════════════════════════════════════════════════════════════════════
_CHAIN_TTL = float(_os.environ.get("NSE_CHAIN_TTL", RUN_TTL))     # seconds a snapshot counts as fresh
_chain_cache: dict = {}          # key -> {"data":..., "ts": epoch, "hits": n}
_chain_locks: dict = {}          # key -> threading.Lock (one fetcher per key)
_chain_meta_lock = threading.Lock()
_cache_stats = {"served": 0, "from_cache": 0, "fetches": 0, "coalesced": 0, "clients": {}}

def _cache_key(symbol: str, expiry, band: int) -> str:
    return f"{symbol}|{expiry or 'near'}|{band}"

def _cached_chain(symbol: str, expiry, band: int, client: str = "?", max_age: float = 0.0):
    """Return a chain response, fetching from NSE only when genuinely needed.

    Returns (data, meta) where meta describes how the request was served so
    the UI can show whether it hit cache and how old the data is.

    max_age > 0 marks a BACKGROUND request (watchlist tiles, the paired-index
    strip): any snapshot of the same symbol and expiry younger than max_age
    is good enough, including one fetched for a wider band. Each extra PC
    used to add its own tile and strip fetches on its own timer - and since
    those timers are not aligned, the 8-second cache rarely caught them.
    Background requests also never mark a symbol as focused.
    """
    key = _cache_key(symbol, expiry, band)
    now = time.time()
    if max_age and max_age > 0:
        with _chain_meta_lock:
            best = None
            pre = f"{symbol}|{expiry or 'near'}|"
            for k2, e2 in _chain_cache.items():
                if not k2.startswith(pre):
                    continue
                try:
                    b2 = int(k2.rsplit("|", 1)[1])
                except Exception:
                    continue
                if b2 >= band and (now - e2["ts"]) < max_age and (best is None or e2["ts"] > best["ts"]):
                    best = e2
            if best is not None:
                best["hits"] += 1
                _cache_stats["served"] += 1
                _cache_stats["from_cache"] += 1
                _cache_stats["clients"][client] = now
                return best["data"], {"cache": "shared", "age": round(now - best["ts"], 2),
                                      "ttl": max_age, "shared_hits": best["hits"]}
    # A browser asking for the FULL chain (band >= 12 is the main panel; the
    # watchlist tiles use band 4) means this symbol is on someone's screen.
    # The background poller uses this to decide what deserves fast refresh.
    if client != "poller" and band >= 12 and not max_age:
        _focus_seen[symbol.upper()] = now
    with _chain_meta_lock:
        _cache_stats["served"] += 1
        _cache_stats["clients"][client] = now
        ent = _chain_cache.get(key)
        fresh = ent and (now - ent["ts"]) < _CHAIN_TTL
        if fresh:
            ent["hits"] += 1
            _cache_stats["from_cache"] += 1
            return ent["data"], {"cache": "hit", "age": round(now - ent["ts"], 2),
                                 "ttl": _CHAIN_TTL, "shared_hits": ent["hits"]}
        lock = _chain_locks.get(key)
        if lock is None:
            lock = _chain_locks[key] = threading.Lock()
        already_fetching = lock.locked()
    if already_fetching:
        with _chain_meta_lock:
            _cache_stats["coalesced"] += 1
    # Only one thread per key gets through here; the rest queue and then find
    # the freshly-stored snapshot waiting for them.
    with lock:
        now = time.time()
        with _chain_meta_lock:
            ent = _chain_cache.get(key)
        if ent and (now - ent["ts"]) < _CHAIN_TTL:
            with _chain_meta_lock:
                ent["hits"] += 1
                _cache_stats["from_cache"] += 1
            return ent["data"], {"cache": "coalesced", "age": round(now - ent["ts"], 2),
                                 "ttl": _CHAIN_TTL, "shared_hits": ent["hits"]}
        data = _fetch_via_adapter(symbol, expiry, band)
        with _chain_meta_lock:
            _chain_cache[key] = {"data": data, "ts": time.time(), "hits": 0}
            _cache_stats["fetches"] += 1
        # ── replay recording on the broker path ──────────────────────
        # Snapshots were only ever SCHEDULED inside the NSE response builder,
        # so with DATA_SOURCE=fyers the archive silently stopped growing:
        # nothing for move quality, Daily Context, the backtester or any
        # multi-day panel. Scheduled here for adapter sources - full-chain
        # requests on the nearest expiry only, so a watchlist tile or a
        # far-expiry view never becomes the day's record. Still one snapshot
        # a minute per symbol, however many browsers ask.
        try:
            if RUN_DATA_SOURCE in ("fyers", "zerodha", "arrow") and band >= 12 and isinstance(data, dict):
                exps = data.get("all_expiries") or []
                near = exps[0] if exps else None
                asked_near = not expiry or not near or str(expiry) == str(near)
                got_near = not near or not data.get("expiry") or data.get("expiry") == near
                if asked_near and got_near:
                    _record_replay_snapshot(symbol)
        except Exception:
            pass
        try:
            _write_replay_snapshot(symbol, data)
        except Exception:
            pass
        try:
            _flow_detect(symbol, data)      # server-side alert engine
        except Exception:
            pass
        try:
            _m920_detect(symbol, data)      # 09:20 line touches
        except Exception:
            pass
        return data, {"cache": "miss", "age": 0.0, "ttl": _CHAIN_TTL, "shared_hits": 0}

_YAHOO_SYMBOLS = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "NIFTY_MID_SELECT.NS",
    "SENSEX": "^BSESN",
}
_yahoo_cache: dict = {}
_yahoo_state: dict = {"session": None, "last_call": 0.0, "blocked_until": 0.0}


def _yahoo_on() -> bool:
    """Yahoo backfill is for the NSE-scrape source. Under a broker (Zerodha,
    Fyers) the broker's history is the source; before 09:15 it has no bars yet,
    which used to drop the candles route through to Yahoo on every poll."""
    return _envbool_g("NSE_YAHOO_BACKFILL", not _is_broker())


def _yahoo_intraday(symbol: str, interval_min: int = 1) -> list:
    """Fetch today's intraday series from Yahoo Finance as a backfill source.

    Yahoo rate-limits aggressively (HTTP 429) when requests arrive without a
    session cookie or too often from one IP. Three defences:
      * a real session with a cookie obtained from the fc.yahoo.com handshake,
        reused across calls rather than a bare request each time
      * a hard floor between calls, plus honouring Retry-After on a 429
      * a long success cache and a backoff window after a 429, so a failing
        endpoint is not hammered into a longer ban

    Honest limits, surfaced to the UI rather than hidden: it is a derived and
    slightly delayed feed, so prices will not match NSE tick for tick - good
    enough to draw the shape of the morning, not to compute a level from.
    Returns [(epoch_sec, price)] or [] on any failure.
    """
    ysym = _YAHOO_SYMBOLS.get(symbol.upper())
    if not ysym:
        return []
    key = (ysym, interval_min)
    now = time.time()
    hit = _yahoo_cache.get(key)
    # serve a cached series for 5 minutes; intraday backfill does not need
    # to be fresher than that and every extra call risks the 429
    if hit and now - hit[0] < 300:
        return hit[1]
    # after a 429, stay away for a while rather than retrying into a ban
    if now < _yahoo_state.get("blocked_until", 0):
        wait = int(_yahoo_state["blocked_until"] - now)
        print(f"[yahoo] backing off {wait}s after rate limit; using cached/local data")
        return hit[1] if hit else []
    # global floor between any two Yahoo calls
    gap = now - _yahoo_state.get("last_call", 0)
    if gap < 3.0:
        time.sleep(3.0 - gap)
    _yahoo_state["last_call"] = time.time()

    iv = "1m" if interval_min <= 1 else ("5m" if interval_min <= 5 else "15m")
    sess = _yahoo_state.get("session")
    if sess is None:
        try:
            import requests
            sess = requests.Session()
            sess.headers.update({
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                              "AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/121.0 Safari/537.36",
                "Accept": "application/json,text/plain,*/*",
                "Accept-Language": "en-US,en;q=0.9",
                "Referer": "https://finance.yahoo.com/",
                "Connection": "keep-alive",
            })
            # this handshake sets the cookies the chart API expects; without
            # them Yahoo answers 429 almost immediately
            try:
                sess.get("https://fc.yahoo.com", timeout=8)
            except Exception:
                pass
            try:
                sess.get("https://finance.yahoo.com/quote/" + ysym, timeout=8)
            except Exception:
                pass
            _yahoo_state["session"] = sess
        except Exception as e:  # noqa: BLE001
            print(f"[yahoo] could not create session: {e}")
            return hit[1] if hit else []

    hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]
    payload = None
    for host in hosts:
        url = (f"https://{host}/v8/finance/chart/{_urlquote(ysym)}"
               f"?interval={iv}&range=1d&includePrePost=false")
        try:
            r = sess.get(url, timeout=12)
        except Exception as e:  # noqa: BLE001
            print(f"[yahoo] {ysym} via {host}: {type(e).__name__} {str(e)[:60]}")
            continue
        if r.status_code == 429:
            retry = r.headers.get("Retry-After")
            back = int(retry) if (retry or "").isdigit() else 900
            _yahoo_state["blocked_until"] = time.time() + back
            _yahoo_state["session"] = None          # rebuild cookies next time
            print(f"[yahoo] {ysym}: rate limited, backing off {back}s "
                  f"(chart will use NSE/archive data meanwhile)")
            return hit[1] if hit else []
        if r.status_code != 200:
            print(f"[yahoo] {ysym} via {host}: HTTP {r.status_code}")
            continue
        try:
            payload = r.json()
            break
        except Exception as e:  # noqa: BLE001
            print(f"[yahoo] {ysym}: bad json {e}")
    if payload is None:
        return hit[1] if hit else []

    try:
        res = (payload.get("chart", {}).get("result") or [None])[0]
        if not res:
            print(f"[yahoo] {ysym}: no result ({payload.get('chart', {}).get('error')})")
            return hit[1] if hit else []
        stamps = res.get("timestamp") or []
        quote = ((res.get("indicators", {}).get("quote") or [{}])[0]) or {}
        closes = quote.get("close") or []
        out = []
        today_yday = time.gmtime(time.time() + 5 * 3600 + 1800).tm_yday
        for ts, px in zip(stamps, closes):
            if px is None:
                continue
            g = time.gmtime(ts + 5 * 3600 + 1800)
            if g.tm_yday != today_yday:
                continue
            mins = g.tm_hour * 60 + g.tm_min
            if not (_in_session(mins)):
                continue
            out.append((float(ts), float(px)))
        if out:
            _yahoo_cache[key] = (time.time(), out)
            _yahoo_state["blocked_until"] = 0
            f0 = time.gmtime(out[0][0] + 5 * 3600 + 1800)
            l0 = time.gmtime(out[-1][0] + 5 * 3600 + 1800)
            print(f"[yahoo] {ysym}: {len(out)} points "
                  f"{f0.tm_hour:02d}:{f0.tm_min:02d}-{l0.tm_hour:02d}:{l0.tm_min:02d} IST")
        else:
            print(f"[yahoo] {ysym}: 200 but no session points in range")
        return out
    except Exception as e:  # noqa: BLE001
        print(f"[yahoo] parse failed: {e}")
        return hit[1] if hit else []

# ══════════════════════════════════════════════════════════════════════
# CANDLE RECONCILER
# Backfill has been on-demand only: at startup and when the button is pressed.
# Two things then go unnoticed. A brief network drop mid-session leaves a hole
# nobody sees, because the poller keeps running and nothing errors. And a
# minute filled from Yahoo stays Yahoo-filled even after NSE's feed recovers
# and could supply the authoritative price.
#
# This sweeps today's series every few minutes, fills holes, and UPGRADES
# provisional minutes to NSE data where it becomes available. It goes quiet
# once the session is complete from authoritative sources, so a clean day
# costs nothing, and it reuses the shared session rather than handshaking.
# ══════════════════════════════════════════════════════════════════════
_recon_state: dict = {"last": 0.0, "runs": 0, "filled": 0, "upgraded": 0,
                      "report": {}, "provisional": {}}


def _session_minutes(day: str = None) -> tuple:
    """(first, last) IST session minute indices - now 09:15-15:40 under CAS."""
    return (SESSION_OPEN_MIN, SESSION_END_MIN)


def _ist_min_of(ts: float) -> int:
    g = time.gmtime(ts + 5 * 3600 + 1800)
    return g.tm_hour * 60 + g.tm_min


def _load_archive(symbol: str, day: str) -> dict:
    """minute-epoch -> price from the on-disk tick archive."""
    out = {}
    p = _os.path.join(_TICK_DIR, f"{symbol}_{day}.csv")
    if not _os.path.exists(p):
        return out
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 2:
                    try:
                        out[int(float(parts[0]) // 60)] = float(parts[1])
                    except Exception:
                        continue
    except Exception:
        pass
    return out


def _write_archive(symbol: str, day: str, series: dict) -> None:
    p = _os.path.join(_TICK_DIR, f"{symbol}_{day}.csv")
    try:
        _os.makedirs(_TICK_DIR, exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for m in sorted(series):
                f.write(f"{m * 60},{series[m]}\n")
        _os.replace(tmp, p)            # atomic, so a crash cannot truncate it
    except Exception as e:  # noqa: BLE001
        print(f"[reconcile] archive write failed: {e}")


def _nse_full_day(symbol: str) -> dict:
    """NSE's own intraday series as minute -> price, or {} if unavailable."""
    idx_names = {"NIFTY": "NIFTY 50", "BANKNIFTY": "NIFTY BANK",
                 "FINNIFTY": "NIFTY FIN SERVICE", "MIDCPNIFTY": "NIFTY MID SELECT"}
    name = idx_names.get(symbol.upper())
    f = _shared_fetcher
    if not name or f is None:
        return {}
    try:
        from nse_options_strategy import API_HEADERS, NSE_OC_PAGE
        from urllib.parse import quote_plus as _qp
        h = dict(API_HEADERS)
        h["Referer"] = NSE_OC_PAGE
        nospace = name.replace(" ", "")
        for url in (f"https://www.nseindia.com/api/chart-databyindex?index={_qp(name)}&indices=true",
                    f"https://www.nseindia.com/api/chart-databyindex?index={_qp(nospace)}&indices=true"):
            r = f.session.get(url, headers=h, timeout=12)
            if r.status_code != 200:
                continue
            pl = r.json()
            rows = []
            if isinstance(pl, dict):
                for k in ("grapthData", "graphData", "data", "chartData"):
                    v = pl.get(k)
                    if isinstance(v, list) and v:
                        rows = v
                        break
            elif isinstance(pl, list):
                rows = pl
            out = {}
            today_yday = time.gmtime(time.time() + 5 * 3600 + 1800).tm_yday
            for row in rows:
                if not isinstance(row, (list, tuple)) or len(row) < 2:
                    continue
                try:
                    ts = float(row[0]) / 1000.0
                    px = float(row[4]) if len(row) >= 5 else float(row[1])
                except Exception:
                    continue
                g = time.gmtime(ts + 5 * 3600 + 1800)
                if g.tm_yday != today_yday:
                    continue
                mn = g.tm_hour * 60 + g.tm_min
                if not (_in_session(mn)):
                    continue
                out[int(ts // 60)] = px
            if out:
                return out
    except Exception as e:  # noqa: BLE001
        print(f"[reconcile] nse feed: {type(e).__name__} {str(e)[:60]}")
    return {}


def _reconcile_symbol(symbol: str) -> dict:
    """Fill holes and upgrade provisional minutes for one symbol."""
    day = time.strftime("%Y-%m-%d")
    series = _load_archive(symbol, day)
    prov = _recon_state["provisional"].setdefault(symbol, set())
    now_min = _ist_min_of(time.time())
    open_m, close_m = _session_minutes()
    if now_min < open_m:
        return {"status": "pre-open"}
    upto = min(now_min, close_m - 1)

    # which session minutes SHOULD exist by now
    day_mid = None
    for m in series:
        day_mid = m - (_ist_min_of(m * 60) - open_m)
        break
    if day_mid is None:
        # derive today's 09:15 minute index without any existing sample
        base = time.time()
        g = time.gmtime(base + 5 * 3600 + 1800)
        secs_today = g.tm_hour * 3600 + g.tm_min * 60 + g.tm_sec
        day_mid = int((base - secs_today + open_m * 60) // 60)
    expected = {day_mid + i for i in range(0, upto - open_m + 1)}
    missing = expected - set(series)
    upgradable = prov & set(series)

    if not missing and not upgradable:
        return {"status": "complete", "minutes": len(series),
                "expected": len(expected), "provisional": len(prov)}

    filled = upgraded = 0
    # Prefer the ACTIVE data source. Under Fyers the reconciler was still
    # asking NSE's chart feed to repair holes, which needs a warmed NSE
    # session the server no longer maintains - so repairs silently did nothing.
    nse = {}
    if _is_broker():
        try:
            _fy = _broker()
            for cd in _fy.fetch_candles(symbol, 1, 1):
                nse[int(cd["t"] // 60)] = cd["c"]
        except Exception as e:  # noqa: BLE001
            print(f"[reconcile] fyers history unavailable: {e}")
    if not nse:
        nse = _nse_full_day(symbol)
    if nse:
        for m in list(missing):
            if m in nse:
                series[m] = nse[m]
                filled += 1
                prov.discard(m)
        for m in list(upgradable):
            if m in nse and abs(nse[m] - series[m]) > 0.001:
                series[m] = nse[m]           # authoritative price wins
                upgraded += 1
                prov.discard(m)
            elif m in nse:
                prov.discard(m)              # same value, no longer provisional
        missing = expected - set(series)

    # anything NSE could not supply, try Yahoo - and remember it as provisional
    if missing and _yahoo_on():
        ypts = _yahoo_intraday(symbol, 1)
        for ts, px in ypts:
            m = int(ts // 60)
            if m in missing:
                series[m] = px
                prov.add(m)
                filled += 1
        missing = expected - set(series)

    if filled or upgraded:
        _write_archive(symbol, day, series)
    rep = {"status": "repaired" if (filled or upgraded) else "gaps-remain",
           "minutes": len(series), "expected": len(expected),
           "filled": filled, "upgraded": upgraded,
           "still_missing": len(missing), "provisional": len(prov)}
    if filled or upgraded:
        _srcname = BROKER_NAME if _is_broker() else "NSE"
        print(f"[reconcile] {symbol}: +{filled} filled, {upgraded} upgraded to {_srcname}, "
              f"{len(missing)} still missing ({len(series)}/{len(expected)} minutes)")
    return rep


def _reconcile_loop(interval: float, symbols):
    while not _poller_stop.is_set():
        _poller_stop.wait(interval)
        if _poller_stop.is_set():
            break
        mn = _ist_min_of(time.time())
        if not (SESSION_OPEN_MIN + 5 <= mn <= SESSION_END_MIN + 10):
            continue                       # only during and just after the session
        for sym in symbols:
            try:
                _recon_state["report"][sym] = _reconcile_symbol(sym)
                r = _recon_state["report"][sym]
                _recon_state["filled"] += r.get("filled", 0)
                _recon_state["upgraded"] += r.get("upgraded", 0)
            except Exception as e:  # noqa: BLE001
                print(f"[reconcile] {sym}: {e}")
        _recon_state["runs"] += 1
        _recon_state["last"] = time.time()


def _start_reconciler(symbols, interval: float = 300.0):
    syms = [s.strip().upper() for s in symbols if s and s.strip()]
    if not syms:
        return
    threading.Thread(target=_reconcile_loop, args=(interval, syms), daemon=True).start()
    print(f"[i] Candle reconciler: {', '.join(syms)} every {int(interval)}s "
          f"- fills gaps and upgrades Yahoo-filled minutes to NSE data when it recovers")


def _dte_fractional(expiry_str: str) -> float:
    """Days to expiry as a FRACTION, measured to 15:30 IST on expiry day.

    The shared days_to_expiry() truncates to whole days, which has two
    consequences that matter for an intraday options dashboard:
      * on expiry day it returns 0 from 09:15 to 15:30, so T is pinned to a
        floor and every Greek is frozen for the whole session - theta stops
        decaying exactly when it decays fastest
      * on any other day it ignores the time, so the morning and the close
        share a T that differs by a full trading session

    Measuring to the 15:30 close in fractional days fixes both, and returns
    a small positive floor after expiry rather than zero so Black-Scholes
    does not divide by zero.
    """
    from datetime import datetime as _dtc, timedelta as _td
    for fmt in ("%d-%b-%Y", "%d-%b-%y", "%Y-%m-%d"):
        try:
            exp = _dtc.strptime(str(expiry_str), fmt)
        except ValueError:
            continue
        # the expiring contracts trade to the session's close (CAS: SESSION_END_MIN)
        exp = exp.replace(hour=SESSION_END_MIN // 60, minute=SESSION_END_MIN % 60)
        # "now" in IST regardless of where the server runs
        now_ist = _dtc.utcfromtimestamp(time.time() + 5 * 3600 + 1800)
        secs = (exp - now_ist).total_seconds()
        return max(secs / 86400.0, 1.0 / (24 * 60))    # floor: one minute
    return 1.0


def _trading_dte(cal_days: float) -> float:
    """Convert calendar days to trading days for volatility scaling.

    Volatility accrues on trading days, not calendar days: a Friday-to-Tuesday
    weekly spans 4 calendar days but only ~3 sessions, and pricing it on 365
    overstates the expected-move band by roughly 11%. This applies the 252/365
    ratio, which is the standard approximation and close enough for intraday
    use without a full holiday calendar.
    """
    return cal_days * (252.0 / 365.0)


def _ist_hm_g(ts) -> str:
    g = time.gmtime(ts + 5 * 3600 + 1800)
    return f"{g.tm_hour:02d}:{g.tm_min:02d}"


def _attach_oi_rollups(symbol: str, data: dict) -> dict:
    """Add the rolling OI-change fields the NSE path computes.

    ce_oi_15m / pe_oi_15m and ce_d60 / pe_d60 are derived from the server's own
    OI timeline, not from the source. ce_iv_15m / pe_iv_15m (vol points, the
    strike grids' IV change) come from the same samples; left out when either
    end has no solved IV. The adapter path returned before that
    happened, so a Fyers chain carried neither - the CSV export lost two
    columns and the custom OI-change alert had nothing to compare against.
    """
    try:
        # Its OWN store. The first version reused _oi_timeline, which already
        # holds a completely different shape ({times, ce, pe, _prev, _last_ts})
        # for the GEX heatmap and OI Build Map - writing per-strike lists into
        # it destroyed those panels and threw KeyError: '_last_ts' on the next
        # timeline write. A shared name is not a shared schema.
        tl = _oi_rollup_hist.setdefault(symbol, {})
        now = time.time()
        for s in data.get("strikes") or []:
            k = s.get("strike")
            if k is None:
                continue
            hist = tl.setdefault(k, [])
            hist.append((now, s.get("ce_oi") or 0, s.get("pe_oi") or 0, s.get("ce_iv") or 0, s.get("pe_iv") or 0))
            # keep roughly an hour, which covers both windows
            while hist and now - hist[0][0] > 3900:
                hist.pop(0)
            for mins, suffix in ((15, "oi_15m"), (60, "d60")):
                cutoff = now - mins * 60
                # Baseline = the most recent sample AT OR BEFORE the window
                # start. Taking the first sample after the cutoff picked the
                # entry just appended this tick, so the difference came out as
                # zero whenever no older sample sat inside the window.
                older = [h for h in hist if h[0] <= cutoff]
                base = older[-1] if older else (hist[0] if hist else None)
                if base:
                    s[f"ce_{suffix}"] = (s.get("ce_oi") or 0) - base[1]
                    s[f"pe_{suffix}"] = (s.get("pe_oi") or 0) - base[2]
                    if mins == 15 and len(base) > 4:
                        for i, p in ((3, "ce"), (4, "pe")):
                            cur = s.get(f"{p}_iv") or 0
                            if cur > 0 and base[i] > 0:
                                s[f"{p}_iv_15m"] = round(cur - base[i], 2)
    except Exception as e:  # noqa: BLE001
        print(f"[oi-rollup] {e}")
    return data


def _broker_token_date() -> str:
    """IST date the active broker's saved token was generated, or '' if none."""
    import json as _json
    env_key, default_file, _script, _auto = _BROKER_LOGIN.get(RUN_DATA_SOURCE, _BROKER_LOGIN["fyers"])
    path = _os.environ.get(env_key) or _os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)), default_file)
    if not _os.path.exists(path):
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            ts = _json.load(f).get("ts", 0)
        if not ts:
            return ""
        g = time.gmtime(ts + 5 * 3600 + 1800)
        return f"{g.tm_year:04d}-{g.tm_mon:02d}-{g.tm_mday:02d}"
    except Exception:
        return ""


_fyers_token_date = _broker_token_date          # old name, kept for callers


def _ensure_broker_token() -> bool:
    """Refresh the broker token at startup if it was not generated today.

    Fyers and Zerodha tokens both die at about 06:00 IST, so one generated
    yesterday is always dead by the time the market opens. Rather than
    starting, failing on the first chain request and falling back to NSE
    silently, this checks up front and runs the broker's interactive login.

    The interactive part is the constraint: the login needs a browser, so it
    can only run where somebody is watching. If stdin is not a terminal - a
    service, a cron job, a startup item - blocking on input would hang the
    server forever with no visible cause, so in that case it prints what to
    do and carries on with the NSE fallback instead.
    """
    tag = f"[{RUN_DATA_SOURCE}]"
    _env_key, _file, script_name, auto_flag = _BROKER_LOGIN.get(RUN_DATA_SOURCE, _BROKER_LOGIN["fyers"])
    today = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 5 * 3600 + 1800))
    tok_date = _broker_token_date()
    # Generated today is not enough: both brokers expire every token at about
    # 06:00 IST, so one generated just after midnight is dead by the open.
    # Ask the adapter, which knows its broker's expiry rule.
    try:
        _tv = _broker().token_validity()
    except Exception:  # noqa: BLE001
        _tv = {}
    if tok_date == today and _tv.get("valid", True):
        print(f"{tag} token generated today ({tok_date}) and still valid - no login needed")
        return True

    reason = ("no saved token" if not tok_date
              else f"token is from {tok_date}, not today" if tok_date != today
              else f"token from earlier today has expired ({_tv.get('reason', 'expired')})")
    print(f"{tag} {reason}")

    if not _envbool_g(auto_flag, True):
        print(f"{tag} auto-login disabled ({auto_flag}=false). Run: python3 {script_name}")
        return False

    if not sys.stdin.isatty():
        print(f"{tag} cannot run the interactive login: stdin is not a terminal.")
        print(f"{tag} Run this from a terminal first:  python3 {script_name}")
        print(f"{tag} Starting with NSE as the data source for now.")
        return False

    script = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), script_name)
    if not _os.path.exists(script):
        print(f"{tag} {script_name} not found next to the server - cannot auto-login")
        return False

    print("=" * 66)
    print(f"  {BROKER_NAME} login required (tokens expire daily, around 06:00 IST)")
    print("  A browser will open. Log in, then follow the prompt below.")
    print("=" * 66)
    try:
        import subprocess
        # stdin/stdout inherited so the prompt and paste work normally
        rc = subprocess.call([sys.executable, script])
    except KeyboardInterrupt:
        print(f"\n{tag} login cancelled - starting with NSE instead")
        return False
    except Exception as e:  # noqa: BLE001
        print(f"{tag} login failed to run: {e}")
        return False
    if rc != 0:
        print(f"{tag} login exited with code {rc} - starting with NSE instead")
        return False
    if _broker_token_date() == today:
        print(f"{tag} token refreshed - continuing startup")
        return True
    print(f"{tag} login finished but no fresh token was written - starting with NSE instead")
    return False


_ensure_fyers_token = _ensure_broker_token      # old name, kept for callers


# ══════════════════════════════════════════════════════════════════════
# INDEX CONSTITUENT WEIGHTS
# These were hardcoded in the server. NSE rebalances quarterly and changes
# constituents outright, so a hardcoded table silently drifts from reality -
# and every point-contribution figure derived from it drifts with it, without
# anything looking wrong. They now live in index_weights.json, refreshable on
# demand, with the hardcoded table kept only as a last-resort fallback.
# ══════════════════════════════════════════════════════════════════════
_WEIGHTS_FILE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                              "index_weights.json")
_weights_cache: dict = {}


def _load_index_weights() -> dict:
    """Read the weights file, or {} if absent/unreadable."""
    global _weights_cache
    if _weights_cache:
        return _weights_cache
    try:
        if _os.path.exists(_WEIGHTS_FILE):
            with open(_WEIGHTS_FILE, encoding="utf-8") as f:
                data = json.load(f)
            _weights_cache = data
            upd = data.get("_updated", "?")
            n = sum(len(v.get("weights", {})) for k, v in data.items() if not k.startswith("_"))
            print(f"[weights] loaded {n} constituent weights from "
                  f"{_os.path.basename(_WEIGHTS_FILE)} (updated {upd})")
            return data
    except Exception as e:  # noqa: BLE001
        print(f"[weights] could not read {_WEIGHTS_FILE}: {e}")
    return {}


def _save_index_weights(data: dict) -> bool:
    try:
        data["_updated"] = time.strftime("%Y-%m-%d %H:%M")
        tmp = _WEIGHTS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        _os.replace(tmp, _WEIGHTS_FILE)          # atomic
        global _weights_cache
        _weights_cache = data
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[weights] write failed: {e}")
        return False


def _fetch_index_weights(symbol: str, fetcher=None) -> dict:
    """Derive live weights from NSE's index constituent feed.

    NSE does not publish the free-float weight directly on this endpoint, but
    it does publish each constituent's index point contribution and the index
    level - and weight is recoverable from those. Where that is unavailable we
    fall back to relative traded value, which tracks weight loosely enough to
    rank contributors but is NOT a substitute for the real figure, so the file
    records which method produced it.
    """
    idx_name = {"NIFTY": "NIFTY 50", "BANKNIFTY": "NIFTY BANK",
                "FINNIFTY": "NIFTY FIN SERVICE",
                "MIDCPNIFTY": "NIFTY MID SELECT"}.get(symbol.upper())
    if not idx_name:
        return {}
    f = fetcher or _shared_fetcher
    if f is None:
        print(f"[weights] no NSE session - load an option chain first")
        return {}
    try:
        from nse_options_strategy import API_HEADERS
        from urllib.parse import quote_plus as _qp
        h = dict(API_HEADERS)
        h["Referer"] = "https://www.nseindia.com/market-data/live-equity-market"
        r = f.session.get(
            "https://www.nseindia.com/api/equity-stockIndices?index=" + _qp(idx_name),
            headers=h, timeout=15)
        if r.status_code != 200:
            print(f"[weights] {idx_name}: HTTP {r.status_code}")
            return {}
        rows = (r.json() or {}).get("data") or []
    except Exception as e:  # noqa: BLE001
        print(f"[weights] fetch failed: {e}")
        return {}
    if len(rows) < 5:
        print(f"[weights] {idx_name}: only {len(rows)} rows returned")
        return {}

    idx_row = next((x for x in rows if x.get("symbol") in (idx_name, symbol.upper())), None)
    members = [x for x in rows if x is not idx_row and x.get("symbol")]
    weights, method = {}, "traded-value proxy"
    # preferred: recover weight from each name's point contribution
    idx_val = float((idx_row or {}).get("lastPrice") or 0)
    got_pts = 0
    if idx_val:
        for m in members:
            try:
                pchg = float(m.get("pChange") or 0)
                pts = m.get("indexPoints") or m.get("pointchange")
                if pts is None or not pchg:
                    continue
                # pts = pchg/100 * weight/100 * index  ->  weight follows
                w = float(pts) / (pchg / 100.0) / idx_val * 100.0
                if 0 < w < 40:
                    weights[m["symbol"]] = round(w, 3)
                    got_pts += 1
            except Exception:
                continue
    if got_pts >= len(members) * 0.6:
        method = "point-contribution"
    else:
        weights = {}
        total = sum(float(m.get("totalTradedValue") or 0) for m in members) or 1.0
        for m in members:
            tv = float(m.get("totalTradedValue") or 0)
            if tv > 0:
                weights[m["symbol"]] = round(tv / total * 100, 3)
    if not weights:
        return {}
    # normalise to 100
    s = sum(weights.values()) or 1.0
    weights = {k: round(v / s * 100, 3) for k, v in weights.items()}
    print(f"[weights] {symbol}: {len(weights)} constituents via {method}")
    return {"weights": weights, "method": method, "count": len(weights),
            "fetched": time.strftime("%Y-%m-%d %H:%M")}


# Official constituent lists, published by NSE as plain CSV files. These need
# no session cookies, so membership refreshes even when the NSE API (which
# needs a warmed browser-like session) refuses us.
_MEMBER_CSV = {
    "NIFTY": "ind_nifty50list.csv",
    "BANKNIFTY": "ind_niftybanklist.csv",
    "FINNIFTY": "ind_niftyfinancelist.csv",
    "MIDCPNIFTY": "ind_niftymidcapselect_list.csv",
}


def _fetch_index_members(symbol: str) -> list:
    """Current constituents from NSE's published index list, or [] on failure."""
    fn = _MEMBER_CSV.get(symbol.upper())
    if not fn:
        return []
    import csv as _csv, io as _io
    import requests as _rq
    for base in ("https://nsearchives.nseindia.com/content/indices/",
                 "https://archives.nseindia.com/content/indices/"):
        try:
            r = _rq.get(base + fn, timeout=15, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
                "Accept": "text/csv,*/*"})
            if r.status_code != 200 or "Symbol" not in r.text[:300]:
                print(f"[weights] {symbol} list: HTTP {r.status_code} from {base}")
                continue
            rows = list(_csv.DictReader(_io.StringIO(r.text)))
            syms = [str(x.get("Symbol") or "").strip().upper() for x in rows]
            syms = [x for x in syms if x]
            if len(syms) >= 5:
                return syms
        except Exception as e:  # noqa: BLE001
            print(f"[weights] {symbol} list fetch failed from {base}: {e}")
    return []


def _warm_nse_fetcher():
    """A warmed NSE session for the weights API. The old code reused the
    shared fetcher, which never exists when the chain comes from Fyers - so
    the refresh printed 'no NSE session' and quietly changed nothing."""
    global _shared_fetcher, _shared_fetcher_ts
    f = _shared_fetcher
    if f is not None and getattr(f, "_warmed", False):
        return f
    try:
        from nse_options_strategy import NSESession
        f = NSESession()
        f._warm_up()
        _shared_fetcher, _shared_fetcher_ts = f, time.time()
        return f
    except Exception as e:  # noqa: BLE001
        print(f"[weights] could not open an NSE session: {e}")
        return None


def _write_member_txt(symbol: str, members: list) -> str:
    """Rewrite ../nifty50.txt (the list other tools in the project read) in
    the SAME format it already has: one per line or comma-separated, with or
    without a suffix such as .NS. The previous file is kept as .bak."""
    if symbol.upper() != "NIFTY" or not members:
        return ""
    path = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                                          _os.pardir, "nifty50.txt"))
    sep, suffix, header = "\n", "", ""
    try:
        if _os.path.exists(path):
            old = open(path, encoding="utf-8", errors="ignore").read()
            lines = [x for x in old.splitlines() if x.strip()]
            if len(lines) <= 2 and old.count(",") >= 10:
                sep = ","
            toks = [t.strip() for t in (old.split(",") if sep == "," else lines)]
            if toks and not any(ch.isdigit() for ch in toks[0]) and toks[0].lower() in ("symbol", "symbols", "ticker"):
                header = toks[0]
                toks = toks[1:]
            dotted = [t for t in toks if "." in t]
            if toks and len(dotted) >= len(toks) * 0.8:
                suffix = "." + dotted[0].rsplit(".", 1)[1]
            import shutil as _sh
            _sh.copyfile(path, path + ".bak")
        body = sep.join(([header] if header else []) + [m + suffix for m in members])
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(body + ("\n" if sep == "\n" else ""))
        _os.replace(tmp, path)
        print(f"[weights] wrote {len(members)} names to {path}")
        return path
    except Exception as e:  # noqa: BLE001
        print(f"[weights] could not write {path}: {e}")
        return ""


def _refresh_all_weights(symbols=("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"),
                         report: dict = None) -> dict:
    """Refresh constituents and weights for each index.

    Membership comes from NSE's published list (reliable, no session).
    Weights come from the NSE index API when it answers; when it does not,
    weights of continuing members are carried over and a new member gets the
    median weight until a real figure is available - labelled as such, never
    passed off as measured.
    """
    data = dict(_load_index_weights())
    report = report if report is not None else {}
    fetcher = None
    changed = 0
    for sym in symbols:
        rep_ = report.setdefault(sym, {})
        members = _fetch_index_members(sym)
        rep_["members"] = len(members)
        if fetcher is None:
            fetcher = _warm_nse_fetcher() or False
        got = _fetch_index_weights(sym, fetcher or None) if fetcher else {}
        prev = dict((data.get(sym) or {}).get("weights") or {})
        if got.get("weights"):
            w = dict(got["weights"])
            method = got.get("method", "nse")
        else:
            w, method = {}, ""
        if members:
            mset = set(members)
            # the published list decides membership; the API decides weights
            w = {k: v for k, v in w.items() if k in mset}
            missing = [m for m in members if m not in w]
            if missing:
                carried = {m: prev[m] for m in missing if m in prev}
                w.update(carried)
                still = [m for m in missing if m not in w]
                if still:
                    pool = sorted(w.values()) or sorted(prev.values()) or [100.0 / len(members)]
                    med = pool[len(pool) // 2]
                    for m in still:
                        w[m] = med
                method = (method + " + " if method else "") + (
                    "carried-over weights" if not still else f"carried-over weights, {len(still)} new name(s) at median weight")
        if not w:
            rep_["error"] = "neither the constituent list nor the weights API answered"
            continue
        tot = sum(w.values()) or 1.0
        w = {k: round(v / tot * 100, 3) for k, v in sorted(w.items(), key=lambda kv: -kv[1])}
        old, new = set(prev), set(w)
        rep_.update({"added": sorted(new - old) if old else [], "removed": sorted(old - new) if old else [],
                     "method": method or "nse", "count": len(w)})
        if old and old != new:
            print(f"[weights] {sym} membership changed: +{sorted(new - old)} -{sorted(old - new)}")
        data[sym] = {"weights": w, "method": method or "nse", "count": len(w),
                     "fetched": time.strftime("%Y-%m-%d %H:%M")}
        changed += 1
        if sym == "NIFTY" and members:
            rep_["txt"] = _write_member_txt(sym, members)
    if changed:
        _save_index_weights(data)
        try:
            _nifty_cache.clear()          # the constituents widget re-reads at once
        except Exception:
            pass
    return data


# ══════════════════════════════════════════════════════════════════════
# DISK RETENTION
# Nothing deleted files before this: the janitor pruned memory only, so the
# archives grew without limit. replay/ is ~32 MB a day for two symbols, which
# is 7.8 GB a year - the only folder where that matters.
#
# The retention differs per folder because the DATA differs:
#   replay/   the only record of what the chain looked like minute by minute,
#             and unreconstructable once gone. Claims on Trial reads across
#             dates, and auto_eval.py / bias_eval.py backtest on it, so a year is
#             kept. Readers take only the last 30 files, so more costs disk, not time.
#             NSE will not sell it back to you.
#   ticks/    20 KB a day. Deleting it saves nothing and costs restart
#             recovery, so it is kept far longer than it needs to be.
#   bhavcopy/ only yesterday's file is ever read, and every file is
#             re-downloadable from NSE. The cheapest thing here to lose.
#
#   book_ticks/     NIFTY order-book ticks near the money (nse_tick_recorder), ~5-20 MB a day; the
#                   raw material for testing short-horizon order flow. Kite sells no historical depth,
#                   so it is unreconstructable: two years covers several vol regimes and expiry rules.
#   participant_oi/ NSE's daily participant-wise OI; the dashboard reads up to 30 sessions.
#   turn_log/       rows of the turn light, removed 14 Dec 2026; old files age out.
#   history/        *.jsonl chain history (read 30 files back); *_<n>_<day>.json are one
#                   day's broker-history caches, keyed by today's date, so only today's is used.
#   warm_cache/     tomorrow's chart warm-up from today's bars (saves a broker call per symbol).
#   zerodha_cache/  oi_close_<day>.json: yesterday's closing OI is today's OI-change baseline.
#                   (instruments_* prunes itself when the day's list is downloaded.)
#   trade_log/      the trade journal. NEVER deleted.
#   replay/_mq/     a cache of move-quality results keyed to a replay file and its size;
#                   entries whose replay file is gone or has changed are dead weight.
#
# Runs ONCE A DAY after the session (from 15:45 IST, once the closing snapshot, the closing OI
# and the warm-up bars are written), and on start-up if that day's pass was missed. Only files
# older than their window go; nothing today's or tomorrow's session needs is touched.
# ══════════════════════════════════════════════════════════════════════
RUN_CLEANUP = True                 # enable the daily post-close disk pass
RUN_CLEANUP_AT_MIN = 15 * 60 + 45  # IST minute of the day from which it may run
RUN_CLEANUP_REPLAY_DAYS = 365      # option-chain snapshots: auto_eval.py / bias_eval.py backtest on them (~8 GB a year)
RUN_CLEANUP_TICKS_DAYS = 365       # spot samples - tiny, kept generously
RUN_CLEANUP_BHAV_DAYS = 30         # end-of-day files, re-downloadable
RUN_CLEANUP_BOOK_DAYS = 730        # book_ticks/ order-book recordings (~1.5-5 GB a year)
RUN_CLEANUP_POI_DAYS = 60          # participant_oi/ (30 sessions read)
RUN_CLEANUP_TURN_DAYS = 365        # turn_log/ training rows
RUN_CLEANUP_HISTORY_DAYS = 45      # history/*.jsonl (30 files read)
RUN_CLEANUP_WARM_DAYS = 15         # warm_cache/ (it also prunes itself at 15 days)
RUN_CLEANUP_OI_CLOSE_DAYS = 10     # zerodha_cache/oi_close_* (only the latest is read)
RUN_CLEANUP_DRY_RUN = False        # log what WOULD go, delete nothing
_DATA_ROOT = _os.path.dirname(_os.path.abspath(__file__))   # the folders above live here (tests point it elsewhere)


def _file_day(name: str):
    """Extract a YYYY-MM-DD date from an archive filename, or None.

    Imports locally because this file has NO module-level datetime or re
    import - every one of the eight datetime imports here sits inside a
    function. Reaching for a name another function imported works until that
    function is not the one running, which is exactly how this failed the
    first time it was called from the endpoint rather than from the loop.
    """
    import re as _re
    from datetime import datetime as _dtc
    m = _re.search(r"(\d{4})-(\d{2})-(\d{2})", name)
    if not m:
        return None
    try:
        return _dtc(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except Exception:
        return None


def _cleanup_dir(path: str, keep_days: int, pattern: str, dry: bool) -> dict:
    """Delete files in one directory older than keep_days.

    Dates come from the FILENAME, not the modification time: a file touched by
    a backup or a copy would otherwise look new and survive forever, and one
    restored from an archive would look old and be deleted immediately.
    """
    import glob as _glob
    from datetime import datetime as _dtc, timedelta as _td
    out = {"dir": _os.path.basename(path), "kept": 0, "removed": 0, "bytes": 0, "errors": 0}
    if not _os.path.isdir(path):
        return out
    cutoff = _dtc.today() - _td(days=keep_days)
    for f in _glob.glob(_os.path.join(path, pattern)):
        day = _file_day(_os.path.basename(f))
        if day is None or day.date() >= cutoff.date():
            out["kept"] += 1
            continue
        try:
            sz = _os.path.getsize(f)
            if not dry:
                _os.remove(f)
            out["removed"] += 1
            out["bytes"] += sz
        except Exception as e:  # noqa: BLE001
            out["errors"] += 1
            print(f"[cleanup] could not remove {f}: {e}")
    return out


def _run_cleanup(dry: bool = None) -> dict:
    dry = RUN_CLEANUP_DRY_RUN if dry is None else dry
    here = _DATA_ROOT
    arch = None
    if not dry:                         # copy what the research needs into archive/ before anything is pruned
        try:
            import nse_archive
            arch = {"minutes": nse_archive.archive_minutes(here), "bhav_rows": nse_archive.archive_bhav_dir(here)}
        except Exception as e:  # noqa: BLE001
            arch = {"error": f"{type(e).__name__}: {e}"}
            print(f"[cleanup] archive step failed: {arch['error']}")
    keep = lambda env, dflt: int(_os.environ.get(env, dflt))
    jobs = [
        (_REPLAY_DIR, keep("NSE_KEEP_REPLAY_DAYS", RUN_CLEANUP_REPLAY_DAYS), "*.jsonl"),
        (_TICK_DIR, keep("NSE_KEEP_TICKS_DAYS", RUN_CLEANUP_TICKS_DAYS), "*.csv"),
        (str(_BHAVCOPY_DIR), keep("NSE_KEEP_BHAV_DAYS", RUN_CLEANUP_BHAV_DAYS), "*"),
        (_os.path.join(here, "book_ticks"), keep("NSE_KEEP_BOOK_DAYS", RUN_CLEANUP_BOOK_DAYS), "*.csv.gz"),
        (_POI_DIR, RUN_CLEANUP_POI_DAYS, "*.json"),
        (_os.path.join(here, "turn_log"), RUN_CLEANUP_TURN_DAYS, "*.jsonl"),
        (_os.path.join(here, "history"), RUN_CLEANUP_HISTORY_DAYS, "*.jsonl"),
        (_os.path.join(here, "history"), 0, "*_*_*.json"),            # broker-history caches: only today's is read
        (_WARM_DIR, RUN_CLEANUP_WARM_DAYS, "*.json"),
        (_os.path.join(here, "zerodha_cache"), RUN_CLEANUP_OI_CLOSE_DAYS, "oi_close_*.json"),
    ]
    res, freed, removed = [], 0, 0
    for path, days, pat in jobs:
        r = _cleanup_dir(path, days, pat, dry)
        r["keep_days"] = days
        r["dir"] = _os.path.relpath(path, here) if _os.path.isabs(str(path)) else str(path)
        res.append(r)
        freed += r["bytes"]
        removed += r["removed"]
    r = _cleanup_mq(dry)
    res.append(r)
    freed += r["bytes"]
    removed += r["removed"]
    if removed:
        print(f"[cleanup]{' DRY RUN -' if dry else ''} removed {removed} file(s), "
              f"freed {freed / 1048576:.1f} MB")
        for r in res:
            if r["removed"]:
                print(f"[cleanup]   {r['dir']}: {r['removed']} older than "
                      f"{r['keep_days']}d ({r['bytes'] / 1048576:.1f} MB)")
    else:
        print(f"[cleanup] nothing older than the retention window")
    return {"dry_run": dry, "removed": removed, "freed_mb": round(freed / 1048576, 1),
            "detail": res, "archive": arch, "ran": time.strftime("%Y-%m-%d %H:%M")}


def _post_close_research(here: str = None, run=None, fetch=None, poi=None) -> dict:
    """After the daily cleanup: catch up missing daily index closes from NSE's public archive (at most 15 files,
    no broker call) and participant OI (NSE again; today's is out only after ~17:30, so it arrives with the next
    session's run), check the order-book recorder wrote today, and refresh the Pro guide calibration
    (pro_calibrate.py, in a child process so it never holds the server's GIL). NSE_PRO_CALIBRATE=0 skips the last."""
    import subprocess as _sp
    here = here or _DATA_ROOT
    out = {}
    try:
        import nse_archive
        from datetime import date as _dd, timedelta as _tdd
        out["backfill"] = nse_archive.backfill_daily(here, start=_dd.today() - _tdd(days=45), max_requests=15,
                                                     **({"fetch": fetch} if fetch else {}))
    except Exception as e:  # noqa: BLE001
        out["backfill"] = {"error": f"{type(e).__name__}: {e}"}
    try:                                # the Pro guide reads participant_oi/; before this, files came only from Desk > Fetch
        pr = (poi or _poi_series)(30)
        out["participant_oi"] = {"last": pr["series"][-1]["date"] if pr.get("series") else None, "downloaded": pr.get("downloaded")}
    except Exception as e:  # noqa: BLE001
        out["participant_oi"] = {"error": f"{type(e).__name__}: {e}"}
    lt = time.gmtime(time.time() + 19800)
    if lt.tm_wday < 5 and RUN_DATA_SOURCE == "zerodha":
        bt = _os.path.join(here, "book_ticks", f"NIFTY_{time.strftime('%Y-%m-%d', lt)}.csv.gz")
        out["book_ticks"] = _os.path.getsize(bt) if _os.path.exists(bt) else 0
        if not out["book_ticks"]:
            print(f"[research] WARNING: no order-book ticks recorded today ({_os.path.relpath(bt, here)} missing or empty)")
        else:
            # size alone hides damage: a second process writing the same file leaves it large but unreadable
            try:
                import nse_tick_recorder as _ntr
                _rows = _ntr.read_day(bt)
                _last = max((int(r["t_ms"]) for r in _rows), default=0) / 1000
                out["book_ticks_rows"], out["book_ticks_last"] = len(_rows), (time.strftime("%H:%M", time.gmtime(_last + 19800)) if _last else "")
                if not _last or time.gmtime(_last + 19800).tm_hour * 60 + time.gmtime(_last + 19800).tm_min < 15 * 60 + 20:
                    print(f"[research] WARNING: today's order-book ticks read only to {out['book_ticks_last'] or 'nothing'} "
                          f"({len(_rows)} rows): the file is damaged or recording stopped early. A second server or adapter "
                          f"process writing it is the usual cause; nse_tick_recorder now locks the file per process.")
            except Exception as _be:  # noqa: BLE001
                out["book_ticks_rows"] = f"unreadable: {type(_be).__name__}: {_be}"
    if _envbool_g("NSE_PRO_CALIBRATE", True):
        script = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "pro_calibrate.py")
        try:
            r = (run or _sp.run)([sys.executable, script, "--root", here], cwd=here, capture_output=True, text=True, timeout=1800)
            out["calibrate"] = {"rc": r.returncode, "tail": ((r.stdout or "") + (r.stderr or ""))[-300:]}
            try:
                import nse_pro_live
                nse_pro_live.reload()
            except Exception:  # noqa: BLE001
                pass
        except Exception as e:  # noqa: BLE001
            out["calibrate"] = {"error": f"{type(e).__name__}: {e}"}
    print(f"[research] {json.dumps(out, default=str)[:400]}")
    return out


def _cleanup_mq(dry: bool) -> dict:
    """replay/_mq/<replay file>.<size>.v2.json caches whose replay file is gone or has since grown."""
    import glob as _glob
    out = {"dir": "replay/_mq", "kept": 0, "removed": 0, "bytes": 0, "errors": 0, "keep_days": None}
    for f in _glob.glob(_os.path.join(_REPLAY_DIR, "_mq", "*.json")):
        name = _os.path.basename(f)
        m = __import__("re").match(r"(.+\.jsonl)\.(\d+)\.v\d+\.json$", name)
        src = _os.path.join(_REPLAY_DIR, m.group(1)) if m else None
        try:
            live = bool(m) and _os.path.exists(src) and _os.path.getsize(src) == int(m.group(2))
        except Exception:
            live = False
        if live or not m:
            out["kept"] += 1
            continue
        try:
            sz = _os.path.getsize(f)
            if not dry:
                _os.remove(f)
            out["removed"] += 1
            out["bytes"] += sz
        except Exception as e:  # noqa: BLE001
            out["errors"] += 1
            print(f"[cleanup] could not remove {f}: {e}")
    return out


_cleanup_state = {"last": 0.0, "result": None, "day": None}


def _cleanup_due(stamp_day, now=None) -> bool:
    """Once per IST day, from RUN_CLEANUP_AT_MIN on (after the session's last writes)."""
    mins, today = _ist_minutes(now)
    return mins >= RUN_CLEANUP_AT_MIN and stamp_day != today


def _cleanup_loop():
    """Daily after the close. The stamp file holds the IST day of the last pass, so a restart
    neither repeats it nor misses it (a server started after 15:45 runs it straight away)."""
    stamp = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".last_cleanup")
    try:
        if _os.path.exists(stamp):
            _cleanup_state["day"] = open(stamp, encoding="utf-8").read().strip()[:10]
            _cleanup_state["last"] = _os.path.getmtime(stamp)
    except Exception:
        pass
    while not _poller_stop.is_set():
        if _cleanup_due(_cleanup_state["day"]):
            today = _ist_minutes()[1]
            try:
                _cleanup_state["result"] = _run_cleanup()
                _cleanup_state["last"] = time.time()
            except Exception as e:  # noqa: BLE001
                print(f"[cleanup] failed: {e}")
            try:
                _cleanup_state["research"] = _post_close_research()
            except Exception as e:  # noqa: BLE001
                print(f"[research] failed: {e}")
            _cleanup_state["day"] = today            # one attempt a day, even a failed one: no retry storm
            try:
                with open(stamp, "w", encoding="utf-8") as f:
                    f.write(today + time.strftime(" %H:%M"))
            except Exception:
                pass
        _poller_stop.wait(600)           # check every 10 minutes, act once a day


def _start_cleanup():
    if not _envbool_g("NSE_CLEANUP", RUN_CLEANUP):
        print("[i] Daily disk cleanup DISABLED (NSE_CLEANUP=false)")
        return
    threading.Thread(target=_cleanup_loop, daemon=True).start()
    print(f"[i] Daily disk cleanup after {RUN_CLEANUP_AT_MIN // 60}:{RUN_CLEANUP_AT_MIN % 60:02d} IST: replay {RUN_CLEANUP_REPLAY_DAYS}d, "
          f"book_ticks {RUN_CLEANUP_BOOK_DAYS}d, participant_oi {RUN_CLEANUP_POI_DAYS}d, history {RUN_CLEANUP_HISTORY_DAYS}d, "
          f"warm {RUN_CLEANUP_WARM_DAYS}d, oi_close {RUN_CLEANUP_OI_CLOSE_DAYS}d, bhavcopy {RUN_CLEANUP_BHAV_DAYS}d, "
          f"turn_log {RUN_CLEANUP_TURN_DAYS}d, ticks {RUN_CLEANUP_TICKS_DAYS}d; trade_log is kept")


def _prune_state() -> None:
    # the rollup history is per-strike and per-symbol; prune it with the rest
    try:
        cutoff = time.time() - 4200
        for sym in list(_oi_rollup_hist):
            for k in list(_oi_rollup_hist[sym]):
                h = [x for x in _oi_rollup_hist[sym][k] if x[0] > cutoff]
                if h:
                    _oi_rollup_hist[sym][k] = h
                else:
                    del _oi_rollup_hist[sym][k]
            if not _oi_rollup_hist[sym]:
                del _oi_rollup_hist[sym]
    except Exception:
        pass

    """Bound the in-memory maps so a long-running server does not creep.

    None of these need history beyond the current session: caches are
    re-fetched, fired-maps only prevent immediate repeats, and per-day
    structures are meaningless once the date rolls. Without this a server left
    up for a week accumulates every strike it has ever seen.
    """
    now = time.time()
    try:
        with _chain_meta_lock:
            for k, v in list(_chain_cache.items()):
                if now - v.get("ts", 0) > 900:            # 15 min of staleness
                    _chain_cache.pop(k, None)
                    _chain_locks.pop(k, None)
        for d, ttl in ((_flow_fired, 3600), (_m920_fired, 86400)):
            for k, t in list(d.items()):
                if now - t > ttl:
                    d.pop(k, None)
        today = time.strftime("%Y-%m-%d")
        for k, v in list(_m920.items()):
            if v.get("day") and v["day"] != time.strftime("%a %b %d %Y") and v.get("day") != today:
                # keep only the current session's frozen levels
                if now - v.get("_ts", now) > 86400:
                    _m920.pop(k, None)
        for k, v in list(_flow_prev.items()):
            if now - v.get("ts", 0) > 1800:
                _flow_prev.pop(k, None)
        for name in ("_ltp_history", "_oi_timeline"):
            d = globals().get(name)
            if isinstance(d, dict):
                for k, v in list(d.items()):
                    if isinstance(v, list) and len(v) > 3000:
                        d[k] = v[-1500:]
                if len(d) > 400:
                    for k in list(d)[:len(d) - 400]:
                        d.pop(k, None)
        fut = globals().get("_futures_cache")
        if isinstance(fut, dict) and len(fut) > 50:
            for k in list(fut)[:len(fut) - 50]:
                fut.pop(k, None)
    except Exception as e:  # noqa: BLE001
        print(f"[janitor] {e}")


def _start_janitor() -> None:
    def loop():
        while True:
            time.sleep(300)
            _prune_state()
    threading.Thread(target=loop, daemon=True).start()
    print("[i] State janitor running (prunes stale caches every 5 min)")


# ── broker-path analytics parity ─────────────────────────────────────────
# The NSE path runs the full analysis pipeline - strategy library, idea
# cards, the gain/pain payout curve, the IV skew note, IV rank, the straddle
# premium. The broker adapters returned those keys EMPTY, so on Fyers the
# Strategy tab read "0 of 0 strategies", Market View's gain/pain chart was
# blank and IV rank never appeared. Same functions, run on the broker's chain:
# CPU only, no request. The strategy library is the heavy part, so it is
# rebuilt at most every 15 s per symbol and expiry and only for a full chain.
_adapter_strat_cache: dict = {}
_enrich_err_logged: set = set()


_ivr_day_cache: dict = {}        # replay file -> (size, atm_iv, vix) of its last session snapshot


def _last_session_snapshot(path: str):
    """The last snapshot in a replay file, read from the end of the file."""
    try:
        size = _os.path.getsize(path)
        hit = _ivr_day_cache.get(path)
        if hit and hit[0] == size:
            return hit[1], hit[2]
        with open(path, "rb") as fh:
            back = min(size, 400000)
            fh.seek(size - back)
            tail = fh.read().decode("utf-8", "ignore").strip().split("\n")
        for line in reversed(tail):
            try:
                snap = json.loads(line)
            except Exception:
                continue
            iv = float(snap.get("atm_iv") or 0)
            vx = float(snap.get("india_vix") or 0)
            _ivr_day_cache[path] = (size, iv, vx)
            return iv, vx
    except Exception:
        pass
    return 0.0, 0.0


def _iv_rank_from_replay(symbol: str, current_iv: float, current_vix: float = 0.0):
    """IV rank over the last 30 recorded sessions, from each day's closing
    snapshot. ATM IV when at least 5 days carry it; otherwise India VIX's own
    rank (the index's 30-day implied vol), labelled as such."""
    import glob as _glob
    today = time.strftime("%Y-%m-%d")
    files = sorted(f for f in _glob.glob(_os.path.join(_REPLAY_DIR, f"{symbol.upper()}_????-??-??.jsonl"))
                   if not f.endswith(f"_{today}.jsonl"))[-30:]
    ivs, vixs = [], []
    for f in files:
        iv, vx = _last_session_snapshot(f)
        if iv > 0:
            ivs.append(iv)
        if vx > 0:
            vixs.append(vx)
    basis, series, cur = None, None, None
    if len(ivs) >= 5 and current_iv:
        basis, series, cur = "atm_iv", ivs, current_iv
    elif len(vixs) >= 5:
        cv = current_vix or float(_last_chain_vix.get(symbol.upper()) or 0) or vixs[-1]
        basis, series, cur = "india_vix", vixs, cv
    if not basis:
        return None
    lo, hi = min(series + [cur]), max(series + [cur])
    rank = round((cur - lo) / (hi - lo) * 100, 1) if hi > lo else 50.0
    pct = round(sum(1 for v in series if v < cur) / len(series) * 100, 1)
    return {"rank_pct": rank, "percentile": pct, "period_days": len(series), "low": round(lo, 2),
            "high": round(hi, 2), "current": round(cur, 2), "basis": basis}


_last_chain_vix: dict = {}


def _enrich_adapter_payload(symbol: str, data: dict, band: int) -> dict:
    if not isinstance(data, dict) or not data.get("strikes"):
        return data
    try:
        import dataclasses as _dc
        from nse_options_strategy import StrikeData as _SD, ChainSnapshot as _CS
        names = {f.name for f in _dc.fields(_SD)}

        def _num(v):
            try:
                return float(v) if v is not None else 0.0
            except Exception:
                return 0.0
        sds = [_SD(**{k: _num(r.get(k)) for k in names if k in r}) for r in data["strikes"]
               if r.get("strike") is not None]
        spot = float(data.get("underlying_value") or 0)
        if not sds or not spot:
            return data
        snap = _CS(symbol=symbol, expiry=str(data.get("expiry") or ""), underlying_value=spot,
                   timestamp="", strikes=sds, all_expiries=list(data.get("all_expiries") or []))
        atm = float(data.get("atm") or min(sds, key=lambda x: abs(x.strike - spot)).strike)
        gap = float(data.get("strike_gap") or 50)
        nearby = [x for x in sds if abs(x.strike - atm) <= max(4, band) * gap] or sds
        # the day's open / high / low / close of the index, which the NSE path
        # accumulates on every fetch and the session pivots read; the broker
        # path never fed it, so those levels had nothing to build from
        if not data.get("session_ohlc"):          # the adapter sends the exchange's own when it has it
            try:
                _update_session_ohlc(symbol, spot)
                data["session_ohlc"] = _session_ohlc.get(symbol.upper(), {})
            except Exception:
                pass
        try:
            so = data.get("session_ohlc")
            if isinstance(so, dict) and so and not so.get("prev_close") and data.get("spot_prev_close"):
                so["prev_close"] = data["spot_prev_close"]
        except Exception:
            pass
        if not data.get("payout_distribution"):
            data["payout_distribution"] = compute_payout_distribution(snap)
        if not data.get("skew_note"):
            data["skew_note"] = iv_skew_read(nearby, atm)
        if data.get("straddle_premium") is None:
            row = next((x for x in sds if abs(x.strike - atm) < 1e-6), None)
            if row and row.ce_ltp and row.pe_ltp:
                data["straddle_premium"] = round(row.ce_ltp + row.pe_ltp, 1)
        atm_iv = float(data.get("atm_iv") or 0)
        try:
            if data.get("india_vix"):
                _last_chain_vix[symbol.upper()] = float(data["india_vix"])
        except Exception:
            pass
        if data.get("iv_rank") is None and atm_iv > 0:
            try:
                ivr = _compute_iv_rank(symbol, round(atm_iv, 2))
                data["atm_iv_rank"] = ivr
                data["iv_rank"] = ivr["rank_pct"] if ivr else None
            except Exception:
                pass
        key = (symbol.upper(), data.get("expiry"))
        hit = _adapter_strat_cache.get(key)
        now = time.time()
        if hit and now - hit[0] < 15:
            data["ideas"], data["strategies"] = hit[1], hit[2]
        elif band >= 8:
            support = max(nearby, key=lambda x: x.pe_oi)
            resistance = max(nearby, key=lambda x: x.ce_oi)
            pcr = float(data.get("pcr") or 1.0)
            max_pain = float(data.get("max_pain") or atm)
            flags = classify_buildups(nearby, atm)
            dte_int = int(data.get("dte_days") or 0)
            _sent, ideas = generate_strategies(snap, atm, support, resistance, pcr, max_pain,
                                               flags, data.get("skew_note") or "", dte_int)
            lot = int(data.get("lot_size") or LOT_SIZES.get(symbol.upper(), 50) or 50)
            LOT_SIZES[symbol.upper()] = lot
            strategies = build_strategy_list(
                symbol=symbol.upper(), near_strikes=sds, atm=atm, strike_gap=gap, spot=spot,
                dte_near=dte_int, atm_iv=atm_iv or 13.0, far_strikes=None, dte_far=None)
            ideas_j = [asdict(i) for i in ideas]
            strat_j = [asdict(x) for x in strategies]
            data["ideas"], data["strategies"] = ideas_j, strat_j
            _adapter_strat_cache[key] = (now, ideas_j, strat_j)
            if len(_adapter_strat_cache) > 40:
                _adapter_strat_cache.pop(next(iter(_adapter_strat_cache)), None)
    except Exception as e:  # noqa: BLE001
        tag = f"{type(e).__name__}:{e}"[:120]
        if tag not in _enrich_err_logged:
            _enrich_err_logged.add(tag)
            print(f"[adapter] analytics parity skipped: {tag}")
    return data


def _data_audit(symbol: str) -> dict:
    d, _m = _cached_chain(symbol, None, 12, client="audit", max_age=120)
    checks = []
    sock_state = None
    # Outside the session on a weekday nothing ticks, and a check that needs
    # live data says so instead of failing.
    _lt = time.gmtime(time.time() + 19800)          # IST wall clock
    _m = _lt.tm_hour * 60 + _lt.tm_min
    market_open = _lt.tm_wday < 5 and SESSION_OPEN_MIN <= _m <= SESSION_END_MIN

    def add(name, ok, detail, warn=False, live=False):
        if live and not market_open and not ok:
            checks.append({"check": name, "status": "ok", "detail": f"market closed - {detail}"})
            return
        checks.append({"check": name, "status": "ok" if ok else ("warn" if warn else "FAIL"), "detail": detail})

    st = d.get("strikes") or []
    src = d.get("_source") or "nse"
    add("data source", True, f"{src} · session {d.get('session_state') or '—'}")
    add("strikes in chain", len(st) >= 20, f"{len(st)}")
    n = max(1, len(st))
    frac = lambda f: sum(1 for r in st if f(r)) / n
    ivf = frac(lambda r: (r.get("ce_iv") or 0) > 0 or (r.get("pe_iv") or 0) > 0)
    add("implied vol present", ivf >= 0.5, f"{ivf:.0%} of strikes · source {d.get('iv_source') or 'nse'} · ATM IV {d.get('atm_iv')}")
    bidf = frac(lambda r: (r.get("ce_bid") or 0) > 0 and (r.get("ce_ask") or 0) > 0)
    add("bid / ask prices in chain", bidf >= 0.5, f"{bidf:.0%} of strikes with a two-sided call quote", warn=True)
    pcf = frac(lambda r: (r.get("ce_prev_close") or 0) > 0)
    add("previous close per option", pcf >= 0.5, f"{pcf:.0%} - needed for OI build (premium change with OI change)", warn=True)
    oicf = frac(lambda r: (r.get("ce_oi_chg") or 0) != 0 or (r.get("pe_oi_chg") or 0) != 0)
    add("OI change per strike", oicf >= 0.3, f"{oicf:.0%} non-zero", warn=True)
    if src in ("fyers", "zerodha", "arrow"):
        add("quantities in contracts", d.get("oi_unit") == "contracts",
            f"oi_unit={d.get('oi_unit')} · {d.get('qty_per_contract')} shares per contract")
    lot = d.get("lot_size")
    add("lot size", bool(lot) and lot >= 5, f"{lot} - a lot of 1 turns every per-lot figure into a per-share one")
    dte = d.get("dte")
    add("expiry not yet settled", dte is not None and dte > 0.002,
        f"{d.get('expiry')} · dte {dte} days · futures dte {d.get('futures_dte')}")
    fp, sp = d.get("futures_price"), d.get("underlying_value")
    add("futures price", bool(fp), f"{fp} (basis {round(fp - sp, 1) if fp and sp else '—'})")
    add("next-month futures", bool(d.get("futures_far_price")), f"{d.get('futures_far_price')}", warn=True)
    add("futures OI", bool(d.get("futures_oi")),
        f"{d.get('futures_oi')}" + (" - Fyers' quote carries no open interest, so rollover % and the futures OI build stay blank on this feed"
                                    if src == "fyers" else ""),
        warn=True)
    add("futures best bid / offer", bool(d.get("futures_bid")) or src == "nse", f"{d.get('futures_bid')} / {d.get('futures_ask')}", warn=True)
    add("India VIX", bool(d.get("india_vix")), f"{d.get('india_vix')}")
    ne = len(d.get("expiries_data") or {})
    add("other expiries loaded", ne > 0 or src == "nse",
        f"{ne} - calendars, the Builder's other weeks and the term structure need them; on a broker feed each expiry is "
        f"one more set of quotes, so they are not fetched", warn=True)
    add("session OHLC", bool(d.get("session_ohlc")), f"{d.get('session_ohlc')}", warn=True)
    if src in BROKER_SOURCES:
        try:
            _fya = _broker()
            a = _fya.audit_state(symbol, d)
            sa = a.get("spot_tick_age_s")
            wd = a.get("watchdog") or {}
            errs = [e for e in (wd.get("log") or []) if e.get("kind") in ("error", "close", "heal")]
            wd_txt = (f" · watchdog: {wd.get('heals', 0)} re-subscribe(s), {wd.get('forced_reconnects', 0)} socket reopen(s)"
                      + (f" · last event {errs[0]['age_s']}s ago: {errs[0]['kind']} {errs[0]['text'][:90]}" if errs else ""))
            add("index ticking", sa is not None and sa < 15, f"last tick {sa}s ago" + ("" if (sa is not None and sa < 15) else wd_txt), live=True)
            # Fyers answers every subscribe request yes or no. A run of "no"
            # (11011) while REST calls still work means the broker is refusing
            # THIS socket - nearly always because another data socket on the
            # same API app connected after it (Fyers serves one per app).
            rf = wd.get("refusals_10m") or {}
            blk = wd.get("socket_lock_blocked_by")
            if src == "zerodha":
                add("broker stream errors", not rf.get("total"),
                    "none in the last 10 min" if not rf.get("total") else
                    f"{rf.get('total')} stream error(s) in 10 min, last {rf.get('last_age_s')}s ago: "
                    f"{((rf.get('last') or {}).get('text') or '')[:120]}"
                    + (" - the Kite token was rejected: run zerodha_login.py and restart" if rf.get("auth") else ""),
                    warn=True)
                ob = a.get("oi_change_base") or {}
                add("OI change baseline (previous close)", bool(ob.get("contracts")),
                    f"{ob.get('contracts', 0)} contracts from {ob.get('previous_session') or '—'}"
                    + ("" if ob.get("complete") else " (partial - topping up from Kite's daily candles)")
                    + (f" · {ob['backfill_queue']} still queued" if ob.get("backfill_queue") else "")
                    + " - Kite publishes no previous OI, so it is recorded at each close and back-filled once a day",
                    warn=True)
            elif blk:
                add("broker accepting subscriptions", False,
                    f"this copy is NOT streaming: {blk} already holds the Fyers data socket (one per API app). "
                    "Close the other copy of the server and restart this one.")
            else:
                last = rf.get("last") or {}
                what = {"px": "price", "dp": "depth", "auth": "login"}.get(last.get("kind"), "")
                add("broker accepting subscriptions", not rf.get("total"),
                    "no refusals in the last 10 min" if not rf.get("total") else
                    f"Fyers REFUSED {rf.get('px', 0)} price, {rf.get('dp', 0)} depth"
                    + (f" and {rf['auth']} login" if rf.get("auth") else "")
                    + f" request(s) in 10 min (code 11011; last {rf.get('last_age_s')}s ago, a {what} batch of {last.get('n')}). "
                    "Fyers serves ONE market-data socket per API app: if anything else uses this app's socket - "
                    "a second copy of this server, an old python process that never exited, a scanner or notebook "
                    "with the same app id - the one that connected last gets the data and this one is refused. "
                    "Close the others, then restart this server. Retries are held meanwhile so they do not "
                    f"spend API calls; the next automatic socket reopen is at most every {int((wd.get('next_reopen_gap_s') or 900) / 60)} min.")
            uc = (wd.get("price_unconfirmed") or 0) + (wd.get("depth_unconfirmed") or 0)
            add("subscriptions confirmed by the feed", uc == 0,
                f"{wd.get('price_requested', 0)} price / {wd.get('depth_requested', 0)} depth requested · "
                f"{wd.get('price_unconfirmed', 0)} / {wd.get('depth_unconfirmed', 0)} never answered"
                + (f" ({', '.join(s_.split(':')[-1] for s_ in (wd.get('price_unconfirmed_sample') or []) + (wd.get('depth_unconfirmed_sample') or []))[:120]})" if uc else "")
                + " - re-requested automatically with back-off"
                + (f" · rejected by broker: {', '.join(wd['invalid_symbols'][:6])}" if wd.get("invalid_symbols") else ""),
                warn=True)
            add("option price subscriptions", a["price_subscribed"] >= a["options"] * 0.9,
                f"{a['price_subscribed']} of {a['options']} contracts")
            add("options ticking (last 60s)", a["ticking_60s"] >= a["options"] * 0.5,
                f"{a['ticking_60s']} of {a['options']} - quiet far strikes are normal", warn=True, live=True)
            add("depth subscriptions", a["depth_subscribed"] > 0, f"{a['depth_subscribed']} contracts")
            add("5-level depth arriving", a["ladders_fresh_120s"] > 0, f"{a['ladders_fresh_120s']} contracts updated in 2 min"
                + ("" if a["ladders_fresh_120s"] > 0 else f" · last depth message {wd.get('last_depth_age_s')}s ago" + wd_txt), live=True)
            add("total bid / offer arriving", a["totals_fresh_120s"] > 0, f"{a['totals_fresh_120s']} contracts updated in 2 min", live=True)
            add("trade classification (takers)", a["flow_contracts"] > 0,
                f"{a['flow_contracts']} contracts with classified prints - builds from server start", warn=True, live=True)
            cov = {k: v for k, v in (a.get("flow_coverage") or {}).items() if v is not None}
            if cov:
                worst = min(cov.values())
                add("trade classification coverage (futures)", worst >= 0.8,
                    " · ".join(f"{k.split(':')[-1]} {v:.0%}" for k, v in cov.items()) +
                    " of the volume traded since the server started", warn=True, live=True)
            lb = a.get("lot_from_book")
            add("lot size matches the live order book", not lb or (lot and lb % lot == 0),
                f"book says {lb} · master {a.get('lot_from_master')} · used {lot}"
                + (f" · symbol master: {a['master_error']}" if a.get("master_error") else ""))
            lf, lt = a.get("lot_from_data"), a.get("lot_table")
            add("lot size: data vs table", not lf or lf == lot or (lot and lot >= 5 and lf % lot == 0),
                f"from the data {lf} · table {lt} · used {lot}", warn=True)
            rc = a["socket"]
            add("socket reconnects", True, f"{rc['reconnects']} connect(s)" +
                (f"; last {rc['last_reconnect_age_s']}s ago" if rc.get('last_reconnect_age_s') is not None else "") +
                " - subscriptions are re-requested on each")
            out_raw = a.get("raw_rest")
            sock_state = wd
        except Exception as e:  # noqa: BLE001
            add("broker state", False, str(e))
            out_raw = None
    else:
        out_raw = None
    bad = [c for c in checks if c["status"] == "FAIL"]
    warn = [c for c in checks if c["status"] == "warn"]
    return {"symbol": symbol, "verdict": "FAIL" if bad else ("WARN" if warn else "OK"),
            "socket": sock_state,
            "failed": len(bad), "warnings": len(warn), "checks": checks,
            # the raw broker rows the checks were made from, so a field name can
            # be verified rather than assumed
            "raw_samples": out_raw}


def _fetch_via_adapter(symbol: str, expiry, band: int) -> dict:
    """Route the chain fetch to the configured adapter.

    Any adapter failure falls back to the built-in NSE path rather than
    taking the dashboard down: a broker outage should degrade the data,
    not the tool.
    """
    src = RUN_DATA_SOURCE
    if src in BROKER_SOURCES:
        try:
            _fy = _broker()
            return _enrich_adapter_payload(symbol, _attach_oi_rollups(symbol, _fy.fetch_chain(symbol, expiry, band)), band)
        except Exception as e:  # noqa: BLE001
            _fallbacks["n"] += 1
            _fallbacks["last"] = time.time()
            _fallbacks["err"] = f"{symbol}: {str(e)[:160]}"
            print(f"[adapter] {RUN_DATA_SOURCE} failed ({e}) - using NSE for this request")
    if src == "arrow":
        try:
            import nse_adapter_arrow as _arrow
            return _enrich_adapter_payload(symbol, _attach_oi_rollups(symbol, _arrow.fetch_chain(symbol, expiry, band)), band)
        except Exception as e:  # noqa: BLE001
            print(f"[adapter] arrow failed ({e}) - using NSE for this request")
    return _build_response(symbol, expiry, band)


_fallbacks = {"n": 0, "last": 0.0, "err": ""}     # broker requests served by NSE instead


def _fmt_ago(ts: float) -> str:
    if not ts:
        return "never"
    a = time.time() - ts
    return f"{a:.0f}s ago" if a < 120 else f"{a / 60:.0f} min ago" if a < 7200 else f"{a / 3600:.1f} h ago"


def _nse_diag() -> dict:
    """The NSE scraper's state, in the same section/row shape the broker
    adapters report. Memory only - no NSE request is made to build it."""
    h = _build_health_response()
    lt = time.gmtime(time.time() + 19800)
    mkt = lt.tm_wday < 5 and SESSION_OPEN_MIN <= lt.tm_hour * 60 + lt.tm_min <= SESSION_END_MIN
    ages = [time.time() - v.get("ts", 0) for v in _chain_cache.values() if isinstance(v, dict)]
    newest = min(ages) if ages else None
    cool = {k: v for k, v in _nse_chart_cooldown.items() if (v or 0) > time.time()} if isinstance(_nse_chart_cooldown, dict) else {}
    sections = [
        {"title": "NSE session (public site, cookie warm-up)", "rows": [
            ["Session warmed", "yes" if h.get("session_warmed") else "no", "ok" if h.get("session_warmed") else "warn"],
            ["Cookie age", f"{h['session_age_seconds'] // 60} min" if h.get("session_age_seconds") is not None else "—",
             "ok" if h.get("session_fresh") else "warn"],
            ["Re-warm", "every 25 minutes in the background", ""],
            ["Last chain fetched from NSE", _fmt_ago(_last_fetch_time), ""],
            ["Newest cached chain", f"{newest:.0f}s old" if newest is not None else "—",
             "ok" if newest is not None and newest < 60 else ("bad" if mkt else "")],
        ]},
        {"title": "Polling and limits", "rows": [
            ["Background poller", ", ".join(_poller_symbols) or "off", "ok" if _poller_symbols else "warn"],
            ["Chain cache entries", f"{len(_chain_cache)}", ""],
            ["Chart endpoint cooling down", ", ".join(cool) or "no", "warn" if cool else "ok"],
            ["Bhavcopy files cached", f"{h.get('bhavcopy_cached', 0)}", ""],
            ["What NSE cannot give", "no live ticks, no order book, no traded volume on the index, OI ~3-5 min stale", "warn"],
        ]},
    ]
    bad = sum(1 for s_ in sections for r in s_["rows"] if r[2] == "bad")
    warn = sum(1 for s_ in sections for r in s_["rows"] if r[2] == "warn" and r[0] != "What NSE cannot give")
    return {"id": "nse", "name": "NSE (public option chain)",
            "verdict": "bad" if bad else "warn" if warn else "ok",
            "summary": (f"{bad} problem(s)" if bad else f"{warn} warning(s)" if warn else "healthy")
                       + ("" if mkt else " · market closed"),
            "sections": sections, "log": []}


# ══ DIAGNOSTICS EXTRAS ═══════════════════════════════════════════════
# Everything below is read from memory or the local disk. The only network
# traffic is a single NTP packet every ten minutes for the clock check -
# never a broker call.
import collections as _dcoll
import re as _dre
import socket as _dsock
import struct as _dstruct

# ── server log: the last errors, for the tab instead of the terminal ──
_log_ring = _dcoll.deque(maxlen=400)       # (ts, line)
_err_ring = _dcoll.deque(maxlen=80)        # (ts, line)
_ERR_RX = _dre.compile(r"(error|failed|failure|exception|traceback|refused|unavailable|cannot|not usable|"
                       r"rejected|expired|using NSE|falling back|stalled|\[!\])", _dre.I)
_ERR_SKIP = _dre.compile(r"(no refusals|errors? \(10 min\)|0 error|warnings\.warn|RequestsDependencyWarning)", _dre.I)


class _LogTee:
    """Pass everything through to the real stream; keep a copy of each line,
    and of the ones that read like a problem."""
    def __init__(self, stream):
        self._s = stream
        self._buf = ""

    def write(self, text):
        try:
            self._s.write(text)
        except Exception:
            pass
        try:
            self._buf += str(text)
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                line = line.rstrip()
                if not line:
                    continue
                now = time.time()
                _log_ring.append((now, line[:400]))
                if _ERR_RX.search(line) and not _ERR_SKIP.search(line):
                    _err_ring.append((now, line[:400]))
        except Exception:
            pass
        return len(text) if isinstance(text, str) else 0

    def flush(self):
        try:
            self._s.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._s, name)


def _install_log_tee() -> None:
    if not isinstance(sys.stdout, _LogTee):
        sys.stdout = _LogTee(sys.stdout)
    if not isinstance(sys.stderr, _LogTee):
        sys.stderr = _LogTee(sys.stderr)


# ── clock: this computer against an NTP server ──────────────────────
_ntp = {"offset": None, "server": "", "ts": 0.0, "err": "", "busy": False, "rtt": None}
_NTP_SERVERS = ("time.google.com", "pool.ntp.org", "time.cloudflare.com")


def _ntp_query(host: str, timeout: float = 2.0, port: int = 123):
    """SNTP: (offset seconds = true - local, round trip). One UDP packet."""
    pkt = b"\x1b" + 47 * b"\0"
    with _dsock.socket(_dsock.AF_INET, _dsock.SOCK_DGRAM) as s:
        s.settimeout(timeout)
        t0 = time.time()
        s.sendto(pkt, (host, port))
        data, _ = s.recvfrom(48)
        t3 = time.time()
    if len(data) < 48:
        raise ValueError("short NTP reply")
    def _ts(i):
        sec, frac = _dstruct.unpack("!II", data[i:i + 8])
        return sec - 2208988800 + frac / 2 ** 32
    t1, t2 = _ts(32), _ts(40)                     # server receive / transmit
    return ((t1 - t0) + (t2 - t3)) / 2.0, (t3 - t0) - (t2 - t1)


def _ntp_refresh() -> None:
    if _ntp["busy"]:
        return
    _ntp["busy"] = True
    try:
        for host in _NTP_SERVERS:
            try:
                off, rtt = _ntp_query(host)
                _ntp.update(offset=round(off, 3), rtt=round(rtt, 3), server=host, ts=time.time(), err="")
                return
            except Exception as e:  # noqa: BLE001
                _ntp["err"] = f"{host}: {e}"
        _ntp["ts"] = time.time()                  # failed: retry in ten minutes, not every poll
    finally:
        _ntp["busy"] = False


def _clock_check() -> dict:
    if time.time() - _ntp["ts"] > 600:
        threading.Thread(target=_ntp_refresh, daemon=True, name="ntp").start()
    lat = {}
    if _is_broker():
        try:
            lat = _broker().latency_stats(300)
        except Exception:
            lat = {}
    off = _ntp.get("offset")
    # the smallest delay seen is about the clock error plus the shortest
    # network trip: a clearly NEGATIVE one means this clock runs behind
    tick_est = lat.get("min")
    return {"ntp_offset_s": off, "ntp_server": _ntp.get("server"), "ntp_rtt_s": _ntp.get("rtt"),
            "ntp_age_s": round(time.time() - _ntp["ts"], 0) if _ntp["ts"] else None, "ntp_err": _ntp.get("err"),
            "tick_min_delay_s": round(tick_est, 2) if tick_est is not None else None,
            "server_time": time.time()}


# ── silent ATM strikes ───────────────────────────────────────────────
def _silent_strikes(width: int = 5, quiet_s: float = 60.0) -> list:
    """ATM +/- `width` strikes with no tick for `quiet_s` - in market hours a
    liquid strike going quiet is a broken subscription, not a quiet market."""
    if not _is_broker():
        return []
    try:
        A = _broker()
        ticks = A._ticks
    except Exception:
        return []
    now = time.time()
    newest = {}
    for k, e in list(_chain_cache.items()):
        d = (e or {}).get("data") or {}
        sym = d.get("symbol")
        if not sym or not d.get("strikes"):
            continue
        if k.split("|")[1:2] != ["near"]:
            continue                               # the default expiry is the one being traded
        if sym not in newest or e["ts"] > newest[sym][0]:
            newest[sym] = (e["ts"], d)
    out = []
    for sym, (_ts, d) in sorted(newest.items()):
        atm, gap = d.get("atm"), d.get("strike_gap") or 50
        if not atm:
            continue
        rows = []
        for r in d["strikes"]:
            if abs(r["strike"] - atm) > width * gap + 0.5:
                continue
            for p in ("ce", "pe"):
                key = r.get(f"{p}_symbol")
                if not key:
                    continue
                age = now - ((ticks.get(key) or {}).get("ts") or 0)
                rows.append({"strike": int(r["strike"]), "side": p.upper(), "age_s": round(age, 0) if age < 1e8 else None})
        quiet = [x for x in rows if x["age_s"] is None or x["age_s"] > quiet_s]
        out.append({"symbol": sym, "atm": atm, "checked": len(rows), "quiet": quiet})
    return out


# ── recording health: today's archives being written ────────────────
def _dir_stats(path: str) -> dict:
    n = size = 0
    newest = 0.0
    try:
        for root, _dirs, files in _os.walk(path):
            for f in files:
                try:
                    st = _os.stat(_os.path.join(root, f))
                except Exception:
                    continue
                n += 1
                size += st.st_size
                newest = max(newest, st.st_mtime)
    except Exception:
        pass
    return {"files": n, "mb": round(size / 1e6, 1), "newest_age_s": round(time.time() - newest) if newest else None}


def _recording_health() -> dict:
    here = _os.path.dirname(_os.path.abspath(__file__))
    today = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 19800))
    lt = time.gmtime(time.time() + 19800)
    mins = lt.tm_hour * 60 + lt.tm_min
    in_sess = lt.tm_wday < 5 and SESSION_OPEN_MIN <= mins <= SESSION_END_MIN
    syms = sorted({(e or {}).get("data", {}).get("symbol") for e in _chain_cache.values()
                   if (e or {}).get("data", {}).get("symbol")} | set(_poller_symbols or []))
    files = []

    def chk(label, path, expect):
        exists = _os.path.exists(path)
        age = round(time.time() - _os.path.getmtime(path)) if exists else None
        size = _os.path.getsize(path) if exists else 0
        if not expect:
            st = "" if not exists else "ok"
        elif not exists:
            st = "bad" if in_sess else "warn"
        else:
            st = "ok" if (not in_sess or (age is not None and age < 180)) else "bad"
        files.append({"what": label, "file": _os.path.relpath(path, here), "exists": exists,
                      "age_s": age, "kb": round(size / 1024, 1), "status": st})

    started = mins >= 555 or lt.tm_wday >= 5
    for s_ in syms:
        rp = [_os.path.join(_REPLAY_DIR, f"{s_}_{today}{ext}") for ext in (".v2.jsonl", ".jsonl")]
        chk(f"{s_} chain replay", next((p for p in rp if _os.path.exists(p)), rp[0]), started and lt.tm_wday < 5)
        chk(f"{s_} minute ticks", _os.path.join(_TICK_DIR, f"{s_}_{today}.csv"), started and lt.tm_wday < 5)
        chk(f"{s_} context history", _os.path.join(_CTX_DIR, f"{s_}_{today}.v2.jsonl"), started and lt.tm_wday < 5)
    if RUN_DATA_SOURCE == "zerodha":
        chk("NIFTY order-book ticks (book_ticks/)", _os.path.join(here, "book_ticks", f"NIFTY_{today}.csv.gz"),
            started and lt.tm_wday < 5 and _os.environ.get("NSE_BOOK_TICKS", "1").strip().lower() not in ("0", "false", "no", "off"))
        chk("Zerodha closing OI (for tomorrow's OI change)",
            _os.path.join(here, "zerodha_cache", f"oi_close_{today}.json"), started and lt.tm_wday < 5)
    folders = {name: _dir_stats(_os.path.join(here, name)) for name in
               ("replay", "ticks", "ctx", "history", "zerodha_cache", "nse_data_cache") if _os.path.isdir(_os.path.join(here, name))}
    try:
        import shutil as _sh
        du = _sh.disk_usage(here)
        disk = {"free_gb": round(du.free / 1e9, 1), "total_gb": round(du.total / 1e9, 1)}
    except Exception:
        disk = {}
    return {"files": files, "folders": folders, "disk": disk,
            "cleanup": {"last": _fmt_ago(_cleanup_state.get("last") or 0),
                        "keep_replay_days": _os.environ.get("NSE_KEEP_REPLAY_DAYS", "60")}}


def _diag_extras() -> dict:
    out = {"clock": _clock_check(), "silent": _silent_strikes(), "recording": _recording_health(),
           "errors": [{"ts": t, "line": l} for t, l in list(_err_ring)[-25:]][::-1]}
    if _is_broker():
        try:
            A = _broker()
            out["latency"] = A.latency_stats(300)
            out["api"] = A.rest_timeline()
        except Exception as e:  # noqa: BLE001
            out["latency_err"] = str(e)
    return out


# ── self-test: a pre-market check, against what is cached ───────────
def _self_test(symbol: str) -> dict:
    t0 = time.time()
    sym = (symbol or "NIFTY").upper()
    lt = time.gmtime(time.time() + 19800)
    mins = lt.tm_hour * 60 + lt.tm_min
    mkt = lt.tm_wday < 5 and SESSION_OPEN_MIN <= mins <= SESSION_END_MIN
    res = []

    def add(name, status, detail):
        res.append({"test": name, "status": status, "detail": detail})

    A = _broker() if _is_broker() else None
    # 1. token
    if A:
        try:
            tv = A.token_validity()
            add("broker token", "pass" if tv.get("valid") else "fail",
                f"{tv.get('reason')}" + (f" · expires in {tv['expires_in_h']} h" if tv.get("expires_in_h") is not None else ""))
        except Exception as e:  # noqa: BLE001
            add("broker token", "fail", str(e))
    # 2. stream
    if A:
        with A._lock:
            last = max((t.get("ts") or 0 for t in A._ticks.values()), default=0)
        age = time.time() - last if last else None
        if not mkt:
            add("live stream", "skip" if last else "warn",
                "market closed" + (f" · last tick {age / 60:.0f} min ago" if age else " · nothing received yet"))
        else:
            add("live stream", "pass" if age is not None and age < 15 else "fail",
                f"last tick {age:.1f}s ago" if age is not None else "no tick received")
    # 3. chain (from the cache only)
    best = None
    for k, e in list(_chain_cache.items()):
        if k.startswith(f"{sym}|near|") and (best is None or e["ts"] > best["ts"]):
            best = e
    if not best:
        add("option chain", "warn", f"no cached {sym} chain yet - open the Option Chain or Home tab once")
        d = {}
    else:
        d = best["data"] or {}
        st = d.get("strikes") or []
        ivf = sum(1 for r in st if (r.get("ce_iv") or 0) > 0) / max(1, len(st))
        # in an expiry's last hour the options trade at intrinsic and IV cannot be solved: not a fault
        last_hour = 0 < float(d.get("expiry_epoch") or 0) - time.time() < 3600
        base_ok = len(st) >= 20 and (d.get("underlying_value") or 0) > 0
        ok = base_ok and (ivf >= 0.5 or last_hour)
        add("option chain", ("warn" if ivf < 0.5 else "pass") if ok else "fail",
            f"{len(st)} strikes · spot {d.get('underlying_value')} · IV on {ivf:.0%}"
            + (" (expiry's last hour: options at intrinsic)" if base_ok and ivf < 0.5 and last_hour else "")
            + f" · {time.time() - best['ts']:.0f}s old · source {d.get('_source')}")
    # 4. depth
    if A and d:
        dep = (d.get("depth") or {}).get("strikes") or {}
        fresh = sum(1 for v in dep.values() if v and v.get("lts") and time.time() - v["lts"] < 120)
        add("order book (depth)", "pass" if (fresh or not mkt) and dep else ("fail" if mkt else "warn"),
            f"{len(dep)} strikes with a book, {fresh} updated in 2 min" + ("" if mkt else " (market closed)"))
    # 5. candles (from the history cache only)
    if A:
        ikey = (getattr(A, "_idx_key", {}) or {}).get(sym) or (getattr(A, "FYERS_INDEX", {}) or {}).get(sym)
        hc = [(k, v) for k, v in list(getattr(A, "_history_cache", {}).items())
              if isinstance(k, tuple) and len(k) >= 4 and k[0] == ikey and k[1] == 1 and not k[3]]
        started = lt.tm_wday < 5 and mins >= 555
        if not hc:
            add("chart candles", "warn", "no cached 1-minute history yet - open the chart once")
        elif not (hc[0][1][1] or []) and not started:
            add("chart candles", "skip", "no session yet today - the chart fills from 09:15")
        else:
            bars = hc[0][1][1] or []
            last_bar = (time.time() - bars[-1]["t"]) / 60 if bars else None
            add("chart candles", "pass" if bars else "fail",
                f"{len(bars)} bars" + (f" · last bar {last_bar:.0f} min ago" if last_bar is not None else "")
                + (" · with volume" if any((b.get('v') or 0) > 0 for b in bars) else " · no volume"))
    # 6. constituents
    c = _nifty_cache.get(sym) or {}
    rows = ((c.get("data") or {}).get("stocks") or [])
    if sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
        if not c:
            add("index constituents", "warn", "not loaded yet")
        else:
            age = time.time() - c.get("ts", 0)
            add("index constituents", "pass" if rows and (age < 120 or not mkt) else "warn",
                f"{len(rows)} names · {age:.0f}s old")
    # 7. browsers / alerts stream
    with _sse_lock:
        n_sse = len(_sse_clients)
    add("alert & tick stream to browsers", "pass" if n_sse else "warn",
        f"{n_sse} browser tab(s) connected · last event {_fmt_ago(_sse_last.get('ts', 0))}")
    # 8. recording
    rec = [f for f in _recording_health()["files"] if f["what"].startswith(sym)]
    bad = [f for f in rec if f["status"] == "bad"]
    add("today's recording", "fail" if bad else ("pass" if rec and all(f["status"] in ("ok", "") for f in rec) else "warn"),
        "; ".join(f"{f['what'].split(' ', 1)[1]}: " + ("written " + _fmt_ago(time.time() - f["age_s"]) if f["exists"]
                                                      else "not due yet" if f["status"] == "" else "MISSING")
                  for f in rec) or "nothing expected yet")
    # 9. clock
    if time.time() - _ntp["ts"] > 600:
        _ntp_refresh()
    off = _ntp.get("offset")
    add("computer clock", "skip" if off is None else ("pass" if abs(off) < 1 else "warn" if abs(off) < 3 else "fail"),
        f"{off:+.2f}s against {_ntp.get('server')}" if off is not None else f"NTP unreachable ({_ntp.get('err') or 'no answer'})")
    # 10. disk
    here = _os.path.dirname(_os.path.abspath(__file__))
    try:
        import shutil as _sh
        free = _sh.disk_usage(here).free / 1e9
        probe = _os.path.join(here, ".selftest_write")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        _os.remove(probe)
        add("disk", "pass" if free > 2 else "warn" if free > 0.5 else "fail", f"{free:.1f} GB free · writable")
    except Exception as e:  # noqa: BLE001
        add("disk", "fail", f"cannot write next to the server: {e}")
    # 11. fallbacks
    if _is_broker():
        add("broker requests served by NSE instead", "pass" if not _fallbacks["n"] else "warn",
            f"{_fallbacks['n']}" + (f" · last {_fmt_ago(_fallbacks['last'])}: {_fallbacks['err'][:120]}" if _fallbacks["n"] else ""))
    fails = sum(1 for r in res if r["status"] == "fail")
    warns = sum(1 for r in res if r["status"] == "warn")
    return {"symbol": sym, "verdict": "FAIL" if fails else "WARN" if warns else "PASS",
            "ms": round((time.time() - t0) * 1000), "results": res}


def _broker_diag() -> dict:
    """One card per configured source - only the one DATA_SOURCE names."""
    with _sse_lock:
        n_sse = len(_sse_clients)
    out = {"source": RUN_DATA_SOURCE, "name": BROKER_NAME, "ts": time.time(),
           "server": {"uptime_s": round(time.time() - _SERVER_START_TIME), "browsers": n_sse,
                      "fallbacks": {"n": _fallbacks["n"], "last": _fmt_ago(_fallbacks["last"]), "err": _fallbacks["err"]},
                      "chain_cache": len(_chain_cache)},
           "brokers": []}
    try:
        out["extras"] = _diag_extras()
    except Exception as e:  # noqa: BLE001
        out["extras"] = {"error": str(e)}
    if _is_broker():
        try:
            m = _broker()
            if hasattr(m, "diagnostics"):
                out["brokers"].append(m.diagnostics())
            else:
                out["brokers"].append({"id": RUN_DATA_SOURCE, "name": BROKER_NAME, "verdict": "warn",
                                       "summary": "adapter has no diagnostics", "sections": [], "log": []})
        except Exception as e:  # noqa: BLE001
            out["brokers"].append({"id": RUN_DATA_SOURCE, "name": BROKER_NAME, "verdict": "bad",
                                   "summary": f"adapter unavailable: {e}", "sections": [], "log": []})
    elif RUN_DATA_SOURCE == "arrow":
        try:
            import nse_adapter_arrow as _arrow
            st = _arrow.status()
            out["brokers"].append({"id": "arrow", "name": "Arrow", "verdict": "ok" if st.get("connected") else "bad",
                                   "summary": st.get("last_error") or "status only",
                                   "sections": [{"title": "Status", "rows": [[k, str(v), ""] for k, v in st.items()]}], "log": []})
        except Exception as e:  # noqa: BLE001
            out["brokers"].append({"id": "arrow", "name": "Arrow", "verdict": "bad", "summary": str(e), "sections": [], "log": []})
    else:
        out["brokers"].append(_nse_diag())
    try:
        if out["brokers"]:
            with _warm_lock:
                n_mem = len(_warm_mem)
            out["brokers"][0].setdefault("sections", []).append({"title": "Indicator warm-up (previous sessions)", "rows": [
                ["Sessions per chart", f"{_warm_days_cfg()} (NSE_WARM_DAYS)", ""],
                ["Last served", _warm_stats["last"] or "not asked yet", ""],
                ["History calls for warm-up", f"{_warm_stats['broker_calls']} this run (each session once, then disk)",
                 "warn" if _warm_stats["broker_calls"] > 20 else "ok"],
                ["From disk cache", str(_warm_stats["disk_hits"]), ""],
                ["Sessions in memory", str(n_mem), ""],
                ["Saved at today's close", str(_warm_stats["saved_close"]), ""],
                ["Sessions before today", ", ".join(_prev_trading_days(_ctx_day(), limit=_warm_days_cfg() or 1)), ""],
            ]})
    except Exception:
        pass
    return out


def _adapter_streams() -> bool:
    """True when the active adapter pushes its own data.

    When it does, the NSE background poller is pointless (and would keep
    scraping a source we are no longer using), so it is not started.
    """
    return RUN_DATA_SOURCE in ("arrow",) + BROKER_SOURCES


_poller_stop = threading.Event()
_poller_symbols: list = []

# ══════════════════════════════════════════════════════════════════════
# KEEP-AWAKE
# A locked or idle machine will suspend this process, so polling, alert
# detection and the SSE stream all stall until someone touches the keyboard.
# Three defences, applied together because each covers a different case:
#   * macOS  - spawn `caffeinate` to block idle sleep AND App Nap. App Nap in
#              particular throttles a "background" process to ~1 wakeup/minute,
#              which is what makes the poller appear to freeze rather than die.
#   * Windows- SetThreadExecutionState tells the OS this process is doing
#              real work and must not be put to sleep.
#   * Linux  - systemd-inhibit when available.
# A watchdog then reports any gap larger than expected, so if the OS suspends
# us anyway the log says so instead of leaving you guessing.
# ══════════════════════════════════════════════════════════════════════
_caffeinate_proc = None


def _keep_awake(enable: bool = True) -> str:
    """Ask the OS not to suspend this process. Returns what was applied."""
    global _caffeinate_proc
    if not enable:
        return "disabled"
    plat = sys.platform
    try:
        if plat == "darwin":
            import subprocess
            # -i no idle sleep, -m no disk sleep, -s no system sleep on AC,
            # -w tie the caffeinate lifetime to THIS pid so it dies with us
            _caffeinate_proc = subprocess.Popen(
                ["caffeinate", "-i", "-m", "-s", "-w", str(_os.getpid())],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return "macOS caffeinate (idle+disk+system sleep blocked)"
        if plat == "win32":
            import ctypes
            ES_CONTINUOUS = 0x80000000
            ES_SYSTEM_REQUIRED = 0x00000001
            ES_AWAYMODE_REQUIRED = 0x00000040
            ctypes.windll.kernel32.SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)
            return "Windows SetThreadExecutionState (sleep blocked)"
        if plat.startswith("linux"):
            import shutil, subprocess
            if shutil.which("systemd-inhibit"):
                _caffeinate_proc = subprocess.Popen(
                    ["systemd-inhibit", "--what=idle:sleep", "--who=1OPTIONS",
                     "--why=market data poller", "sleep", "infinity"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return "systemd-inhibit (idle+sleep blocked)"
            return "no inhibitor found - install systemd or run with caffeine"
    except FileNotFoundError:
        return f"keep-awake helper not found on {plat}"
    except Exception as e:  # noqa: BLE001
        return f"keep-awake failed: {e}"
    return f"no keep-awake available for {plat}"


def _release_awake() -> None:
    global _caffeinate_proc
    try:
        if _caffeinate_proc:
            _caffeinate_proc.terminate()
            _caffeinate_proc = None
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)  # ES_CONTINUOUS
    except Exception:
        pass


def _watchdog_loop(expected: float):
    """Report suspensions instead of letting them pass silently.

    If the wall clock jumps much further than the sleep we asked for, the
    process was suspended - by a lock screen, a lid close, or the OS. Saying
    so in the log turns "the poller randomly stopped" into a diagnosable fact.
    """
    tick = 10.0
    last = time.time()
    while not _poller_stop.is_set():
        _poller_stop.wait(tick)
        now = time.time()
        drift = now - last - tick
        if drift > max(20.0, expected * 2):
            print(f"[watchdog] process was suspended for ~{drift:.0f}s "
                  f"(machine slept or was throttled) - resuming; "
                  f"chain cache and alert baselines will re-prime on the next tick")
            # a long gap makes the flow baselines meaningless: reset them so
            # the first comparison after waking is not against stale data
            try:
                _flow_prev.clear()
            except Exception:
                pass
        last = now


# symbol -> last time a browser viewed its full chain
_focus_seen: dict = {}
# A background symbol nobody is viewing is refreshed this often instead of
# every poll. Its server-side alerts (9:20 freeze, level relays) still run,
# just with up to this much delay - while the focused index keeps full speed.
_POLL_IDLE_S = float(_os.environ.get("NSE_POLL_IDLE_S", "60"))
_FOCUS_WINDOW_S = 90.0


def _poller_loop(interval: float):
    """Keep hot symbols warm so browsers essentially always hit cache.

    FOCUS-AWARE. Every listed symbol used to be refreshed at full speed
    whether or not anyone was looking at it: with NIFTY on screen, BANKNIFTY's
    whole chain was still fetched every few seconds - about half of all chain
    requests, spent on an index nobody was watching. Now an index a browser is
    viewing keeps the fast cadence and the others drop to _POLL_IDLE_S.
    """
    last_poll: dict = {}
    while not _poller_stop.is_set():
        now = time.time()
        for sym in list(_poller_symbols):
            if _poller_stop.is_set():
                break
            focused = now - _focus_seen.get(sym, 0) < _FOCUS_WINDOW_S
            if not focused and now - last_poll.get(sym, 0) < _POLL_IDLE_S:
                continue
            last_poll[sym] = now
            try:
                data_, _meta = _cached_chain(sym, None, 12, client="poller")
                # record the context history (spot, PCR, VIX ...) for every
                # polled index, not only the one a browser is viewing: the turn
                # light compares Nifty with BankNifty, and an index nobody had
                # opened had no history today. Uses the chain just fetched.
                try:
                    _ctx_record(sym.upper(), data_)
                except Exception:
                    pass
            except Exception as e:  # noqa: BLE001
                print(f"[poller] {sym}: {e}")
        _poller_stop.wait(interval)

def _start_poller(symbols, interval: float):
    global _poller_symbols
    _poller_symbols = [s.upper() for s in symbols if s]
    if not _poller_symbols:
        return
    t = threading.Thread(target=_poller_loop, args=(interval,), daemon=True)
    t.start()
    threading.Thread(target=_watchdog_loop, args=(interval,), daemon=True).start()
    print(f"[i] Background poller: {', '.join(_poller_symbols)} every {interval}s "
          f"(browsers read the shared cache; NSE sees one request per symbol per cycle)")

_TICK_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "ticks")
_REPLAY_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "replay")
_REPLAY_INTERVAL = 60
_replay_due: dict = {}    # sym -> bool (set by chain fetch, consumed after response build)
_replay_last: dict = {}   # sym -> ts

def _record_replay_snapshot(symbol: str) -> None:
    sym = symbol.upper()
    # the session only: a dashboard left open used to keep recording the
    # pre-open and the evening, which every consumer then had to filter
    _g = time.gmtime(time.time() + 19800)
    if _g.tm_wday >= 5 or not (555 <= _g.tm_hour * 60 + _g.tm_min <= 931):
        return
    if time.time() - _replay_last.get(sym, 0) >= _REPLAY_INTERVAL:
        _replay_due[sym] = True

def _write_replay_snapshot(symbol: str, response: dict) -> None:
    sym = symbol.upper()
    if not _replay_due.pop(sym, False):
        return
    _replay_last[sym] = time.time()
    try:
        _os.makedirs(_REPLAY_DIR, exist_ok=True)
        day = time.strftime("%Y-%m-%d")
        path = _os.path.join(_REPLAY_DIR, f"{sym}_{day}.jsonl")
        slim = {k: v for k, v in response.items() if k not in ("strategies",)}
        slim["_replay_ts"] = int(time.time())
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(slim, separators=(",", ":")) + "\n")
    except Exception as e:  # noqa: BLE001
        print(f"[!] Replay snapshot write failed (non-fatal): {e}")

# ── CONTEXT-PANE HISTORY (PCR now / 1-day, VIX, ATM IV, straddle, skew) ──
# The chart's context pane used to be built only from what each browser had
# seen since it opened: a server restart, a refresh on another PC, or a
# switch of index started every line from nothing. The server now records the
# same series itself - every 10 s per index, from the chain it is already
# serving, so no extra broker calls - to ctx/<SYM>_<date>.jsonl, and backfills
# a day from the 1-minute replay archive when the file is missing. Browsers
# merge it into their own history on load, so the lines survive restarts.
# The arithmetic mirrors the dashboard's _recordCtx / _pcrByBand exactly.
_CTX_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "ctx")
_ctx_mem: dict = {}            # (sym, day) -> list of points
_ctx_last: dict = {}           # sym -> last record time
_ctx_lock = threading.Lock()
_ctx_backfilling: set = set()


def _ctx_point(d: dict, ts: float):
    try:
        st = d.get("strikes") or []
        spot = float(d.get("underlying_value") or 0)
        if not st or not spot:
            return None
        gap = float(d.get("strike_gap") or 50)
        atm_row = min(st, key=lambda r: abs(float(r.get("strike") or 0) - spot))
        atm = float(atm_row.get("strike") or 0)
        g = time.gmtime(ts + 19800)
        mins_left = max(5, SESSION_END_MIN - (g.tm_hour * 60 + g.tm_min))        # twin of the page's _pcrKernel (SESS)
        dte = max(1 / 1440, float(d.get("dte") if d.get("dte") is not None else 1))
        ivf = float(d.get("atm_iv") or 12) / 100
        sig = lambda days: spot * ivf * (max(1 / 1440, days) / 365) ** 0.5

        def band(days):
            # soft edges: Gaussian weight on distance from SPOT, as the
            # dashboard's _pcrKernel - a hard window stepped every time spot
            # crossed a strike midpoint
            import math as _mm
            w = max(1.5 * gap, sig(days))
            ce = pe = 0.0
            n = 0
            for r in st:
                z = (float(r.get("strike") or 0) - spot) / w
                if abs(z) > 3:
                    continue
                k = _mm.exp(-0.5 * z * z)
                ce += k * float(r.get("ce_oi") or 0)
                pe += k * float(r.get("pe_oi") or 0)
                if k > 0.1 and (r.get("ce_oi") or r.get("pe_oi")):
                    n += 1
            return round(pe / ce, 4) if n >= 3 and ce > 0 else None
        pcr = band(mins_left / SESSION_LEN_MIN)
        if pcr is None:
            pcr = d.get("pcr")
        pcr1d = band(1)
        sv = (atm_row.get("ce_ltp") or 0) + (atm_row.get("pe_ltp") or 0)
        straddle = round(float(sv), 2) if sv > 0 else None

        def near(k):
            for r in st:
                if abs(float(r.get("strike") or 0) - k) < gap / 2:
                    return r
            return None
        p, c = near(spot - gap * 4), near(spot + gap * 4)
        skew = (round(float(p["pe_iv"]) - float(c["ce_iv"]), 3)
                if p and c and p.get("pe_iv") and c.get("ce_iv") else None)
        vix = d.get("india_vix")
        iv = d.get("atm_iv")
        if pcr is None and vix is None and iv is None and straddle is None:
            return None
        return {"ts": int(ts), "spot": round(spot, 2), "pcr": pcr, "pcr1d": pcr1d,
                "vix": vix, "iv": iv, "straddle": straddle, "skew": skew}
    except Exception:
        return None


def _ctx_day() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(time.time() + 19800))


def _ctx_load(sym: str, day: str) -> list:
    key = (sym, day)
    with _ctx_lock:
        if key in _ctx_mem:
            return _ctx_mem[key]
    pts = []
    path = _os.path.join(_CTX_DIR, f"{sym}_{day}.v2.jsonl")
    try:
        if _os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        pts.append(json.loads(line))
                    except Exception:
                        pass
    except Exception as e:  # noqa: BLE001
        print(f"[ctx] read {path}: {e}")
    pts.sort(key=lambda x: x.get("ts", 0))
    with _ctx_lock:
        _ctx_mem.setdefault(key, pts)
        out = _ctx_mem[key]
    # nothing recorded yet today (first run of this version, or a fresh
    # folder): rebuild what the replay archive holds, in the background
    if not out:
        _ctx_backfill_bg(sym, day)
    return out


_ctx_backfill_tried: set = set()


def _ctx_backfill_bg(sym: str, day: str) -> None:
    # ONCE per index and day. When the archive yielded nothing, every later
    # request for that index started the whole rebuild again - parsing the
    # day's full replay file each time, which starves the chain requests.
    if (sym, day) in _ctx_backfilling or (sym, day) in _ctx_backfill_tried:
        return
    _ctx_backfill_tried.add((sym, day))
    rp = _os.path.join(_REPLAY_DIR, f"{sym}_{day}.jsonl")
    if not _os.path.exists(rp):
        return
    _ctx_backfilling.add((sym, day))

    def _run():
        got = []
        try:
            with open(rp, encoding="utf-8") as f:
                for line in f:
                    try:
                        snap = json.loads(line)
                    except Exception:
                        continue
                    if snap.get("_source") in ("fyers", "zerodha", "arrow") and snap.get("oi_unit") != "contracts":
                        pass                  # PCR is a ratio: units cancel
                    pt = _ctx_point(snap, float(snap.get("_replay_ts") or 0))
                    if pt and pt["ts"]:
                        pt["src"] = "replay"
                        got.append(pt)
        except Exception as e:  # noqa: BLE001
            print(f"[ctx] backfill {sym} {day}: {e}")
        if got:
            with _ctx_lock:
                cur = _ctx_mem.setdefault((sym, day), [])
                have = {p["ts"] // 60 for p in cur}
                add = [p for p in got if p["ts"] // 60 not in have]
                cur.extend(add)
                cur.sort(key=lambda x: x.get("ts", 0))
            try:
                _os.makedirs(_CTX_DIR, exist_ok=True)
                with open(_os.path.join(_CTX_DIR, f"{sym}_{day}.v2.jsonl"), "a", encoding="utf-8") as f:
                    for p in add:
                        f.write(json.dumps(p, separators=(",", ":")) + "\n")
            except Exception as e:  # noqa: BLE001
                print(f"[ctx] backfill write: {e}")
            print(f"[ctx] {sym} {day}: rebuilt {len(add)} point(s) from the replay archive")
        _ctx_backfilling.discard((sym, day))
    threading.Thread(target=_run, daemon=True).start()


def _ctx_record(sym: str, d: dict) -> None:
    """One point every 10 s per index, session hours only, default expiry."""
    now = time.time()
    if now - _ctx_last.get(sym, 0) < 10:
        return
    g = time.gmtime(now + 19800)
    if g.tm_wday >= 5 or not (555 <= g.tm_hour * 60 + g.tm_min <= 931):
        return
    _ctx_last[sym] = now
    try:
        _dir_record(sym, d, now)
    except Exception as e:  # noqa: BLE001
        print(f"[dir] record {sym}: {e}")
    pt = _ctx_point(d, now)
    if not pt:
        return
    day = _ctx_day()
    pts = _ctx_load(sym, day)
    with _ctx_lock:
        pts.append(pt)
        if len(pts) > 6000:
            del pts[:len(pts) - 6000]
    try:
        _os.makedirs(_CTX_DIR, exist_ok=True)
        with open(_os.path.join(_CTX_DIR, f"{sym}_{day}.v2.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(pt, separators=(",", ":")) + "\n")
    except Exception as e:  # noqa: BLE001
        print(f"[ctx] write: {e}")


# ── DIRECTION PANE (Scalper tab, above the RSI): book shift, walls, the other index, PCR, OI, futures CVD, gamma ──
# nse_dirflow computes one point per index every 10 s from the chain already served (no broker call), with
# bias_eval.py's twins, so the pane plots what bias_eval.py scores. Memory plus ctx/<SYM>_<day>.dir.jsonl;
# a day with no recording (and the previous session) is rebuilt from the replay archive once, in the background.
_dir_mem: dict = {}            # (sym, day) -> points
_dir_trk: dict = {}            # sym -> nse_dirflow.Track
_dir_last: dict = {}           # sym -> last record time
_dir_lock = threading.Lock()
_dir_built: set = set()        # (sym, day) rebuilt from replay (or tried)


def _dir_mod():
    import nse_dirflow
    return nse_dirflow


def _dir_record(sym: str, d: dict, now: float = None) -> None:
    """Called from _ctx_record (session hours, default expiry, every 10 s per index)."""
    now = time.time() if now is None else now
    if now - _dir_last.get(sym, 0) < 10:
        return
    _dir_last[sym] = now
    N, day = _dir_mod(), _ctx_day()
    tr = _dir_trk.get(sym)
    if tr is None or tr.day != day:
        tr = _dir_trk[sym] = N.Track()
        tr.day = day
    pt = N.point(d, now, tr)
    if not pt:
        return
    twin = N.TWIN.get(sym)
    with _dir_lock:
        o = N.nearest(_dir_mem.get((twin, day)) or [], now) if twin else None
        N.finish(pt, o.get("bs") if o else None)
        _dir_mem.setdefault((sym, day), []).append(pt)
    try:
        _os.makedirs(_CTX_DIR, exist_ok=True)
        with open(_os.path.join(_CTX_DIR, f"{sym}_{day}.dir.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(pt, separators=(",", ":")) + "\n")
    except Exception as e:  # noqa: BLE001
        print(f"[dir] write: {e}")


def _dir_points(sym: str, day: str) -> list:
    """The day's points: memory, else the file, else (once, in the background) rebuilt from the replay archive."""
    key = (sym, day)
    with _dir_lock:
        if _dir_mem.get(key):
            return list(_dir_mem[key])
    pts = []
    path = _os.path.join(_CTX_DIR, f"{sym}_{day}.dir.jsonl")
    if _os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        pts.append(json.loads(line))
                    except Exception:
                        pass
        except Exception as e:  # noqa: BLE001
            print(f"[dir] read {path}: {e}")
    if pts:
        pts.sort(key=lambda p: p.get("ts", 0))
        with _dir_lock:
            cur = _dir_mem.setdefault(key, [])
            if not cur:
                cur.extend(pts)
            return list(cur)
    if key not in _dir_built:
        _dir_built.add(key)

        def _run():
            N = _dir_mod()
            twin = N.TWIN.get(sym)
            try:
                got = N.from_replay(_os.path.join(_REPLAY_DIR, f"{sym}_{day}.jsonl")) if _os.path.exists(_os.path.join(_REPLAY_DIR, f"{sym}_{day}.jsonl")) else []
                oth = N.from_replay(_os.path.join(_REPLAY_DIR, f"{twin}_{day}.jsonl")) if twin and _os.path.exists(_os.path.join(_REPLAY_DIR, f"{twin}_{day}.jsonl")) else []
                N.pair(got, oth)
            except Exception as e:  # noqa: BLE001
                print(f"[dir] rebuild {sym} {day}: {e}")
                got = []
            if got:
                with _dir_lock:
                    cur = _dir_mem.setdefault(key, [])
                    have = {p["ts"] for p in cur}
                    cur.extend(p for p in got if p["ts"] not in have)
                    cur.sort(key=lambda p: p["ts"])
                print(f"[dir] {sym} {day}: rebuilt {len(got)} point(s) from the replay archive")
        threading.Thread(target=_run, daemon=True, name="dir-rebuild").start()
    return []


def _dir_history(sym: str, since: float = 0, prev: bool = False) -> dict:
    day = _ctx_day()
    out = {"symbol": sym, "day": day, "points": [p for p in _dir_points(sym, day) if p.get("ts", 0) > since]}
    if prev:
        pd_ = (_prev_trading_days(day, limit=1) or [None])[0]
        out["prev_day"] = pd_
        out["prev"] = _dir_points(sym, pd_) if pd_ else []
    return out


def _ctx_history(sym: str, since: float = 0) -> list:
    pts = _ctx_load(sym, _ctx_day())
    with _ctx_lock:
        return [p for p in pts if p.get("ts", 0) > since]


# ── TURN TIMES: when in the session Nifty has historically turned ─────────
# For each past session: the MAJOR turns - a zigzag with a reversal threshold
# of a quarter of that day's range (so 2-5 turns a day, not every wiggle),
# plus the day's high and low. Each turn is filed in a 15-minute bucket of
# the session, as a LOW (a rally started there) or a HIGH (a fall started
# there), with the move that followed in the next 30 minutes.
# A bucket is marked when it holds clearly more turns than an even spread
# would put there (at least 1.5x and at least 3, binomial p < 0.10). A
# second, MIDDAY tier (10:00-15:00, smaller swings, judged only against the
# other midday slots) fills the middle of the session. It is a
# description of past sessions - a time that has often turned - not a
# promise about today.
_turn_cache: dict = {}


def _turn_study(symbol: str = "NIFTY", days: int = 60) -> dict:
    import math as _m
    sym = symbol.upper()
    day_key = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 19800))
    ck = (sym, days, day_key)
    if ck in _turn_cache:
        return _turn_cache[ck]
    bars, src = [], None
    if _is_broker():
        try:
            _fy = _broker()
            if _fy.is_configured():
                bars = _fy.fetch_history_days(sym, days)
                src = f"{RUN_DATA_SOURCE} 1-min history"
        except Exception as e:  # noqa: BLE001
            print(f"[turns] fyers history: {e}")
    by_day: dict = {}
    for b in bars:
        d = time.strftime("%Y-%m-%d", time.gmtime(b["t"] + 19800))
        by_day.setdefault(d, []).append((b["t"], b["c"]))
    if not by_day and _os.path.isdir(_TICK_DIR):
        # no broker history: the server's own minute archive
        for f in sorted(_os.listdir(_TICK_DIR)):
            if f.startswith(sym + "_") and f.endswith(".csv"):
                d = f[len(sym) + 1:-4]
                a = _load_archive(sym, d)
                if a:
                    by_day[d] = sorted((m * 60, v) for m, v in a.items())
        src = "local minute archive"
    today = day_key
    by_day.pop(today, None)                     # today is what we are trading, not evidence
    B = 25                                      # 15-minute buckets, 09:15 .. 15:29
    lows = [0] * B; highs = [0] * B; follow = [[] for _ in range(B)]
    n_days = 0

    def _zig(px, thr):
        # zigzag on closes: a turn is confirmed once price has come back by
        # the threshold from the extreme it made
        piv = []                                 # (index, 'H'|'L')
        zdir, ext, lo_i, hi_i = 0, 0, 0, 0
        for i in range(1, len(px)):
            if zdir == 0:
                if px[i] < px[lo_i]:
                    lo_i = i
                if px[i] > px[hi_i]:
                    hi_i = i
                if px[i] - px[lo_i] >= thr:
                    piv.append((lo_i, "L")); zdir, ext = 1, i
                elif px[hi_i] - px[i] >= thr:
                    piv.append((hi_i, "H")); zdir, ext = -1, i
            elif zdir == 1:
                if px[i] > px[ext]:
                    ext = i
                elif px[ext] - px[i] >= thr:
                    piv.append((ext, "H")); zdir, ext = -1, i
            else:
                if px[i] < px[ext]:
                    ext = i
                elif px[i] - px[ext] >= thr:
                    piv.append((ext, "L")); zdir, ext = 1, i
        return piv

    # MIDDAY tier: 10:00-15:00 judged on its own. The open and the close
    # hold most of a day's extremes, so against an even spread over the
    # whole session the middle of the day can never stand out. Here the
    # swings are smaller (12% of the day's range) and each 15-minute slot is
    # compared only with the other midday slots.
    M0, M1 = 600, 900
    MB = (M1 - M0) // 15
    mlows = [0] * MB; mhighs = [0] * MB; mfollow = [[] for _ in range(MB)]
    for d, ser in by_day.items():
        ser = [(t, p) for t, p in ser if _in_session(_ist_min_of(t))]
        if len(ser) < 120:
            continue
        n_days += 1
        px = [p for _, p in ser]
        rng = max(px) - min(px)
        if rng <= 0:
            continue
        thr = max(rng * 0.25, px[0] * 0.0015)
        piv = _zig(px, thr)
        # the day's own extremes count too
        ih, il = px.index(max(px)), px.index(min(px))
        for k, kind in ((ih, "H"), (il, "L")):
            if all(abs(k - j) > 5 for j, _ in piv):
                piv.append((k, kind))
        for k, kind in piv:
            mn = _ist_min_of(ser[k][0])
            b = min(B - 1, max(0, (mn - 555) // 15))
            (lows if kind == "L" else highs)[b] += 1
            j = min(len(px) - 1, k + 30)
            follow[b].append(abs(px[j] - px[k]))
        for k, kind in _zig(px, max(rng * 0.12, px[0] * 0.0008)):
            mn = _ist_min_of(ser[k][0])
            if not (M0 <= mn < M1):
                continue
            b = (mn - M0) // 15
            (mlows if kind == "L" else mhighs)[b] += 1
            j = min(len(px) - 1, k + 30)
            mfollow[b].append(abs(px[j] - px[k]))
    total = sum(lows) + sum(highs)
    out = []
    p0 = 1.0 / B
    for b in range(B):
        c = lows[b] + highs[b]
        exp = total * p0
        # binomial upper tail P(X >= c)
        p = 0.0
        if total and c:
            for k in range(c, total + 1):
                p += _m.comb(total, k) * p0 ** k * (1 - p0) ** (total - k)
        mark = c >= 3 and c >= 1.5 * exp and p < 0.10
        mn = 555 + b * 15
        lab = f"{mn // 60:02d}:{mn % 60:02d}"
        bias = "rally" if c and lows[b] / c >= 0.65 else "crash" if c and highs[b] / c >= 0.65 else "turn"
        out.append({"bucket": b, "time": lab, "min": mn, "turns": c, "lows": lows[b], "highs": highs[b],
                    "expected": round(exp, 1), "p": round(p, 3), "marked": bool(mark), "bias": bias,
                    "follow30": round(sum(follow[b]) / len(follow[b]), 1) if follow[b] else None})
    def _tail(c, n, q):
        return sum(_m.comb(n, k) * q ** k * (1 - q) ** (n - k) for k in range(c, n + 1)) if n and c else 1.0
    mtot = sum(mlows) + sum(mhighs)
    mid = []
    for b in range(MB):
        c = mlows[b] + mhighs[b]
        exp = mtot / MB
        p = _tail(c, mtot, 1.0 / MB)
        mn = M0 + b * 15
        bias = "rally" if c and mlows[b] / c >= 0.65 else "crash" if c and mhighs[b] / c >= 0.65 else "turn"
        mid.append({"bucket": b, "time": f"{mn // 60:02d}:{mn % 60:02d}", "min": mn, "turns": c,
                    "lows": mlows[b], "highs": mhighs[b], "expected": round(exp, 1),
                    "ratio": round(c / exp, 2) if exp else None, "p": round(p, 3),
                    "marked": bool(c >= 3 and c >= 1.3 * exp and p < 0.10), "lean": False, "bias": bias,
                    "follow30": round(sum(mfollow[b]) / len(mfollow[b]), 1) if mfollow[b] else None})
    # each midday hour with nothing clear still shows its busiest slot, as a
    # faint LEAN line, when that slot is above the midday average - so the
    # chart says "most often around here" instead of going blank
    major_min = {x["min"] for x in out if x["marked"]}
    for h0 in range(M0, M1, 60):
        hr = [x for x in mid if h0 <= x["min"] < h0 + 60]
        if any(x["marked"] for x in hr):
            continue
        top = max(hr, key=lambda x: x["turns"], default=None)
        if top and top["turns"] >= 2 and top["ratio"] and top["ratio"] > 1.0:
            top["lean"] = True
    midday = [x for x in mid if (x["marked"] or x["lean"]) and x["min"] not in major_min]
    res = {"symbol": sym, "days": n_days, "turns": total, "source": src, "buckets": out,
           "marked": [x for x in out if x["marked"]], "midday": midday, "midday_turns": mtot,
           "asof": day_key}
    if n_days:
        _turn_cache[ck] = res
    return res


# ── one-time units migration of the replay archive ──────────────────────
# Broker snapshots were recorded with OI / OI change / volume in SHARES while
# everything that reads them assumes CONTRACTS (NSE's unit). The adapter now
# converts at the source; this converts what was already recorded, so a day
# does not change units half-way through and past days compare like with
# like. Each file is copied to replay/_pre_units_backup/ before it is
# rewritten, and a snapshot is converted only when it is provably in shares:
# from a broker source, and every OI / volume figure a whole multiple of the
# lot. Snapshots already marked oi_unit=contracts are left alone.
_QTY_FIELDS_ROW = ("ce_oi", "pe_oi", "ce_oi_chg", "pe_oi_chg", "ce_volume", "pe_volume",
                   "ce_oi_15m", "pe_oi_15m", "ce_d60", "pe_d60")
_QTY_FIELDS_TOP = ("futures_oi", "futures_oi_chg", "futures_volume", "futures_far_oi",
                   "total_ce_oi", "total_pe_oi")


def _snapshot_to_contracts(snap: dict):
    """Convert one snapshot in place; returns True if it changed."""
    import math as _m
    if not isinstance(snap, dict):
        return False
    if str(snap.get("_source") or "") not in ("fyers", "zerodha", "arrow"):
        return False                       # the broker feed always counts shares
    # already in contracts: leave it - unless it was divided by an impossible
    # lot (the adapter briefly read the lot from OI and got 5); then undo that
    q_old = 1.0
    if snap.get("oi_unit") == "contracts":
        q = snap.get("qty_per_contract")
        if q is None or float(q) >= 15:
            return False
        q_old = float(q)
    # The lot: today's VOLUME (trades happen in the current lot) - never OI,
    # which mixes lots across a lot-size revision (65 and 75 -> divisor 5).
    vols = []
    for r in snap.get("strikes") or []:
        for k in ("ce_volume", "pe_volume"):
            v = r.get(k)
            if v and v > 0:
                vols.append(int(round(v * q_old)))
    gv = 0
    if len(vols) >= 12:
        for v in vols:
            gv = _m.gcd(gv, v)
    lot = int(snap.get("lot_size") or 0)
    if lot < 15:
        lot = 0                            # a recorded lot of 1 or 5 was itself a bug
    if gv >= 15 and (not lot or gv % lot != 0):
        lot = gv
    if not lot:
        lot = {"NIFTY": 65, "BANKNIFTY": 30, "FINNIFTY": 60, "MIDCPNIFTY": 120}.get(
            str(snap.get("symbol") or "").upper(), 0)
    if not lot:
        return False
    f = q_old / lot
    for r in snap.get("strikes") or []:
        for k in _QTY_FIELDS_ROW:
            if r.get(k):
                r[k] = round(float(r[k]) * f, 2)
    for nb in ("nearby",):
        for r in snap.get(nb) or []:
            for k in _QTY_FIELDS_ROW:
                if r.get(k):
                    r[k] = round(float(r[k]) * f, 2)
    for one in ("support", "resistance"):
        r = snap.get(one)
        if isinstance(r, dict):
            for k in _QTY_FIELDS_ROW:
                if r.get(k):
                    r[k] = round(float(r[k]) * f, 2)
    for k in _QTY_FIELDS_TOP:
        if snap.get(k):
            snap[k] = round(float(snap[k]) * f, 2)
    snap["lot_size"] = lot
    snap["oi_unit"] = "contracts"
    snap["qty_per_contract"] = lot
    return True


def _migrate_replay_units(only_today: bool = False) -> None:
    import glob as _glob
    import shutil as _sh
    if not _os.path.isdir(_REPLAY_DIR):
        return
    marker = _os.path.join(_REPLAY_DIR, "_units_migrated.txt")
    done = set()
    try:
        with open(marker, encoding="utf-8") as fh:
            done = {ln.strip() for ln in fh if ln.strip()}
    except Exception:
        pass
    today = time.strftime("%Y-%m-%d")
    files = sorted(_glob.glob(_os.path.join(_REPLAY_DIR, "*_????-??-??.jsonl")))
    if only_today:
        files = [f for f in files if f.endswith(f"_{today}.jsonl")]
    bak_dir = _os.path.join(_REPLAY_DIR, "_pre_units_backup")
    n_files = n_snaps = 0
    for path in files:
        name = _os.path.basename(path)
        # A first pass took the lot from OI, which read 5 on contracts whose
        # OI mixes two lot sizes. Files converted with a lot under 15 are put
        # back from their backup and converted again.
        try:
            bak0 = _os.path.join(bak_dir, name)
            if _os.path.exists(bak0):
                with open(path, encoding="utf-8") as fh:
                    bad = any('"qty_per_contract":' in ln and
                              (lambda q: q is not None and q < 15)(json.loads(ln).get("qty_per_contract"))
                              for ln in fh if ln.strip())
                if bad:
                    _sh.copy2(bak0, path)
                    done.discard(name)
                    print(f"[units] {name}: earlier conversion used a wrong lot - restored and redone")
        except Exception as _re:  # noqa: BLE001
            print(f"[units] {name}: recheck failed: {_re}")
        if name in done and not name.endswith(f"_{today}.jsonl"):
            continue
        try:
            changed, out = 0, []
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    try:
                        snap = json.loads(line)
                    except Exception:
                        out.append(line)
                        continue
                    if _snapshot_to_contracts(snap):
                        changed += 1
                        out.append(json.dumps(snap, separators=(",", ":")))
                    else:
                        out.append(line)
            if changed:
                _os.makedirs(bak_dir, exist_ok=True)
                bak = _os.path.join(bak_dir, name)
                if not _os.path.exists(bak):
                    _sh.copy2(path, bak)
                tmp = path + ".units.tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(out) + "\n")
                _os.replace(tmp, path)
                n_files += 1
                n_snaps += changed
            if not name.endswith(f"_{today}.jsonl"):
                with open(marker, "a", encoding="utf-8") as fh:
                    fh.write(name + "\n")
        except Exception as e:  # noqa: BLE001
            print(f"[units] {name}: {e}")
    if n_files:
        print(f"[units] replay archive: {n_snaps} snapshot(s) in {n_files} file(s) converted from shares "
              f"to contracts (originals in replay/_pre_units_backup/)")


def _replay_index(symbol: str, day: str) -> dict:
    path = _os.path.join(_REPLAY_DIR, f"{symbol.upper()}_{day}.jsonl")
    if not _os.path.exists(path):
        return {"symbol": symbol, "date": day, "timestamps": []}
    ts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ts.append(json.loads(line).get("_replay_ts", 0))
            except Exception:
                ts.append(0)
    return {"symbol": symbol, "date": day, "timestamps": ts}

def _replay_snapshot(symbol: str, day: str, idx: int) -> dict | None:
    path = _os.path.join(_REPLAY_DIR, f"{symbol.upper()}_{day}.jsonl")
    if not _os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == idx:
                try:
                    return json.loads(line)
                except Exception:
                    return None
    return None

def _replay_dates(symbol: str) -> list:
    if not _os.path.isdir(_REPLAY_DIR):
        return []
    pre = symbol.upper() + "_"
    return sorted(f[len(pre):-6] for f in _os.listdir(_REPLAY_DIR)
                  if f.startswith(pre) and f.endswith(".jsonl"))


# ── Rule-based intraday backtester over recorded replay data ────────────────
# StockMock-style: time-based entry/exit, ATM-offset or delta strike selection,
# per-leg SL / profit-lock, combined SL/target. Runs on ./replay/*.jsonl files
# recorded by this server (1 snapshot/min) — your own data, unlimited runs.
import math as _math

def _bt_norm_cdf(x):
    return 0.5 * (1.0 + _math.erf(x / _math.sqrt(2.0)))

def _bt_delta(spot, strike, dte_days, iv_pct, opt_type):
    try:
        T = max(0.25, dte_days) / 365.0
        sig = max(0.005, iv_pct / 100.0)
        d1 = (_math.log(spot / strike) + (0.07 + sig * sig / 2) * T) / (sig * _math.sqrt(T))
        return _bt_norm_cdf(d1) if opt_type == "CE" else _bt_norm_cdf(d1) - 1.0
    except Exception:
        return None

def _bt_load_day(symbol, day):
    path = _os.path.join(_REPLAY_DIR, f"{symbol.upper()}_{day}.jsonl")
    if not _os.path.exists(path):
        return []
    snaps = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                snaps.append(json.loads(line))
            except Exception:
                pass
    return snaps

def _bt_hhmm(ts):
    return time.strftime("%H:%M", time.localtime(ts))

def _bt_resolve_strike(snap, leg):
    """strike_sel: 'ATM', 'ATM+2', 'ATM-1', or 'delta:0.25'."""
    sel = str(leg.get("strike_sel", "ATM")).upper()
    gap = snap.get("strike_gap") or 50
    atm = snap.get("atm")
    if sel.startswith("DELTA:"):
        try:
            target = abs(float(sel.split(":", 1)[1]))
        except ValueError:
            return None
        spot, dte = snap.get("underlying_value"), snap.get("dte", 1)
        best, bd = None, 1e9
        for s in snap.get("strikes", []):
            iv = s.get("ce_iv" if leg["type"] == "CE" else "pe_iv") or 0
            if iv <= 0.5:
                continue
            d = _bt_delta(spot, s["strike"], dte, iv, leg["type"])
            if d is None:
                continue
            diff = abs(abs(d) - target)
            if diff < bd:
                bd, best = diff, s["strike"]
        return best
    off = 0
    if sel.startswith("ATM+"):
        off = int(sel[4:] or 0)
    elif sel.startswith("ATM-"):
        off = -int(sel[4:] or 0)
    return (atm + off * gap) if atm else None

def _bt_ltp(snap, strike, opt_type):
    for s in snap.get("strikes", []):
        if s["strike"] == strike:
            return s.get("ce_ltp" if opt_type == "CE" else "pe_ltp")
    return None

def run_backtest(symbol, spec):
    days = spec.get("dates") or _replay_dates(symbol)
    entry_t, exit_t = spec.get("entry_time", "09:20"), spec.get("exit_time", "15:15")
    legs_spec = spec.get("legs", [])
    sl_pct = spec.get("sl_pct")            # per-leg stop, % of entry premium
    tgt_pct = spec.get("target_pct")       # per-leg profit lock, % of entry premium
    comb_sl = spec.get("combined_sl")      # ₹ per lot (positive number)
    comb_tgt = spec.get("combined_target") # ₹ per lot
    if not legs_spec:
        return {"error": "Need legs"}
    results = []
    for day in days:
        snaps = _bt_load_day(symbol, day)
        if len(snaps) < 3:
            continue
        lot = snaps[0].get("lot_size") or 50
        # entry snapshot = first at/after entry_time
        ei = next((i for i, s in enumerate(snaps) if _bt_hhmm(s.get("_replay_ts", 0)) >= entry_t), None)
        if ei is None or ei >= len(snaps) - 1:
            continue
        entry_snap = snaps[ei]
        legs = []
        ok = True
        for ls in legs_spec:
            k = _bt_resolve_strike(entry_snap, ls)
            p = _bt_ltp(entry_snap, k, ls["type"]) if k else None
            if not k or not p:
                ok = False
                break
            legs.append({"side": ls["side"], "type": ls["type"], "strike": k, "qty": int(ls.get("qty", 1)),
                         "entry": p, "exit": None, "exit_reason": None, "exit_time": None})
        if not ok:
            continue
        day_min_mtm = 0.0
        exit_reason = "time"
        # walk forward
        for i in range(ei + 1, len(snaps)):
            snap = snaps[i]
            hhmm = _bt_hhmm(snap.get("_replay_ts", 0))
            mtm = 0.0
            all_closed = True
            for leg in legs:
                if leg["exit"] is not None:
                    mtm += (leg["entry"] - leg["exit"] if leg["side"] == "SELL" else leg["exit"] - leg["entry"]) * leg["qty"]
                    continue
                ltp = _bt_ltp(snap, leg["strike"], leg["type"])
                if ltp is None:
                    all_closed = False
                    continue
                # per-leg SL / target
                if leg["side"] == "SELL":
                    if sl_pct and ltp >= leg["entry"] * (1 + sl_pct / 100.0):
                        leg["exit"], leg["exit_reason"], leg["exit_time"] = ltp, f"leg SL {sl_pct}%", hhmm
                    elif tgt_pct and ltp <= leg["entry"] * (1 - tgt_pct / 100.0):
                        leg["exit"], leg["exit_reason"], leg["exit_time"] = ltp, f"profit lock {tgt_pct}%", hhmm
                else:
                    if sl_pct and ltp <= leg["entry"] * (1 - sl_pct / 100.0):
                        leg["exit"], leg["exit_reason"], leg["exit_time"] = ltp, f"leg SL {sl_pct}%", hhmm
                    elif tgt_pct and ltp >= leg["entry"] * (1 + tgt_pct / 100.0):
                        leg["exit"], leg["exit_reason"], leg["exit_time"] = ltp, f"profit lock {tgt_pct}%", hhmm
                cur = leg["exit"] if leg["exit"] is not None else ltp
                if leg["exit"] is None:
                    all_closed = False
                mtm += (leg["entry"] - cur if leg["side"] == "SELL" else cur - leg["entry"]) * leg["qty"]
            mtm_rs = mtm * lot
            day_min_mtm = min(day_min_mtm, mtm_rs)
            # combined SL / target / time exit
            hit_comb_sl = comb_sl and mtm_rs <= -abs(comb_sl)
            hit_comb_tgt = comb_tgt and mtm_rs >= abs(comb_tgt)
            if hit_comb_sl or hit_comb_tgt or hhmm >= exit_t or all_closed:
                for leg in legs:
                    if leg["exit"] is None:
                        ltp = _bt_ltp(snap, leg["strike"], leg["type"])
                        leg["exit"] = ltp if ltp is not None else leg["entry"]
                        leg["exit_time"] = hhmm
                        leg["exit_reason"] = "combined SL" if hit_comb_sl else ("combined target" if hit_comb_tgt else "time exit")
                exit_reason = "combined SL" if hit_comb_sl else ("combined target" if hit_comb_tgt else ("all legs closed" if all_closed else "time exit"))
                break
        pnl = sum((l["entry"] - l["exit"] if l["side"] == "SELL" else l["exit"] - l["entry"]) * l["qty"] for l in legs if l["exit"] is not None) * lot
        results.append({"date": day, "pnl": round(pnl, 2), "max_dd": round(day_min_mtm, 2),
                        "exit_reason": exit_reason, "entry_time": _bt_hhmm(entry_snap.get("_replay_ts", 0)),
                        "legs": legs})
    if not results:
        return {"symbol": symbol, "days": [], "summary": {"note": "No usable recorded days for this spec — record more sessions first."}}
    pnls = [r["pnl"] for r in results]
    wins = [p for p in pnls if p > 0]
    summary = {
        "n_days": len(results), "total": round(sum(pnls), 2),
        "win_rate": round(len(wins) / len(results) * 100, 1),
        "avg": round(sum(pnls) / len(results), 2),
        "best": round(max(pnls), 2), "worst": round(min(pnls), 2),
        "max_dd": round(min(r["max_dd"] for r in results), 2),
    }
    return {"symbol": symbol, "days": results, "summary": summary}


# ── Measured levels from the replay archive (TPO, max-pain stats, ToD) ──────
def _replay_all_days(symbol):
    return [(d, _bt_load_day(symbol, d)) for d in _replay_dates(symbol)]

def compute_tpo_levels(symbol):
    """Per recorded day: time-at-price profile POC / VAH / VAL from 1-min spot
    samples, plus naked (unrevisited) status of each prior day's POC."""
    days = []
    for day, snaps in _replay_all_days(symbol):
        spots = [s.get("underlying_value") for s in snaps if s.get("underlying_value")]
        if len(spots) < 30:
            continue
        lo, hi = min(spots), max(spots)
        if hi <= lo:
            continue
        nbins = 40
        w = (hi - lo) / nbins
        bins = [0] * nbins
        for p in spots:
            bins[min(nbins - 1, int((p - lo) / w))] += 1
        poc_i = bins.index(max(bins))
        poc = lo + (poc_i + 0.5) * w
        # value area: expand around POC until 70% of samples covered
        total = sum(bins)
        covered = bins[poc_i]
        a = b = poc_i
        while covered < 0.7 * total and (a > 0 or b < nbins - 1):
            up = bins[b + 1] if b < nbins - 1 else -1
            dn = bins[a - 1] if a > 0 else -1
            if up >= dn:
                b += 1; covered += bins[b]
            else:
                a -= 1; covered += bins[a]
        days.append({"date": day, "poc": round(poc, 1), "vah": round(lo + (b + 1) * w, 1),
                     "val": round(lo + a * w, 1), "hi": round(hi, 1), "lo": round(lo, 1)})
    # naked POC: not touched by any LATER day's range
    for i, d in enumerate(days):
        naked = True
        for later in days[i + 1:]:
            if later["lo"] <= d["poc"] <= later["hi"]:
                naked = False
                break
        d["naked"] = naked and i < len(days) - 1   # today's own POC isn't "naked" yet
    return {"symbol": symbol, "days": days}

def compute_maxpain_stats(symbol):
    """Does price actually converge toward max pain intraday? Measured from
    your own recorded days: |spot−MP| early vs at close, per day."""
    rows = []
    for day, snaps in _replay_all_days(symbol):
        if len(snaps) < 30:
            continue
        early = next((s for s in snaps if _bt_hhmm(s.get("_replay_ts", 0)) >= "10:00"), snaps[0])
        last = snaps[-1]
        mp = early.get("max_pain")
        s0, s1 = early.get("underlying_value"), last.get("underlying_value")
        if not (mp and s0 and s1):
            continue
        d0, d1 = abs(s0 - mp), abs(s1 - mp)
        rows.append({"date": day, "max_pain": mp, "dist_10am": round(d0, 1),
                     "dist_close": round(d1, 1), "converged": d1 < d0,
                     "dte": early.get("dte")})
    if not rows:
        return {"symbol": symbol, "days": [], "summary": {"note": "No recorded days yet."}}
    conv = [r for r in rows if r["converged"]]
    expiry_rows = [r for r in rows if (r["dte"] or 9) <= 0]
    summary = {
        "n_days": len(rows),
        "converge_rate": round(len(conv) / len(rows) * 100, 1),
        "avg_move_toward": round(sum(r["dist_10am"] - r["dist_close"] for r in rows) / len(rows), 1),
        "expiry_days": len(expiry_rows),
        "expiry_converge_rate": round(len([r for r in expiry_rows if r["converged"]]) / len(expiry_rows) * 100, 1) if expiry_rows else None,
    }
    return {"symbol": symbol, "days": rows, "summary": summary}

def compute_tod_seasonality(symbol):
    """Average |Δspot| and range per 15-min bucket across recorded days —
    WHEN does this market actually move?"""
    from collections import defaultdict as _dd
    buckets = _dd(lambda: {"absmove": [], "rng": []})
    for day, snaps in _replay_all_days(symbol):
        by_bucket = _dd(list)
        for s in snaps:
            sp = s.get("underlying_value")
            if not sp:
                continue
            hhmm = _bt_hhmm(s.get("_replay_ts", 0))
            try:
                h, m = int(hhmm[:2]), int(hhmm[3:5])
            except ValueError:
                continue
            key = f"{h:02d}:{(m // 15) * 15:02d}"
            by_bucket[key].append(sp)
        for key, sps in by_bucket.items():
            if len(sps) >= 2:
                buckets[key]["absmove"].append(abs(sps[-1] - sps[0]))
                buckets[key]["rng"].append(max(sps) - min(sps))
    out = []
    for key in sorted(buckets):
        b = buckets[key]
        out.append({"bucket": key,
                    "avg_move": round(sum(b["absmove"]) / len(b["absmove"]), 1),
                    "avg_range": round(sum(b["rng"]) / len(b["rng"]), 1),
                    "n": len(b["absmove"])})
    return {"symbol": symbol, "buckets": out}


# ── Level touch-and-react statistics (grades round numbers on YOUR data) ────
def compute_level_stats(symbol):
    """For every recorded day: how did price react at round 500/1000 levels?
    Touch = within 0.04%% of the level; bounce = reversed >=0.1%% away against
    the approach direction within the next 15 samples; else break/absorb."""
    tiers = {"1000": [], "500": []}
    for day, snaps in _replay_all_days(symbol):
        spots = [s.get("underlying_value") for s in snaps if s.get("underlying_value")]
        if len(spots) < 40:
            continue
        for unit_name, unit in (("1000", 1000), ("500", 500)):
            seen = set()
            for i in range(3, len(spots) - 16):
                p = spots[i]
                lvl = round(p / unit) * unit
                if unit_name == "500" and lvl % 1000 == 0:
                    continue          # pure-500s only; 1000s counted in their own tier
                if lvl in seen or abs(p - lvl) / lvl > 0.0004:
                    continue
                approach = spots[i] - spots[i - 3]
                if abs(approach) < lvl * 0.0003:
                    continue          # drifting sideways, not an approach
                seen.add(lvl)
                fut = spots[i + 1:i + 16]
                moved_back = any((f - lvl) * (1 if approach < 0 else -1) > lvl * 0.001 for f in fut)
                moved_thru = any((f - lvl) * (1 if approach > 0 else -1) > lvl * 0.001 for f in fut)
                if moved_back and not moved_thru:
                    tiers[unit_name].append(1)
                elif moved_thru:
                    tiers[unit_name].append(0)
    out = {}
    for name, arr in tiers.items():
        out[name] = {"touches": len(arr), "bounce_rate": round(sum(arr) / len(arr) * 100, 1) if arr else None}
    return {"symbol": symbol, "tiers": out,
            "note": "bounce = reversed ≥0.1% against approach within ~15 min of a touch (±0.04%)"}


# ── Anchored VWAP over recorded intraday spot (volume-proxied) ──────────────
def compute_anchored_vwap(symbol, day=None):
    """Index has no true tick volume; we proxy 'activity' by straddle premium
    turnover if present, else equal-weight (=> anchored average price). Bands are
    +/- 1 and 2 standard deviations of price around the running VWAP."""
    days = _replay_dates(symbol)
    if not days:
        return {"symbol": symbol, "series": [], "note": "No recorded days yet."}
    day = day or days[-1]
    snaps = _bt_load_day(symbol, day)
    pts = []
    cum_pv = cum_w = cum_pv2 = 0.0
    for s in snaps:
        p = s.get("underlying_value")
        if not p:
            continue
        w = s.get("straddle_premium") or 1.0     # proxy weight
        cum_pv += p * w; cum_w += w; cum_pv2 += p * p * w
        vwap = cum_pv / cum_w
        var = max(0.0, cum_pv2 / cum_w - vwap * vwap)
        sd = var ** 0.5
        pts.append({"t": _bt_hhmm(s.get("_replay_ts", 0)), "price": round(p, 1),
                    "vwap": round(vwap, 1), "sd": round(sd, 1)})
    last = pts[-1] if pts else None
    return {"symbol": symbol, "day": day, "series": pts,
            "current": last, "weighted": any(s.get("straddle_premium") for s in snaps)}

# ── Gap & opening-range statistics from the replay archive ──────────────────
def compute_gap_orb_stats(symbol):
    days = _replay_dates(symbol)
    rows = []
    prev_close = None
    for day in days:
        snaps = _bt_load_day(symbol, day)
        spots = [(s.get("_replay_ts", 0), s.get("underlying_value")) for s in snaps if s.get("underlying_value")]
        if len(spots) < 20:
            prev_close = spots[-1][1] if spots else prev_close
            continue
        day_open = spots[0][1]
        day_close = spots[-1][1]
        day_high = max(p for _, p in spots)
        day_low = min(p for _, p in spots)
        # opening range = first 15 minutes
        t0 = spots[0][0]
        orb = [p for t, p in spots if t - t0 <= 900]
        orb_hi, orb_lo = (max(orb), min(orb)) if orb else (day_open, day_open)
        # did price break the ORB high/low later, and hold to close?
        after = [p for t, p in spots if t - t0 > 900]
        broke_hi = any(p > orb_hi for p in after)
        broke_lo = any(p < orb_lo for p in after)
        held_hi = broke_hi and day_close > orb_hi
        held_lo = broke_lo and day_close < orb_lo
        gap = None
        gap_filled = None
        if prev_close:
            gap = day_open - prev_close
            # gap fill = price traded back through prev_close during the day
            if abs(gap) > 0.0005 * prev_close:
                gap_filled = (day_low <= prev_close <= day_high)
        rows.append({"date": day, "gap": round(gap, 1) if gap is not None else None,
                     "gap_pct": round(gap / prev_close * 100, 2) if gap and prev_close else None,
                     "gap_filled": gap_filled,
                     "orb_hi": round(orb_hi, 1), "orb_lo": round(orb_lo, 1),
                     "orb_range": round(orb_hi - orb_lo, 1),
                     "broke_hi": broke_hi, "broke_lo": broke_lo,
                     "held_hi": held_hi, "held_lo": held_lo})
        prev_close = day_close
    valid = [r for r in rows if r["gap"] is not None]
    gaps = [r for r in valid if r["gap_pct"] is not None and abs(r["gap_pct"]) > 0.05]
    orb_breaks = [r for r in rows if r["broke_hi"] or r["broke_lo"]]
    orb_holds = [r for r in rows if r["held_hi"] or r["held_lo"]]
    summary = {
        "n_days": len(rows),
        "gap_days": len(gaps),
        "gap_fill_rate": round(sum(1 for r in gaps if r["gap_filled"]) / len(gaps) * 100, 1) if gaps else None,
        "orb_break_rate": round(len(orb_breaks) / len(rows) * 100, 1) if rows else None,
        "orb_hold_rate": round(len(orb_holds) / len(orb_breaks) * 100, 1) if orb_breaks else None,
        "avg_orb_range": round(sum(r["orb_range"] for r in rows) / len(rows), 1) if rows else None,
    }
    return {"symbol": symbol, "days": rows[-15:], "summary": summary}

# ── Calendar-effect seasonality (day-of-week, turn-of-month) ────────────────
def compute_calendar_seasonality(symbol):
    import datetime as _dt
    from collections import defaultdict as _dd
    dow = _dd(list)      # 0=Mon .. 4=Fri -> daily % moves
    tom = _dd(list)      # 'turn' (last 2 / first 3 trading days) vs 'mid'
    regime = _dd(list)   # 'low_vix' / 'high_vix' -> daily % moves
    for day in _replay_dates(symbol):
        snaps = _bt_load_day(symbol, day)
        spots = [s.get("underlying_value") for s in snaps if s.get("underlying_value")]
        if len(spots) < 20:
            continue
        move = (spots[-1] - spots[0]) / spots[0] * 100
        vix_vals = [s.get("india_vix") for s in snaps if s.get("india_vix")]
        vix = sum(vix_vals) / len(vix_vals) if vix_vals else None
        try:
            d = _dt.datetime.strptime(day, "%Y-%m-%d")
        except ValueError:
            continue
        dow[d.weekday()].append(move)
        dom = d.day
        bucket = "turn" if (dom <= 3 or dom >= 27) else "mid"
        tom[bucket].append(move)
        if vix is not None:
            regime["high_vix" if vix >= 15 else "low_vix"].append(move)
    def stats(arr):
        if not arr:
            return None
        avg = sum(arr) / len(arr)
        up = sum(1 for x in arr if x > 0)
        return {"n": len(arr), "avg_move": round(avg, 3), "up_rate": round(up / len(arr) * 100, 1)}
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return {"symbol": symbol,
            "dow": [{"day": dow_names[k], **(stats(dow[k]) or {"n": 0})} for k in range(5)],
            "tom": {k: stats(v) for k, v in tom.items()},
            "regime": {k: stats(v) for k, v in regime.items()}}


# ── Confluence backtester: does a high-confluence zone actually predict a bounce? ──
def _snap_levels(s):
    """Reconstruct the confluence sources present in a replay snapshot.
    Returns list of (price, source_tier) where tier weights match the dashboard:
    positioning=3, crowd=2. (Geometric S9/planetary aren't stored, so this
    validates the DATA-BACKED confluence — the part that should carry signal.)"""
    out = []
    sup = s.get("support"); res = s.get("resistance")
    def strike_of(x):
        if isinstance(x, dict): return x.get("strike")
        return x
    if strike_of(sup): out.append((strike_of(sup), 3, "OC support"))
    if strike_of(res): out.append((strike_of(res), 3, "OC resistance"))
    if s.get("max_pain"): out.append((s["max_pain"], 3, "max pain"))
    # OI walls from strikes (heaviest CE / PE OI)
    strikes = s.get("strikes") or []
    if strikes:
        cw = max(strikes, key=lambda k: k.get("ce_oi", 0) or 0, default=None)
        pw = max(strikes, key=lambda k: k.get("pe_oi", 0) or 0, default=None)
        if cw: out.append((cw.get("strike"), 3, "call wall"))
        if pw: out.append((pw.get("strike"), 3, "put wall"))
    # crowd: round numbers near spot
    spot = s.get("underlying_value")
    if spot:
        for unit in (1000, 500):
            below = int(spot // unit) * unit
            out.append((below, 2, f"round {unit}"))
            out.append((below + unit, 2, f"round {unit}"))
    return [(p, w, lbl) for (p, w, lbl) in out if p]

def _cluster_zones(levels, tol_frac):
    """Cluster nearby levels; zone score = sum of weights."""
    if not levels: return []
    levels = sorted(levels, key=lambda x: x[0])
    zones = []
    for price, w, lbl in levels:
        if zones and abs(price - zones[-1]["center"]) / zones[-1]["center"] < tol_frac:
            z = zones[-1]
            z["members"].append((price, w, lbl)); z["score"] += w
            z["center"] = sum(p * ww for p, ww, _ in z["members"]) / sum(ww for _, ww, _ in z["members"])
        else:
            zones.append({"center": price, "members": [(price, w, lbl)], "score": w})
    return zones

CONFLUENCE_MIN_TOUCHES = 100


def compute_confluence_backtest(symbol, min_score=3):
    """For each recorded snapshot, build confluence zones, then measure: when
    spot came within 0.1%% of a zone, did it bounce (reverse >=0.15%% away) or
    break (continue >=0.15%% through) over the next ~15 samples? Bucketed by the
    zone's confluence score, so we can see whether MORE confluence => MORE bounce."""
    buckets = {}   # score -> {"touch":n, "bounce":n, "excursion":[...]}
    for day in _replay_dates(symbol):
        snaps = _bt_load_day(symbol, day)
        spots = [s.get("underlying_value") for s in snaps if s.get("underlying_value")]
        if len(spots) < 30:
            continue
        # build zones once per day from a mid-session snapshot (levels are stable intraday)
        mid = snaps[len(snaps) // 2]
        zones = _cluster_zones(_snap_levels(mid), 0.002)
        zones = [z for z in zones if z["score"] >= min_score]
        for z in zones:
            lvl = z["center"]; sc = min(z["score"], 12)
            seen = False
            for i in range(3, len(spots) - 16):
                p = spots[i]
                if abs(p - lvl) / lvl > 0.001:
                    continue
                approach = spots[i] - spots[i - 3]
                if abs(approach) < lvl * 0.0003:
                    continue
                if seen:
                    continue
                seen = True
                fut = spots[i + 1:i + 16]
                bounced = any((f - lvl) * (1 if approach < 0 else -1) > lvl * 0.0015 for f in fut)
                broke = any((f - lvl) * (1 if approach > 0 else -1) > lvl * 0.0015 for f in fut)
                exc = max(abs(f - lvl) for f in fut) if fut else 0
                b = buckets.setdefault(sc, {"touch": 0, "bounce": 0, "break": 0, "exc": []})
                b["touch"] += 1
                if bounced and not broke: b["bounce"] += 1
                elif broke: b["break"] += 1
                b["exc"].append(exc)
    rows = []
    for sc in sorted(buckets):
        b = buckets[sc]
        n = b["touch"]
        rows.append({"score": sc, "touches": n,
                     "bounce_rate": round(b["bounce"] / n * 100, 1) if n else None,
                     "break_rate": round(b["break"] / n * 100, 1) if n else None,
                     "avg_excursion": round(sum(b["exc"]) / len(b["exc"]), 1) if b["exc"] else None})
    total = sum(r["touches"] for r in rows)
    # headline: does bounce rate rise with score? (correlation sign)
    scored = [(r["score"], r["bounce_rate"]) for r in rows if r["bounce_rate"] is not None and r["touches"] >= 3]
    trend = None
    # a slope through five buckets of 2-12 touches is noise: 27 touches read "rising, the weighting is earning its keep"
    if len(scored) >= 2 and total >= CONFLUENCE_MIN_TOUCHES:
        xs = [x for x, _ in scored]; ys = [y for _, y in scored]
        mx = sum(xs) / len(xs); my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in scored)
        den = sum((x - mx) ** 2 for x in xs) or 1
        slope = num / den
        trend = "rising" if slope > 1 else "flat" if abs(slope) <= 1 else "falling"
    return {"symbol": symbol, "min_score": min_score, "buckets": rows,
            "total_touches": total, "trend": trend,
            "note": "bounce = reversed ≥0.15% against approach within ~15 samples of a touch (±0.1%); validates data-backed confluence only (geometric sources not stored in replay)"}

# ── Alert outcome journal: what did price do after each fired alert? ──
_ALERT_LOG = _os.path.join(_REPLAY_DIR, "_alert_journal.jsonl")
def log_alert_outcome(payload):
    try:
        _os.makedirs(_REPLAY_DIR, exist_ok=True)
        payload["_ts"] = int(time.time())
        with open(_ALERT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, separators=(",", ":")) + "\n")
        return True
    except Exception as e:
        print(f"[!] alert-journal write failed: {e}")
        return False

def _alert_clean(e):
    """An outcome as it should have been scored: None for an impossible one (a move over 3% of spot in 20 minutes:
    the page had switched index before the outcome was read, fixed 2026-12-13), and favorable = None (flat) for a
    move under 0.04% of spot, the same dead band the page now applies."""
    o, sp = e.get("outcome_pts"), e.get("entry_spot") or 0
    if o is None or not sp:
        return e
    if abs(o) > 0.03 * sp:
        return None
    if e.get("polarity") not in ("r", "s") and e.get("favorable") is not None:
        e = dict(e, favorable=None)          # VWAP, pivot, POC: no direction implied, so any move counted as a win
    if abs(o) < 0.0004 * sp and e.get("favorable") is not None:
        e = dict(e, favorable=None)
    return e


def compute_alert_journal(symbol):
    if not _os.path.exists(_ALERT_LOG):
        return {"symbol": symbol, "entries": [], "summary": {}}
    entries = []
    with open(_ALERT_LOG, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
                if e.get("symbol", "").upper() == symbol.upper():
                    entries.append(e)
            except Exception:
                pass
    entries = [_alert_clean(e) for e in entries]
    entries = [e for e in entries if e is not None]
    resolved = [e for e in entries if e.get("outcome_pts") is not None]
    decided = [e for e in resolved if e.get("favorable") is not None]
    favorable = sum(1 for e in decided if e.get("favorable"))
    summary = {
        "total": len(entries), "resolved": len(resolved), "decided": len(decided), "flat": len(resolved) - len(decided),
        "favorable_rate": round(favorable / len(decided) * 100, 1) if decided else None,
        "avg_move_pts": round(sum(abs(e["outcome_pts"]) for e in resolved) / len(resolved), 1) if resolved else None,
    }
    return {"symbol": symbol, "entries": entries[-40:], "summary": summary}


# ── Results / earnings calendar (NSE event calendar, cached 1h) ──────────────
_results_cal_cache = {"ts": 0.0, "data": None}

def _fetch_results_calendar(fetcher):
    now = time.time()
    if _results_cal_cache["data"] is not None and now - _results_cal_cache["ts"] < 3600:
        return _results_cal_cache["data"]
    try:
        from nse_options_strategy import API_HEADERS, NSE_OC_PAGE
        h = dict(API_HEADERS)
        h["Referer"] = NSE_OC_PAGE
        r = fetcher.session.get("https://www.nseindia.com/api/event-calendar", headers=h, timeout=10)
        if r.status_code != 200:
            raise NSEFetchError(f"event-calendar HTTP {r.status_code}")
        raw = r.json()
        events = []
        for e in (raw if isinstance(raw, list) else raw.get("data", [])):
            purpose = (e.get("purpose") or e.get("bm_purpose") or "")
            if "result" not in purpose.lower():
                continue
            events.append({"symbol": e.get("symbol"), "company": e.get("company") or e.get("sm_name"),
                           "date": e.get("date") or e.get("bm_date"), "purpose": purpose})
        events = events[:60]
        _results_cal_cache.update(ts=now, data=events)
        return events
    except Exception as e:  # noqa: BLE001
        print(f"[!] Results calendar fetch failed (non-fatal): {e}")
        return _results_cal_cache["data"] or []


_oi_timeline: dict = {}      # sym -> {times, ce:{k:[..]}, pe:{k:[..]}, _prev:{k:(ce,pe)}, _last_ts}
# separate from _oi_timeline above: sym -> {strike: [(ts, ce_oi, pe_oi), ...]}
# used only for the rolling 15m/60m OI deltas attached to adapter responses
_oi_rollup_hist: dict = {}
_OI_TIMELINE_INTERVAL = 180  # 3 minutes
_OI_TIMELINE_MAX_COLS = 130  # ~6.5h of samples

def _record_oi_timeline(symbol: str, strikes: list) -> None:
    now = time.time()
    sym = symbol.upper()
    tl = _oi_timeline.setdefault(sym, {"times": [], "ce": {}, "pe": {}, "_prev": {}, "_last_ts": 0.0})
    if (now - tl["_last_ts"]) < _OI_TIMELINE_INTERVAL:
        return
    tl["_last_ts"] = now
    tl["times"].append(time.strftime("%H:%M", time.localtime(now)))
    n = len(tl["times"])
    for s in strikes:
        k = s.strike
        ce_oi, pe_oi = (s.ce_oi or 0), (s.pe_oi or 0)
        prev_ce, prev_pe = tl["_prev"].get(k, (ce_oi, pe_oi))   # first sample = 0 delta
        tl["ce"].setdefault(k, [0] * (n - 1)).append(ce_oi - prev_ce)
        tl["pe"].setdefault(k, [0] * (n - 1)).append(pe_oi - prev_pe)
        tl["_prev"][k] = (ce_oi, pe_oi)
    # pad strikes missing from this sample, then trim width
    for d in (tl["ce"], tl["pe"]):
        for k in d:
            if len(d[k]) < n:
                d[k].append(0)
    if n > _OI_TIMELINE_MAX_COLS:
        drop = n - _OI_TIMELINE_MAX_COLS
        tl["times"] = tl["times"][drop:]
        for d in (tl["ce"], tl["pe"]):
            for k in d:
                d[k] = d[k][drop:]

# ── Strike LTP history (mini price charts per builder leg) ──────────────────
# 1-min LTP samples for every strike, piggybacked on chain fetches. Memory-
# bounded: ~100 strikes × 2 sides × 390 samples of (ts,ltp) per symbol.
_ltp_history: dict = {}      # sym -> {"CE": {strike: [(ts, ltp), ...]}, "PE": {...}, "_last_ts": 0}
_LTP_INTERVAL = 60           # 1 minute
_LTP_MAX_SAMPLES = 400

def _record_ltp_history(symbol: str, strikes: list) -> None:
    now = time.time()
    sym = symbol.upper()
    st = _ltp_history.setdefault(sym, {"CE": {}, "PE": {}, "_last_ts": 0.0})
    if (now - st["_last_ts"]) < _LTP_INTERVAL:
        return
    st["_last_ts"] = now
    for s in strikes:
        for side, ltp in (("CE", s.ce_ltp), ("PE", s.pe_ltp)):
            if not ltp:
                continue
            arr = st[side].setdefault(s.strike, [])
            arr.append((int(now), round(float(ltp), 2)))
            if len(arr) > _LTP_MAX_SAMPLES:
                arr.pop(0)

def _ltp_history_series(symbol: str, strike: float, side: str) -> dict:
    st = _ltp_history.get(symbol.upper(), {})
    arr = st.get(side.upper(), {}).get(strike) or st.get(side.upper(), {}).get(int(strike)) or []
    return {"symbol": symbol, "strike": strike, "side": side.upper(),
            "points": [{"t": t, "ltp": v} for t, v in arr]}


def _oi_timeline_grid(symbol: str) -> dict:
    """Shape the timeline for the dashboard heatmap: rows=strikes, cols=times."""
    tl = _oi_timeline.get(symbol.upper())
    if not tl or not tl["times"]:
        return {"symbol": symbol, "strikes": [], "times": [], "ce": [], "pe": []}
    strikes = sorted(set(tl["ce"]) | set(tl["pe"]))
    n = len(tl["times"])
    def grid(d):
        return [(d.get(k, []) + [0] * n)[:n] for k in strikes]
    return {"symbol": symbol, "strikes": strikes, "times": tl["times"],
            "ce": grid(tl["ce"]), "pe": grid(tl["pe"])}


# ── FII/DII cache ────────────────────────────────────────────────────────────
_fii_dii_cache: dict = {"data": None, "ts": 0.0}
_FII_DII_TTL = 300   # 5 minutes

# ── GIFT Nifty ───────────────────────────────────────────────────────────────
_gift_nifty_cache: dict = {"data": None, "ts": 0.0}
_GIFT_NIFTY_TTL = 60   # 1 minute

def _fetch_gift_nifty() -> dict:
    global _gift_nifty_cache
    now = time.time()
    if _gift_nifty_cache["data"] and (now - _gift_nifty_cache["ts"]) < _GIFT_NIFTY_TTL:
        return _gift_nifty_cache["data"]
    fetcher = _shared_fetcher
    if not fetcher:
        return {"error": "Session not warmed"}
    urls = [
        "https://www.nseindia.com/api/gift-nifty",
        "https://www.nseindia.com/api/getGIFTNifty",
    ]
    for url in urls:
        try:
            r = fetcher.session.get(url,
                headers={"Accept": "application/json, */*",
                         "Referer": "https://www.nseindia.com/"},
                timeout=8)
            if r.status_code != 200:
                continue
            raw = r.json()
            # Normalise various response shapes NSE might use
            if isinstance(raw, dict):
                price  = (raw.get("last") or raw.get("lastPrice") or
                          raw.get("close") or raw.get("value"))
                chg    = (raw.get("change") or raw.get("pChange") or 0)
                chgPct = raw.get("pChange") or raw.get("percentChange") or 0
            elif isinstance(raw, list) and raw:
                item   = raw[0]
                price  = item.get("last") or item.get("lastPrice")
                chg    = item.get("change") or 0
                chgPct = item.get("pChange") or 0
            else:
                continue
            if price:
                data = {"price": float(price), "change": float(chg),
                        "pChange": float(chgPct), "as_of": time.strftime("%H:%M")}
                _gift_nifty_cache = {"data": data, "ts": now}
                return data
        except Exception:
            continue
    stale = _gift_nifty_cache.get("data")
    return stale or {"error": "GIFT Nifty unavailable from NSE"}

# ── Multi-index spot cache (for relative strength) ───────────────────────────
_index_spot_cache: dict[str, float] = {}   # sym → latest spot

# ── Bhavcopy disk cache ──────────────────────────────────────────────────────
# NSE's archive CSVs are immutable once published, so caching them to disk
# is safe indefinitely — we never need to re-download a past date's file.
from pathlib import Path as _Path
_BHAVCOPY_DIR = _Path(__file__).parent / "nse_data_cache" / "bhavcopy"
_BHAVCOPY_DIR.mkdir(parents=True, exist_ok=True)

_BHAV_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/120.0.0.0 Safari/537.36"),
    "Accept": "text/csv,*/*",
}

def _bhavcopy_for_date(target_date, fetcher_session) -> str | None:
    """Return bhavcopy CSV text for target_date from cache, or fetch + cache it."""
    from datetime import date as _d
    ddmmyyyy = target_date.strftime("%d%m%Y")
    cache_file = _BHAVCOPY_DIR / f"{ddmmyyyy}.csv"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")
    url = (f"https://archives.nseindia.com/content/indices/"
           f"ind_close_all_{ddmmyyyy}.csv")
    try:
        r = fetcher_session.get(url, headers=_BHAV_HEADERS, timeout=10)
        if r.status_code == 200 and r.text.strip():
            cache_file.write_text(r.text, encoding="utf-8")
            return r.text
    except Exception:
        pass
    return None

def _parse_bhavcopy_row(csv_text: str, name_aliases: list[str]) -> dict | None:
    """Extract O/H/L/C for one index from a bhavcopy CSV text blob."""
    reader = _csv_mod.DictReader(_io_mod.StringIO(csv_text))
    for row in reader:
        row_name = (row.get("Index Name") or "").strip().upper()
        if any(row_name == a.upper() for a in name_aliases):
            def _bv(*keys):
                for k in keys:
                    v = row.get(k, "")
                    if v:
                        try:
                            return float(str(v).replace(",", "").strip())
                        except ValueError:
                            continue
                return 0.0
            O = _bv("Open Index Value", "Open")
            H = _bv("High Index Value", "High")
            L = _bv("Low Index Value", "Low")
            C = _bv("Closing Index Value", "Close", "Close Index Value")
            if H > L > 0 and C > 0:
                return {"O": O or C, "H": H, "L": L, "C": C}
    return None


def _stream_equities() -> dict:
    """{symbol: quote row} of the F&O stocks the broker is already streaming; {} when the source has none."""
    if not _is_broker():
        return {}
    try:
        snap = getattr(_broker(), "equity_snapshot", None)
        rows = snap() if snap else {}
    except Exception:  # noqa: BLE001
        return {}
    return rows if len(rows) >= 10 else {}


def _strength_row(sym, d):
    """One name's strength score from {price, prevClose, high, low, open}; None without a price and a close."""
    ltp, prev, hi, lo, opn = (float(d.get(k) or 0) for k in ("price", "prevClose", "high", "low", "open"))
    if not ltp or not prev:
        return None
    pchg, rng = (ltp - prev) / prev * 100, hi - lo
    pos = ((ltp - lo) / rng) if rng > 0 else 0.5
    norm = (pchg / (rng / prev * 100)) if rng > 0 else 0
    score = pchg * 0.6 + (pos - 0.5) * 100 * 0.25 + max(-3.0, min(3.0, norm)) * 1.5
    return {"symbol": sym, "ltp": round(ltp, 2), "pchg": round(pchg, 2), "open": round(opn, 2), "high": round(hi, 2),
            "low": round(lo, 2), "prev": round(prev, 2), "range_pos": round(pos, 3), "score": round(score, 2)}


def fetch_live_stock(symbol: str, fetcher, headers) -> dict | None:
    """Fetch live OHLC + last price for ANY NSE equity via the warmed session —
    no caching, no local CSV. NSE's quote-equity endpoint returns intraday OHLC
    in priceInfo. Returns dict with price/O/H/L/C/prevClose or None on failure.

    This is 403 to a cold request but succeeds with a warmed session (the same
    session that fetches the option chain). Tries a couple of endpoints so it
    also covers non-F&O cash stocks.
    """
    sym = (symbol or "").strip().upper()
    if not sym or fetcher is None:
        return None
    sess = getattr(fetcher, "session", None)
    if sess is None:
        return None
    h = headers or {}

    # 1) quote-equity — richest: has priceInfo{lastPrice, open, intraDayHighLow,
    #    close, previousClose} plus weekHighLow.
    try:
        r = sess.get("https://www.nseindia.com/api/quote-equity",
                     params={"symbol": sym}, headers=h, timeout=12)
        if r.status_code == 200:
            j = r.json()
            pi = j.get("priceInfo") or {}
            idl = pi.get("intraDayHighLow") or {}
            last = float(pi.get("lastPrice") or 0)
            o = float(pi.get("open") or 0)
            hi = float(idl.get("max") or 0)
            lo = float(idl.get("min") or 0)
            prev = float(pi.get("previousClose") or 0)
            close_ = float(pi.get("close") or 0) or last
            if last > 0:
                # if intraday H/L missing (pre-open), fall back to last/prev band
                if hi <= 0:
                    hi = max(last, o, prev) or last
                if lo <= 0:
                    lo = min(x for x in (last, o, prev) if x > 0)
                chg = last - prev if prev > 0 else 0.0
                chg_pct = (chg / prev * 100) if prev > 0 else 0.0
                return {"symbol": sym, "price": round(last, 2),
                        "O": round(o or prev or last, 2), "H": round(hi, 2),
                        "L": round(lo, 2), "C": round(close_ or last, 2),
                        "prevClose": round(prev or close_ or last, 2),
                        "change": round(chg, 2), "pChange": round(chg_pct, 2),
                        "source": "nse-quote-equity", "live": True}
    except Exception as e:  # noqa: BLE001
        print(f"[i] quote-equity {sym} failed: {e}")

    # 2) fallback — equity trade-info sometimes succeeds when quote-equity is rate-limited
    try:
        r = sess.get("https://www.nseindia.com/api/quote-equity",
                     params={"symbol": sym, "section": "trade_info"}, headers=h, timeout=12)
        if r.status_code == 200:
            j = r.json()
            pi = (j.get("priceInfo") or {})
            last = float(pi.get("lastPrice") or 0)
            if last > 0:
                return {"symbol": sym, "price": round(last, 2),
                        "O": last, "H": last, "L": last, "C": last,
                        "prevClose": last, "source": "nse-trade-info", "live": True}
    except Exception:
        pass
    return None


def _get_india_vix(fetcher: NSESession) -> float | None:
    """Best-effort VIX fetch — returns None on failure rather than breaking
    the whole /api/chain response, since VIX is a nice-to-have overlay, not
    core to the dashboard."""
    now = time.time()
    if _vix_cache["value"] is not None and (now - _vix_cache["fetched_at"]) < VIX_CACHE_TTL_SECONDS:
        return _vix_cache["value"]
    try:
        vix = fetcher.get_india_vix()
        _vix_cache["value"] = vix
        _vix_cache["fetched_at"] = now
        return vix
    except NSEFetchError as e:
        print(f"[!] India VIX fetch failed (non-fatal, chain data unaffected): {e}")
        return _vix_cache["value"]  # serve last-known value if we have one, else None


# ── Futures price (basis / cost-of-carry) ────────────────────────────────────
# Nearest-month futures LTP via the quote-derivative API. Cached 30s per symbol;
# best-effort — returns (None, None) on any failure so /api/chain never breaks.
_futures_cache: dict = {}   # symbol -> (ts, (price, dte))
_FUTURES_TTL = 30.0

# symbol -> epoch until which NSE's intraday chart feed is not retried
_nse_chart_cooldown: dict = {}
_NSE_CHART_COOLDOWN_S = int(_os.environ.get("NSE_CHART_COOLDOWN_S", "300"))

_futures_src_logged: set = set()

def _futures_from_snapshot(snap):
    """(price, dte, extra) from futures rows in the chain payload, in the same
    shape _fetch_futures_price returns, so every consumer is unchanged.
    Returns (None, None, {}) when the payload carries no futures."""
    futs = list(getattr(snap, "futures", None) or [])
    sym = getattr(snap, "symbol", "?")
    if sym not in _futures_src_logged:
        _futures_src_logged.add(sym)
        print(f"[futures] {sym}: {len(futs)} contract(s) in the chain payload"
              + ("" if futs else " - falling back to quote-derivative"))
    if not futs:
        return None, None, {}
    from datetime import datetime as _dtf
    near = futs[0]
    nxt = futs[1] if len(futs) > 1 else None
    try:
        exp = _dtf.strptime(near["expiry"], "%d-%b-%Y").replace(hour=SESSION_END_MIN // 60, minute=SESSION_END_MIN % 60)
        dte = max(0.0, (exp - _dtf.now()).total_seconds() / 86400.0)
    except Exception:
        dte = None
    prev = near.get("prev_close") or None
    extra = {
        "oi": near.get("oi") or None,
        "oi_chg": near.get("oi_chg") or None,
        "volume": near.get("volume") or None,
        "prev_close": prev,
        "change_pct": ((near["price"] / prev - 1) * 100) if prev else None,
        "tbq": near.get("tbq") or None,
        "tsq": near.get("tsq") or None,
        "far_price": nxt.get("price") if nxt else None,
        "far_oi": (nxt.get("oi") or None) if nxt else None,
        "far_tbq": (nxt.get("tbq") or None) if nxt else None,
        "far_tsq": (nxt.get("tsq") or None) if nxt else None,
    }
    return near["price"], dte, extra


def _nse_depth_block(strikes, futures_extra) -> dict:
    """Book totals from the NSE chain, keyed "22300CE" like the broker path.

    Only legs NSE actually quoted are included: a strike with zero on both
    sides has no book, and an empty entry would read as a 0/0 ratio rather
    than as missing data.
    """
    out = {"index": None, "strikes": {}, "futures": {}}
    for sd in strikes or []:
        k = int(round(sd.strike))
        for p in ("ce", "pe"):
            tbq = float(getattr(sd, f"{p}_tbq", 0) or 0)
            tsq = float(getattr(sd, f"{p}_tsq", 0) or 0)
            if tbq or tsq:
                out["strikes"][f"{k}{p.upper()}"] = {"bids": [], "asks": [], "tbq": tbq, "tsq": tsq}
    fx = futures_extra or {}
    for leg, (b, a) in (("near", ("tbq", "tsq")), ("far", ("far_tbq", "far_tsq"))):
        tb, ts = fx.get(b), fx.get(a)
        if tb or ts:
            out["futures"][leg] = {"bids": [], "asks": [], "tbq": float(tb or 0), "tsq": float(ts or 0)}
    return out


def _fetch_futures_price(fetcher: NSESession, symbol: str):
    sym = symbol.upper()
    now = time.time()
    cached = _futures_cache.get(sym)
    if cached and (now - cached[0]) < _FUTURES_TTL:
        return cached[1]
    try:
        from nse_options_strategy import API_HEADERS, NSE_OC_PAGE
        from datetime import datetime as _dt
        h = dict(API_HEADERS)
        h["Referer"] = NSE_OC_PAGE
        url = f"https://www.nseindia.com/api/quote-derivative?symbol={sym}"
        r = fetcher.session.get(url, headers=h, timeout=10)
        if r.status_code != 200:
            raise NSEFetchError(f"quote-derivative HTTP {r.status_code}")
        data = r.json()
        futs = []
        for st in data.get("stocks", []):
            meta = st.get("metadata", {})
            if "Future" not in meta.get("instrumentType", ""):
                continue
            try:
                exp = _dt.strptime(meta.get("expiryDate", ""), "%d-%b-%Y")
            except ValueError:
                continue
            price = meta.get("lastPrice")
            if not price:
                continue
            # Open interest and volume matter more than price for signals:
            # futures OI paired with price direction gives the four-way read
            # (long buildup / short buildup / covering / unwinding) on a
            # SINGLE instrument, which is cleaner than inferring it across
            # sixty option strikes where flow is fragmented.
            mkt = st.get("marketDeptOrderBook", {}) or {}
            tinfo = mkt.get("tradeInfo", {}) or {}
            def _f(*keys):
                # mkt included so the book TOTALS are found: NSE puts
                # totalBuyQuantity / totalSellQuantity on marketDeptOrderBook
                for src in (tinfo, meta, st, mkt):
                    for k in keys:
                        v = src.get(k)
                        if v not in (None, "", "-"):
                            try:
                                return float(str(v).replace(",", ""))
                            except Exception:
                                pass
                return None
            futs.append((exp, float(price), {
                "oi": _f("openInterest", "opnInterest"),
                "oi_chg": _f("changeinOpenInterest", "changeInOpenInterest"),
                "volume": _f("tradedVolume", "totalTradedVolume", "vmap"),
                "prev_close": _f("previousClose", "prevClose", "closePrice"),
                "change_pct": _f("pChange", "percentChange"),
                "tbq": _f("totalBuyQuantity", "totBuyQuan", "totalBuyQty"),
                "tsq": _f("totalSellQuantity", "totSellQuan", "totalSellQty"),
            }))
        if not futs:
            raise NSEFetchError("no futures rows in quote-derivative payload")
        futs.sort(key=lambda x: x[0])
        exp, price, extra = futs[0]
        dte = max(0.0, (exp - _dt.now()).total_seconds() / 86400.0)  # fractional
        # next-month, for the rollover read
        nxt = futs[1] if len(futs) > 1 else None
        extra = dict(extra or {})
        extra["far_price"] = nxt[1] if nxt else None
        extra["far_oi"] = (nxt[2] or {}).get("oi") if nxt else None
        extra["far_tbq"] = (nxt[2] or {}).get("tbq") if nxt else None
        extra["far_tsq"] = (nxt[2] or {}).get("tsq") if nxt else None
        result = (price, dte, extra)
        _futures_cache[sym] = (now, result)
        return result
    except Exception as e:  # noqa: BLE001 — strictly best-effort
        print(f"[!] Futures price fetch failed (non-fatal): {e}")
        return cached[1] if cached else (None, None, {})


def _update_session_ohlc(symbol: str, spot: float) -> None:
    today = time.strftime("%Y-%m-%d")
    sym = symbol.upper()
    entry = _session_ohlc.get(sym)
    if entry is None or entry.get("date") != today:
        _session_ohlc[sym] = {"date": today, "open": spot, "high": spot, "low": spot, "close": spot, "prev_close": None}
    else:
        entry["high"] = max(entry["high"], spot)
        entry["low"] = min(entry["low"], spot)
        entry["close"] = spot


def _compute_iv_rank(symbol: str, current_iv: float) -> dict | None:
    """Compute IV Rank (IVR) from the collected history.
    IVR = (current_IV - period_low) / (period_high - period_low) × 100
    Returns None if < 5 days of data (too few to be meaningful)."""
    try:
        records = nse_history_store.read_history(symbol, days=30)
        ivs = [r["atm_iv"] for r in records if r.get("atm_iv") and r["atm_iv"] > 0]
        if len(ivs) < 5:
            # The history store's writes are a no-op, so this never filled and
            # IV rank was blank on every feed. The replay archive holds a
            # snapshot a minute for every session recorded - read from that.
            return _iv_rank_from_replay(symbol, current_iv)
        lo, hi = min(ivs), max(ivs)
        rank = round((current_iv - lo) / (hi - lo) * 100, 1) if hi > lo else 50.0
        return {
            "rank_pct": rank,
            "period_days": len(set(r["t"] // 86400 for r in records)),
            "low": round(lo, 2),
            "high": round(hi, 2),
            "current": round(current_iv, 2),
        }
    except Exception as e:  # noqa: BLE001
        return None


def _enrich_strikes_with_oi_delta(symbol: str, strikes: list) -> list[dict]:
    """Serialise strikes and add 15-minute OI momentum fields.

    ce_oi_chg / pe_oi_chg come directly from NSE's changeinOpenInterest
    (change vs previous day's closing OI) and are already in StrikeData.
    We add:
      ce_oi_15m / pe_oi_15m = change in the last 15 minutes (periodic snapshots)
    """
    deltas_15m = _get_15m_oi_delta(symbol, strikes)
    _record_oi_snapshot(symbol, strikes)
    _record_oi_timeline(symbol, strikes)   # 3-min heatmap feed (no extra NSE calls)
    _record_ltp_history(symbol, strikes)   # 1-min LTP series for leg sparklines
    _record_replay_snapshot(symbol)        # marks that a snapshot is due (written post-build)
    result = []
    for s in strikes:
        d = asdict(s)
        ce_15m, pe_15m = deltas_15m.get(s.strike, (0, 0))
        d["ce_oi_15m"] = ce_15m
        d["pe_oi_15m"] = pe_15m
        result.append(d)
    return result


def _build_response(symbol: str, expiry: str | None, band: int) -> dict:
    """Fetch (or reuse a cached) chain, run the full analysis pipeline, and
    shape everything into a single JSON-serializable dict for the frontend."""
    global _last_fetch_time

    now = time.time()
    cache_key = symbol
    cached = _cache.get(cache_key)
    fetcher = NSESession()  # cheap to construct — no I/O until a method is actually called
    raw = None
    if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
        raw = cached[1]
    else:
        wait = MIN_SECONDS_BETWEEN_FETCHES - (now - _last_fetch_time)
        if wait > 0:
            time.sleep(wait)
        raw = fetcher.get_option_chain(symbol)
        _last_fetch_time = time.time()
        _cache[cache_key] = (_last_fetch_time, raw)
        # Save the warmed session so other endpoints (movers, etc.) can reuse
        # it without paying the 2-second cold-start cost again
        global _shared_fetcher, _shared_fetcher_ts
        _shared_fetcher = fetcher
        _shared_fetcher_ts = time.time()

    snap = parse_chain(raw, symbol, expiry)
    # Feed spot price into the movers tracker + session OHLC for pivot calculations
    try:
        nse_fno_movers.record_spot_price(symbol, snap.underlying_value)
    except Exception:  # noqa: BLE001
        pass
    _update_session_ohlc(symbol, snap.underlying_value)
    _index_spot_cache[symbol] = snap.underlying_value   # for relative strength
    strike_gap = infer_strike_gap(snap)
    atm = find_atm_strike(snap)
    support, resistance, nearby = support_resistance(snap, atm, band, strike_gap)
    pcr = compute_pcr(snap)
    payout_distribution = compute_payout_distribution(snap)
    max_pain = min(payout_distribution, key=lambda d: d[1])[0]
    flags = classify_buildups(nearby, atm)
    skew_note = iv_skew_read(nearby, atm)
    dte = days_to_expiry(snap.expiry)
    sentiment, ideas = generate_strategies(
        snap, atm, support, resistance, pcr, max_pain, flags, skew_note, dte
    )

    # ATM implied vol — representative volatility used as the terminal-price
    # distribution's sigma for every strategy's POP calculation.
    atm_strike_data = min(snap.strikes, key=lambda s: abs(s.strike - atm))
    atm_iv = (atm_strike_data.ce_iv + atm_strike_data.pe_iv) / 2.0 or 13.0

    # The raw payload already contains ALL expiries in one go (that's why we
    # cache per-symbol, not per-expiry) — so parsing several of them costs no
    # extra NSE call, just additional parse_chain passes over data already in
    # memory. We expose all of these to the frontend so the Strategy Builder
    # can let you pick ANY week for ANY leg (not just an auto-picked "next"
    # expiry), and reuse the same data for the pre-built calendar/diagonal
    # strategy templates below.
    MAX_EXPIRIES_EXPOSED = 8
    expiries_data: dict[str, dict] = {}
    for exp in snap.all_expiries[:MAX_EXPIRIES_EXPOSED]:
        try:
            exp_snap = snap if exp == snap.expiry else parse_chain(raw, symbol, exp)
            expiries_data[exp] = {
                "dte": round(_dte_fractional(exp), 4),
            "dte_days": days_to_expiry(exp),
            "dte_trading": round(_trading_dte(_dte_fractional(exp)), 4),
        "strikes": [asdict(s) for s in exp_snap.strikes],
            }
        except NSEFetchError:
            continue  # an individual expiry failing to parse shouldn't break the whole response

    far_strikes, dte_far, far_expiry = None, None, None
    far_expiry_candidates = [e for e in snap.all_expiries if e != snap.expiry]
    if far_expiry_candidates:
        far_expiry = far_expiry_candidates[0]
        if far_expiry in expiries_data:
            far_strikes_raw = expiries_data[far_expiry]["strikes"]
            dte_far = expiries_data[far_expiry]["dte"]
            # build_strategy_list wants StrikeData objects, not dicts — reparse cheaply
            far_snap = parse_chain(raw, symbol, far_expiry)
            far_strikes = far_snap.strikes

    # Dynamic lot size from NSE's own published list — works for both
    # indices (overrides the hardcoded fallback if NSE's number differs)
    # and any F&O stock (which isn't in the hardcoded dict at all). Patch
    # it into the strategy engine's LOT_SIZES too, since build_strategy_list
    # reads from there internally for every margin/funds calculation.
    lot_size = nse_lot_sizes.get_lot_size(symbol, fallback=LOT_SIZES.get(symbol, 50))
    LOT_SIZES[symbol] = lot_size

    strategy_list = build_strategy_list(
        symbol=symbol,
        near_strikes=snap.strikes,   # full chain, not band-limited — strategy legs can reach further OTM than the display band
        atm=atm,
        strike_gap=strike_gap,
        spot=snap.underlying_value,
        dte_near=dte,
        atm_iv=atm_iv,
        far_strikes=far_strikes,
        dte_far=dte_far,
    )

    india_vix = _get_india_vix(fetcher)

    # ATM straddle premium — tracked over time for the straddle chart
    atm_row = next((s for s in snap.strikes if abs(s.strike - atm) < 1e-6), None)
    straddle_premium = round((atm_row.ce_ltp + atm_row.pe_ltp), 1) if atm_row else None

    # IV Rank from collected history (meaningful after ≥5 days of data)
    iv_rank = _compute_iv_rank(symbol, round(atm_iv, 2))

    # Nearest-month futures — basis / cost-of-carry card (best-effort, cached 30s)
    # From the chain payload first: NSE includes the futures in the same
    # response, so this costs no extra request. The old quote-derivative route
    # now 404s on every call, so it is only tried if the payload ever stops
    # carrying futures.
    futures_price, futures_dte, futures_extra = _futures_from_snapshot(snap)
    if futures_price is None:
        futures_price, futures_dte, futures_extra = _fetch_futures_price(fetcher, symbol)

    response = {
        "symbol": snap.symbol,
        "expiry": snap.expiry,
        "all_expiries": snap.all_expiries,
        "underlying_value": snap.underlying_value,
        "timestamp": snap.timestamp,
        "dte": dte,
        "dte_far": dte_far,
        "far_expiry": far_expiry,
        "atm": atm,
        "atm_iv": round(atm_iv, 2),
        "atm_iv_rank": iv_rank,
        "iv_rank": iv_rank["rank_pct"] if iv_rank else None,   # flat field for the IV Rank stat card
        "futures_price": futures_price,
        "futures_dte": futures_dte,
        # Futures OI is the cleanest positioning read available: paired with
        # price direction it gives the four-way classification on a SINGLE
        # instrument, rather than inferring it across sixty option strikes
        # where the flow is fragmented and partly hedging.
        "futures_oi": (futures_extra or {}).get("oi"),
        "futures_oi_chg": (futures_extra or {}).get("oi_chg"),
        "futures_volume": (futures_extra or {}).get("volume"),
        "futures_prev_close": (futures_extra or {}).get("prev_close"),
        "futures_far_price": (futures_extra or {}).get("far_price"),
        "futures_far_oi": (futures_extra or {}).get("far_oi"),
        "straddle_premium": straddle_premium,
        "strike_gap": strike_gap,
        "lot_size": lot_size,
        "pcr": pcr,
        "max_pain": max_pain,
        "payout_distribution": payout_distribution,
        "support": asdict(support),
        "resistance": asdict(resistance),
        "sentiment": sentiment,
        "skew_note": skew_note,
        "ideas": [asdict(i) for i in ideas],
        "flags": flags,
        "strikes": _enrich_strikes_with_oi_delta(symbol, snap.strikes),
        # Same shape as the broker adapter's depth block, so the bid/offer
        # panel reads either source with no special-casing. NSE gives totals
        # rather than a five-level ladder, which is exactly what that panel
        # aggregates to anyway - so nothing it computes is lost.
        "depth": _nse_depth_block(snap.strikes, futures_extra),
        "expiries_data": expiries_data,
        "strategies": [asdict(s) for s in strategy_list],
        "india_vix": india_vix,
        "session_ohlc": _session_ohlc.get(symbol.upper(), {}),
        "symbol": symbol,
    }

    snapshot = {
        "spot": snap.underlying_value, "pcr": pcr, "atm_iv": round(atm_iv, 2),
        "max_pain": max_pain, "support": support.strike, "resistance": resistance.strike,
        "india_vix": india_vix, "straddle_premium": straddle_premium,
    }
    nse_history_store.append_snapshot(symbol, snapshot)
    try:
        nse_alerts.check_and_alert(symbol, snapshot)
    except Exception as e:
        print(f"[!] Alert check failed (non-fatal): {e}")

    return response


def gamma_flip(strikes, spot, T, total):
    """The spot at which the book's net gamma, repriced there, changes sign: below spot when the book is long gamma
    (total > 0), above it when short, so it can never contradict `total`. None without a crossing within 4%.
    Twin of _gammaFlip in nse_dashboard.html."""
    import math
    if not spot or not T or T <= 0 or not total:
        return None
    legs = []
    for s in strikes:
        for iv, q in ((s.get("ce_iv"), s.get("ce_oi") or 0), (s.get("pe_iv"), -(s.get("pe_oi") or 0))):
            v = (iv or 0) / 100.0
            if v > 0.01 and q and (s.get("strike") or 0) > 0:
                legs.append((s["strike"], v * math.sqrt(T), (0.07 + v * v / 2) * T, q))
    if not legs:
        return None

    def net(S):
        return sum(q * math.exp(-((math.log(S / K) + dr) / sd) ** 2 / 2) / sd for K, sd, dr, q in legs)
    way, want, prev = (-1, 1, spot) if total > 0 else (1, -1, spot)
    for k in range(1, 41):
        S = spot * (1 + way * k / 1000)
        if net(S) * want <= 0:
            a, b = prev, S
            for _ in range(20):
                m = (a + b) / 2
                if net(m) * want > 0:
                    a = m
                else:
                    b = m
            return (a + b) / 2
        prev = S
    return None


# ── paper trades past their expiry ───────────────────────────────────────────
_ARCHIVE_INDEX = {"NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank", "FINNIFTY": "Nifty Financial Services",
                  "MIDCPNIFTY": "Nifty Midcap Select"}
_daily_close_cache = {"key": None, "rows": {}}


def _official_close(symbol, day, root=None):
    """The index's official close on `day` (archive/index_daily.csv, NSE's own file), or None until it is archived."""
    import nse_archive
    root = root or _DATA_ROOT
    p = _os.path.join(root, "archive", "index_daily.csv")
    try:
        key = (p, _os.path.getmtime(p))
    except OSError:
        return None
    if _daily_close_cache["key"] != key:
        _daily_close_cache.update(rows=nse_archive.read_daily(root), key=key)
    r = _daily_close_cache["rows"].get((day, _ARCHIVE_INDEX.get(symbol.upper())))
    return r[3] if r else None


def _leg_expiry(leg):
    from datetime import datetime as _d
    for f in ("%d-%b-%Y", "%Y-%m-%d"):
        try:
            return _d.strptime(str(leg.get("expiry") or ""), f).date()
        except ValueError:
            pass
    return None


def _leg_settlement(symbol, leg, now=None, root=None):
    """(expired, value): the leg's cash value at its expiry's official close; value None while that close is not in
    the archive. An expired leg used to be priced from whatever chain the server had, so a trade that expired on
    8 Dec still moved the Desk's Day P&L on the 13th."""
    exp = _leg_expiry(leg)
    g = time.gmtime((now or time.time()) + 19800)
    if exp is None or (g.tm_year, g.tm_mon, g.tm_mday, g.tm_hour * 60 + g.tm_min) < (exp.year, exp.month, exp.day, SESSION_END_MIN):
        return False, None
    c = _official_close(symbol, exp, root)
    if c is None:
        return True, None
    if leg.get("instrument_type") == "FUTURES":
        return True, c
    k = float(leg["strike"])
    return True, max(0.0, c - k if leg.get("option_type") == "CE" else k - c)


def settle_expired_paper_trades(now=None, root=None):
    """Close every open paper trade whose legs have all expired, at their cash settlement value less the entry charges
    and the exercise STT on bought legs that finish in the money. Dated to the last expiry, so it is not counted as
    today's P&L. A trade whose closing price is not archived yet stays open. -> ids settled."""
    import calendar
    trades, done = nse_paper_trades.load_trades(), []
    for t in trades:
        if t.get("status") != "open" or not t.get("legs"):
            continue
        vals = [_leg_settlement(t["symbol"], leg, now, root) for leg in t["legs"]]
        if not all(x and v is not None for x, v in vals):
            continue
        gross = 0.0
        for leg, (_x, v) in zip(t["legs"], vals):
            units = leg["qty_lots"] * t["lot_size"]
            gross += (1 if leg["action"] == "BUY" else -1) * (v - (leg.get("premium") or 0)) * units
        costs = round(_compute_brokerage_cost(t["legs"], t["lot_size"])
                      + _paper_exit_cost(t["legs"], t["lot_size"], [(v, True) for _x, v in vals]), 2)
        last = max(_leg_expiry(leg) for leg in t["legs"])
        t.update(status="closed", exit_reason="expired", exit_pnl=round(gross - costs, 2), brokerage_deducted=costs,
                 closed_at=calendar.timegm((last.year, last.month, last.day, 0, 0, 0)) + SESSION_END_MIN * 60 - 19800)
        done.append(t["id"])
    if done:
        nse_paper_trades.save_trades(trades)
        print(f"[paper] settled at expiry: {', '.join(done)}")
    return done


def _compute_brokerage_cost(legs: list[dict], lot_size: int) -> float:
    """Charges (rupees) for opening these legs at their premiums, at the rates of
    nse_trade.CHARGES: the one table the Scalping tab, the wizard and the paper
    trades share. Futures legs count for brokerage only."""
    from nse_trade import est_charges
    buy = sell = 0.0
    for leg in legs:
        if not leg.get("premium") or leg.get("instrument_type") == "FUTURES":
            continue
        tv = leg["premium"] * leg.get("qty_lots", 1) * lot_size
        if leg.get("action") == "BUY":
            buy += tv
        else:
            sell += tv
    return round(est_charges(buy, sell, len(legs)), 2)


def _paper_exit_cost(legs: list[dict], lot_size: int, marks: list) -> float:
    """Charges (rupees) for getting out. `marks` is (price, settled) per leg. A leg
    still trading is closed by an order on the other side at that price, so what was
    bought is sold and pays STT; a leg settled at expiry has no order, only the
    exercise STT on a bought option that finished in the money."""
    from nse_trade import CHARGES
    flip, stt = [], 0.0
    for leg, (px, settled) in zip(legs, marks):
        if not settled:
            flip.append({**leg, "action": "SELL" if leg["action"] == "BUY" else "BUY", "premium": px})
        elif leg["action"] == "BUY" and leg.get("instrument_type") != "FUTURES":
            stt += px * leg.get("qty_lots", 1) * lot_size * CHARGES["stt_sell"]
    return round((_compute_brokerage_cost(flip, lot_size) if flip else 0.0) + stt, 2)


def _compute_open_trade_pnl(trade: dict, marks: list | None = None) -> float | None:
    """Looks up each leg's CURRENT live premium (reusing the same fetch/cache
    path as /api/chain — no extra NSE hits if that symbol's already been
    polled recently) and returns the trade's live P&L. Returns None if any
    leg's expiry is no longer in the live chain (most likely it's expired
    since the trade was opened) — the dashboard shows that as 'needs manual
    close' rather than guessing at a settlement value. `marks`, if given, is
    filled with (price, settled) per leg, what _paper_exit_cost needs."""
    marks = [] if marks is None else marks
    # On a broker feed, price the legs from the chain the dashboards are
    # already polling (shared cache, up to a minute old) rather than scraping
    # NSE - which under Fyers was a second, slower, often-blocked source, and
    # the P&L it produced disagreed with the prices on screen.
    if RUN_DATA_SOURCE in ("fyers", "zerodha", "arrow"):
        try:
            total = 0.0
            for leg in trade["legs"]:
                gone, val = _leg_settlement(trade["symbol"], leg)
                if gone:
                    if val is None:
                        return None            # expired, official close not archived yet
                    total += (1 if leg["action"] == "BUY" else -1) * (val - leg["premium"]) * leg["qty_lots"]
                    marks.append((val, True))
                    continue
                d, _m = _cached_chain(trade["symbol"], leg.get("expiry"), 12, client="paper", max_age=60)
                if not d or not d.get("strikes"):
                    raise RuntimeError("no chain")
                if leg.get("instrument_type") == "FUTURES":
                    cur = d.get("futures_price") or d.get("underlying_value")
                else:
                    # the leg's own strike or nothing: the nearest one on show is another contract
                    row = next((r for r in d["strikes"] if float(r["strike"]) == float(leg["strike"])), None)
                    if row:
                        cur = row.get("ce_ltp" if leg["option_type"] == "CE" else "pe_ltp")
                    else:
                        one = getattr(_broker(), "option_ltp", None)
                        cur = one(trade["symbol"], leg.get("expiry"), leg["strike"], leg["option_type"]) if one else None
                if not cur:
                    raise RuntimeError("no price")
                sign = 1 if leg["action"] == "BUY" else -1
                total += sign * (float(cur) - leg["premium"]) * leg["qty_lots"]
                marks.append((float(cur), False))
            return round(total * trade["lot_size"], 2)
        except Exception:
            marks.clear()              # fall through to the NSE path below
    try:
        now = time.time()
        cached = _cache.get(trade["symbol"])
        if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
            raw = cached[1]
        else:
            fetcher = NSESession()
            raw = fetcher.get_option_chain(trade["symbol"])
            global _last_fetch_time
            _last_fetch_time = time.time()
            _cache[trade["symbol"]] = (_last_fetch_time, raw)

        snap = parse_chain(raw, trade["symbol"])  # nearest expiry, just need underlying_value generally
        total = 0.0
        for leg in trade["legs"]:
            if leg.get("instrument_type") == "FUTURES":
                current_value = snap.underlying_value
            else:
                leg_snap = parse_chain(raw, trade["symbol"], leg["expiry"])
                sd = next((x for x in leg_snap.strikes if float(x.strike) == float(leg["strike"])), None)
                current_value = (sd.ce_ltp if leg["option_type"] == "CE" else sd.pe_ltp) if sd else None
            if not current_value:
                return None
            sign = 1 if leg["action"] == "BUY" else -1
            total += sign * (current_value - leg["premium"]) * leg["qty_lots"]
            marks.append((float(current_value), False))
        return round(total * trade["lot_size"], 2)
    except NSEFetchError:
        return None
    except Exception as e:  # noqa: BLE001 - a pricing failure for one trade shouldn't break the list
        print(f"[!] Live P&L calc failed for trade {trade.get('id')}: {e}")
        return None


def _ohlc_from_history(symbol: str) -> dict | None:
    """
    Read previous day's OHLC from the locally-stored history files.
    This is the most reliable source — it's derived from actual spot prices
    the server observed throughout that session.

    Tries the last 4 calendar days so weekends/holidays are handled automatically.
    Requires at least 5 observations to be considered a valid session.
    """
    from datetime import date, timedelta
    from nse_history_store import HISTORY_DIR
    import json as _json

    for delta in range(1, 8):  # look back up to 7 calendar days
        target = date.today() - timedelta(days=delta)
        path = HISTORY_DIR / f"{symbol.upper()}_{target.isoformat()}.jsonl"
        if not path.exists():
            continue
        spots = []
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = _json.loads(line)
                        s = r.get("spot") or r.get("close")
                        if s and float(s) > 0:
                            spots.append(float(s))
                    except Exception:
                        continue
        except Exception:
            continue
        if len(spots) < 5:
            continue   # too few observations — probably a partial/corrupt file
        lo, hi = min(spots), max(spots)
        if hi == lo:
            continue   # H=L=C: server was running on a holiday — no price movement
        return {
            "symbol": symbol,
            "open": round(spots[0], 2),
            "high": round(hi, 2),
            "low":  round(lo, 2),
            "close": round(spots[-1], 2),
            "source": "history_daily",
            "date": target.isoformat(),
        }
    return None


_replay_ohlc_cache: dict = {}     # path -> ((path, size, mtime), summary row)
_prev_ohlc_cache: dict = {}       # symbol -> (IST day, result)


def _fetch_prev_day_ohlc(symbol: str, verbose: bool = True) -> dict:
    """Previous session's OHLC, cached for the day once a good answer exists.

    The answer cannot change during a session, yet every call re-read the
    CSV and, when that missed, walked the NSE fallbacks with retries - per
    request, per browser. A refresh of several PCs at once (after a restart,
    say) multiplied that by the number of screens.
    """
    day = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 5 * 3600 + 1800))
    hit = _prev_ohlc_cache.get(symbol)
    if hit and hit[0] == day:
        return hit[1]
    # a recent FAILURE is remembered too: each miss walks every NSE fallback
    # with retries (6-14 s), and the page asks again from several places
    bad = _prev_ohlc_bad.get(symbol)
    if bad and time.time() - bad[0] < 45:
        return bad[1]
    res = _fetch_prev_day_ohlc_raw(symbol, verbose)
    try:
        if res and float(res.get("high") or 0) > 0 and float(res.get("close") or 0) > 0:
            _prev_ohlc_cache[symbol] = (day, res)
            _prev_ohlc_bad.pop(symbol, None)
        else:
            _prev_ohlc_bad[symbol] = (time.time(), res)
    except Exception:
        pass
    return res


_prev_ohlc_bad: dict = {}


def _fetch_prev_day_ohlc_raw(symbol: str, verbose: bool = True) -> dict:
    """
    Fetch the previous trading day's OHLC from NSE APIs (with CSV as the
    fastest/most-reliable first check). When verbose=True (default), prints
    a one-line status for every source tried — this is intentional: NSE's
    API field names are not officially documented and have shifted before,
    so visible logging is how we diagnose failures in production rather
    than guessing blindly.

    Source priority:
      0. CSV (nse_data_cache/*.csv)   — official EOD, no network needed
      1. historical/indicesHistory    — explicit date-range EOD OHLC
      2. chart-databyindex             — daily candle array
      3. historical/indicesHistory     — retry with longer timeout
      4. allIndices                    — live snapshot, light-weight
      5. equity-stockIndices           — index row from constituent list
      6. no-data                       — user enters manually
    """
    def _log(msg: str) -> None:
        if verbose:
            print(f"[ohlc:{symbol}] {msg}")

    from nse_options_strategy import API_HEADERS, NSE_OC_PAGE
    from datetime import date, timedelta

    global _shared_fetcher, _shared_fetcher_ts
    fetcher = (
        _shared_fetcher
        if (_shared_fetcher and getattr(_shared_fetcher, "_warmed", False)
            and (time.time() - _shared_fetcher_ts) < _SHARED_FETCHER_MAX_AGE)
        else NSESession()
    )
    # If the fetcher is fresh, warm it now so NSE API calls succeed.
    if not getattr(fetcher, "_warmed", False):
        try:
            fetcher._warm_up()
            _shared_fetcher = fetcher
            _shared_fetcher_ts = time.time()
        except Exception:  # noqa: BLE001
            pass
    h = dict(API_HEADERS)
    h["Referer"] = NSE_OC_PAGE

    index_map = {
        "NIFTY":      ("NIFTY%2050",           "NIFTY 50"),
        "BANKNIFTY":  ("NIFTY%20BANK",         "NIFTY BANK"),
        "FINNIFTY":   ("NIFTY%20FIN%20SERVICE", "NIFTY FIN SERVICE"),
        "MIDCPNIFTY": ("NIFTY%20MID%20SELECT",  "NIFTY MID SELECT"),
        # SENSEX intentionally excluded — it is a BSE index, not NSE.
        # None of NSE's indicesHistory / chart-databyindex / allIndices /
        # equity-stockIndices APIs carry SENSEX data, so every lookup for it
        # was guaranteed to exhaust all 5 sources and land on "no prev-day
        # data". The four indices above are NSE's only F&O indices anyway
        # (matches INDEX_SYMBOLS in nse_options_strategy.py).
    }

    def _v(d, *keys):
        for k in keys:
            val = d.get(k)
            if val:
                try:
                    return float(str(val).replace(",", "").strip())
                except ValueError:
                    continue
        return 0.0

    def _ohlc(O, H, L, C, src):
        return {"symbol": symbol,
                "open": round(float(O), 2), "high": round(float(H), 2),
                "low":  round(float(L), 2), "close": round(float(C), 2),
                "source": src}

    # ── 0. CSV (official NSE EOD data, no network required) ─────────────
    # IMPORTANT: use EXACT filename match only — never the glob fallback in
    # _find_csv, which can return unrelated files (e.g. NIFTYBEES.csv when
    # searching for NIFTY, returning an ETF price of ~₹35 instead of ~24,000).
    try:
        from nse_pivot_scanner import DATA_DIR, _read_rows, _last_trading_row
        from datetime import date as _dt_date
        sym_up = symbol.upper()
        csv_path = None
        for _name in (sym_up, f"{sym_up}.NS", symbol, f"{symbol}.NS"):
            _p = DATA_DIR / f"{_name}.csv"
            if _p.exists():
                csv_path = _p
                break
        if not csv_path:
            _log(f"src0 CSV: no file found in {DATA_DIR} for {sym_up}")
        else:
            _rows, _err = _read_rows(csv_path, n=10)
            if _err or not _rows:
                _log(f"src0 CSV: {csv_path.name} read error: {_err}")
            else:
                _today = _dt_date.today().isoformat()
                _past  = [r for r in _rows if r["date"] < _today]
                _row   = _last_trading_row(_past) if _past else None
                if not _row:
                    _log(f"src0 CSV: {csv_path.name} has no rows before {_today}")
                else:
                    _h, _l, _c = _row.get("H", 0), _row.get("L", 0), _row.get("C", 0)
                    _min_val = 500 if symbol in index_map else 10
                    if _h > _l > 0 and _c > 0 and _l >= _min_val:
                        _log(f"src0 CSV: OK  H={_h} L={_l} C={_c} date={_row['date']}")
                        return _ohlc(_row.get("O", _c), _h, _l, _c, "csv_eod")
                    _log(f"src0 CSV: rejected H={_h} L={_l} C={_c} (min_val={_min_val})")
    except Exception as e:
        _log(f"src0 CSV: exception {e}")

    # ── 0.5 NSE bhavcopy archive ──────────────────────────────────────────────
    # Static archive CSV — no cookies needed, now cached to disk so the file
    # is only downloaded once per calendar day, not on every /api/ohlc call.
    if symbol in index_map:
        _, idx_name = index_map[symbol]
        name_aliases = {
            "NIFTY":      ["NIFTY 50", "Nifty 50"],
            "BANKNIFTY":  ["NIFTY BANK", "Nifty Bank"],
            "FINNIFTY":   ["NIFTY FIN SERVICE", "Nifty Fin Service",
                           "NIFTY FINANCIAL SERVICES", "Nifty Financial Services"],
            "MIDCPNIFTY": ["NIFTY MID SELECT", "Nifty Mid Select",
                           "NIFTY MIDCAP SELECT", "Nifty Midcap Select"],
        }.get(symbol, [idx_name])
        for _delta in range(1, 11):
            _target = date.today() - timedelta(days=_delta)
            try:
                csv_text = _bhavcopy_for_date(_target, fetcher.session)
                if not csv_text:
                    continue
                row = _parse_bhavcopy_row(csv_text, name_aliases)
                if not row:
                    _log(f"src0.5 bhavcopy {_target}: file OK but '{idx_name}' not found")
                    continue
                Ob, Hb, Lb, Cb = row["O"], row["H"], row["L"], row["C"]
                _log(f"src0.5 bhavcopy {_target}: OK  H={Hb} L={Lb} C={Cb}")
                return _ohlc(Ob, Hb, Lb, Cb, "bhavcopy_eod")
            except Exception as e:
                _log(f"src0.5 bhavcopy {_target}: exception {e}")
        _log(f"src0.5 bhavcopy: no usable file found in last 10 days for {idx_name}")

    # ── 1. historical/indicesHistory ────────────────────────────────────
    # Query date_to = yesterday so we NEVER include today's partial intraday data.
    # Use a 10-day window so extended holiday periods are always covered.
    # Retries on 503 since NSE's WAF often returns it transiently.
    if symbol in index_map:
        _, idx_name = index_map[symbol]
        idx_enc = idx_name.replace(" ", "%20")
        today     = date.today()
        date_to   = (today - timedelta(days=1)).strftime("%d-%m-%Y")   # yesterday
        date_from = (today - timedelta(days=10)).strftime("%d-%m-%Y")  # 10-day window
        url = (f"https://www.nseindia.com/api/historical/indicesHistory"
               f"?indexType={idx_enc}&from={date_from}&to={date_to}")
        r = None
        for _attempt in range(3):
            try:
                r = fetcher.session.get(url, headers=h, timeout=12)
                if r.status_code == 503 and _attempt < 2:
                    _log(f"src1 indicesHistory: HTTP 503 (attempt {_attempt+1}/3), retrying...")
                    time.sleep(1.5 * (_attempt + 1))
                    continue
                break
            except Exception as e:
                _log(f"src1 indicesHistory: request exception (attempt {_attempt+1}/3): {e}")
                time.sleep(1.0)
        try:
            if r is None or r.status_code != 200:
                _log(f"src1 indicesHistory: HTTP {r.status_code if r else 'no-response'} "
                     f"after retries — {r.text[:150] if r else ''}")
            else:
                all_rows = (r.json().get("data") or {}).get("indexCloseOnlineRecords", [])
                if not all_rows:
                    _log(f"src1 indicesHistory: 200 OK but 0 rows — response keys: {list(r.json().keys())}")
                trading_rows = [
                    row for row in all_rows
                    if _v(row, "EOD_HIGH_INDEX_VAL", "HIGH_INDEX_VAL", "HIGH_INDEX_VALUE") >
                       _v(row, "EOD_LOW_INDEX_VAL",  "LOW_INDEX_VAL",  "LOW_INDEX_VALUE")
                ]
                rows = trading_rows if trading_rows else all_rows
                if rows:
                    row = rows[-1]   # last actual completed trading day
                    O = _v(row, "EOD_OPEN_INDEX_VAL",  "OPEN_INDEX_VAL",  "OPEN_INDEX_VALUE")
                    H = _v(row, "EOD_HIGH_INDEX_VAL",  "HIGH_INDEX_VAL",  "HIGH_INDEX_VALUE")
                    L = _v(row, "EOD_LOW_INDEX_VAL",   "LOW_INDEX_VAL",   "LOW_INDEX_VALUE")
                    C = _v(row, "EOD_CLOSE_INDEX_VAL", "CLOSE_INDEX_VAL", "CLOSING_INDEX_VAL")
                    if H > L > 0 and C > 0:  # strict: reject flat/degenerate candles

                        _log(f"src1 indicesHistory: OK  H={H} L={L} C={C}")
                        return _ohlc(O or C, H, L, C, "daily_history")
                    _log(f"src1 indicesHistory: row found but H/L/C invalid: H={H} L={L} C={C} raw={row}")
        except Exception as e:  # noqa: BLE001
            _log(f"src1 indicesHistory: exception {e}")

    # ── 2. chart-databyindex ─────────────────────────────────────────────
    if symbol in index_map:
        idx_code, _ = index_map[symbol]
        try:
            url2 = f"https://www.nseindia.com/api/chart-databyindex?index={idx_code}&indices=true"
            r = fetcher.session.get(url2, headers=h, timeout=12)
            if r.status_code != 200:
                _log(f"src2 chart-databyindex: HTTP {r.status_code} — {r.text[:150]}")
            else:
                payload = r.json() if isinstance(r.json(), dict) else {}
                found = False
                for key in ("grapthData", "graphData"):
                    candles = payload.get(key, [])
                    if not candles:
                        continue
                    found = True
                    last_ts_ms = candles[-1][0] if isinstance(candles[-1], (list, tuple)) else 0
                    import datetime as _dt
                    last_date = _dt.datetime.fromtimestamp(last_ts_ms / 1000).date() if last_ts_ms else None
                    use_second_last = (last_date == date.today()) and len(candles) >= 2
                    candidates = [candles[-2]] if use_second_last else []
                    for candle in reversed(candles[:-1] if use_second_last else candles):
                        if isinstance(candle, (list, tuple)) and len(candle) >= 5:
                            cH, cL = float(candle[2]), float(candle[3])
                            if cH > cL:
                                candidates.insert(0, candle)
                                break
                    prev = candidates[0] if candidates else (candles[-2] if len(candles) >= 2 else candles[-1])
                    if isinstance(prev, (list, tuple)) and len(prev) >= 5:
                        O, H, L, C = float(prev[1]), float(prev[2]), float(prev[3]), float(prev[4])
                        if H > L > 0 and C > 0:
                            _log(f"src2 chart-databyindex[{key}]: OK  H={H} L={L} C={C}")
                            return _ohlc(O, H, L, C, "daily_chart")
                        _log(f"src2 chart-databyindex[{key}]: candle invalid H={H} L={L} C={C}")
                closes = payload.get("closePrice") or []
                highs  = payload.get("dayHigh")    or []
                lows   = payload.get("dayLow")     or []
                opens  = payload.get("openPrice")  or []
                if closes and highs and lows and len(closes) >= 2:
                    found = True
                    lv = lambda arr: float(arr[-2][1]) if len(arr) >= 2 else float(arr[-1][1])
                    H2, L2, C2 = lv(highs), lv(lows), lv(closes)
                    O2 = lv(opens) if opens else C2
                    if H2 > L2 > 0 and C2 > 0:
                        _log(f"src2 chart-databyindex[arrays]: OK  H={H2} L={L2} C={C2}")
                        return _ohlc(O2, H2, L2, C2, "daily_chart")
                    _log(f"src2 chart-databyindex[arrays]: invalid H={H2} L={L2} C={C2}")
                if not found:
                    _log(f"src2 chart-databyindex: 200 OK but no usable keys — response keys: {list(payload.keys())}")
        except Exception as e:  # noqa: BLE001
            _log(f"src2 chart-databyindex: exception {e}")

    # ── 3. equitiesHistory (index fallback) ─────────────────────────────
    # Extra fallback for NIFTY / BANKNIFTY etc. if the two index-specific
    # APIs above both failed (network blip, NSE rate-limit, etc.).
    # We never fall back to .jsonl recordings for these symbols (see below).
    if symbol in index_map:
        try:
            today     = date.today()
            date_to   = (today - timedelta(days=1)).strftime("%d-%m-%Y")
            date_from = (today - timedelta(days=10)).strftime("%d-%m-%Y")
            _, idx_name = index_map[symbol]
            idx_enc = idx_name.replace(" ", "%20")
            # Try the generic NSE historical API as a last-resort for index symbols
            url = (f"https://www.nseindia.com/api/historical/indicesHistory"
                   f"?indexType={idx_enc}&from={date_from}&to={date_to}")
            r2 = fetcher.session.get(url, headers=h, timeout=15)
            if r2.status_code == 200:
                all_rows = (r2.json().get("data") or {}).get("indexCloseOnlineRecords", [])
                trading = [
                    row for row in all_rows
                    if _v(row, "EOD_HIGH_INDEX_VAL", "HIGH_INDEX_VAL") >
                       _v(row, "EOD_LOW_INDEX_VAL",  "LOW_INDEX_VAL")
                ]
                rows = trading if trading else all_rows
                if rows:
                    row = rows[-1]
                    O3 = _v(row, "EOD_OPEN_INDEX_VAL",  "OPEN_INDEX_VAL")
                    H3 = _v(row, "EOD_HIGH_INDEX_VAL",  "HIGH_INDEX_VAL")
                    L3 = _v(row, "EOD_LOW_INDEX_VAL",   "LOW_INDEX_VAL")
                    C3 = _v(row, "EOD_CLOSE_INDEX_VAL", "CLOSE_INDEX_VAL", "CLOSING_INDEX_VAL")
                    if H3 > L3 > 0 and C3 > 0:  # strict: reject flat/degenerate candles
                        return _ohlc(O3 or C3, H3, L3, C3, "daily_history")
        except Exception:
            pass

    # ── 4. allIndices — REMOVED ───────────────────────────────────────────
    # Originally tried as a fallback, but allIndices' open/high/low/last
    # fields are the CURRENT session's live, still-developing values — not
    # the previous day's settled OHLC. While markets are open, "today's high
    # so far" keeps changing every few minutes, which made pivot levels look
    # subtly wrong/inconsistent throughout the day even though each fetch
    # "succeeded". Removed entirely: this source can never correctly answer
    # "what was yesterday's OHLC", only "what is today's OHLC so far".

    # ── 5. equity-stockIndices — REMOVED ─────────────────────────────────
    # Same flaw as source 4: dayHigh/dayLow/lastPrice are today's live
    # intraday values, not yesterday's settled close. Removed for the same
    # reason — using "today's range so far" as "previous day" data is
    # structurally wrong regardless of which NSE endpoint it comes from.

    # ── No NSE data yet — try history store as last resort ──────────────
    # .jsonl history writes are disabled (nse_history_store.append_snapshot
    # is a no-op). Previous-day OHLC is always sourced from NSE APIs or CSV.
    # _ohlc_from_history is therefore never called here.

    # ── Absolute fallback: prompt the user ───────────────────────────────
    _log("ALL 5 sources exhausted — falling back to manual entry. "
         "Run GET /api/ohlc-debug?symbol=" + symbol + " to see raw NSE responses.")
    se = _session_ohlc.get(symbol, {})
    return {
        "symbol": symbol,
        "open":  round(se.get("open")  or 0, 2),
        "high":  round(se.get("high")  or 0, 2),
        "low":   round(se.get("low")   or 0, 2),
        "close": round(se.get("close") or 0, 2),
        "source": "no_data",
        "warn": (
            "NSE history endpoints did not return OHLC data yet. "
            "Enter H / L / C manually in the pivot panel."
        ),
    }



_nifty_cache: dict[str, dict] = {}   # keyed by index symbol
_NIFTY_CACHE_TTL = 60

# NSE index names + fallback weights + allIndices name for spot price
# Weights are approximate free-float cap weights (updated quarterly; these reflect 2025 Q1-Q2)
_INDEX_CONFIG: dict[str, dict] = {
    "NIFTY": {
        "nse_names": ["NIFTY 50", "Nifty 50"],
        "all_indices_name": "NIFTY 50",
        "title": "Nifty 50",
        # Approximate free-float market-cap weights (%). Normalised at
        # calculation time, so the exact sum does not need to be 100.
        # NSE rebalances quarterly (Mar/Jun/Sep/Dec).
        "fallback_weights": [
            ("HDFCBANK", 11.5), ("RELIANCE", 9.2),  ("ICICIBANK", 8.5),
            ("INFY",      5.8), ("TCS",      4.3),  ("BHARTIARTL",4.0),
            ("ITC",       3.7), ("LT",       3.4),  ("KOTAKBANK", 3.2), ("AXISBANK", 3.0),
            ("SBIN",      2.9), ("BAJFINANCE",2.1), ("HINDUNILVR",2.0),
            ("ASIANPAINT",1.7), ("MARUTI",   1.7),  ("M&M",       1.6),
            ("SUNPHARMA", 1.6), ("TATAMOTORS",1.5), ("NTPC",      1.4),
            ("TITAN",     1.4), ("ULTRACEMCO",1.3), ("ONGC",      1.2),
            ("ADANIENT",  1.2), ("WIPRO",    1.1),  ("POWERGRID", 1.1),
            ("BAJAJFINSV",1.0), ("NESTLEIND",1.0),  ("COALINDIA", 1.0),
            ("JSWSTEEL",  0.95),("TATASTEEL",0.95), ("HCLTECH",   0.95),
            ("INDUSINDBK",0.9), ("GRASIM",   0.85), ("ADANIPORTS",0.85),
            ("TECHM",     0.85),("CIPLA",    0.85), ("DRREDDY",   0.75),
            ("EICHERMOT", 0.75),("BRITANNIA",0.75), ("APOLLOHOSP",0.75),
            ("DIVISLAB",  0.65),("HEROMOTOCO",0.65),("BAJAJ-AUTO",0.65),
            ("SBILIFE",   0.65),("HDFCLIFE", 0.65), ("SHRIRAMFIN",0.65),
            ("TATACONSUM",0.6), ("LTIM",     0.55), ("UPL",       0.5), ("BPCL",0.5),
        ],
    },
    "BANKNIFTY": {
        "nse_names": ["NIFTY BANK", "Nifty Bank"],
        "all_indices_name": "NIFTY BANK",
        "title": "Bank Nifty",
        "fallback_weights": [
            ("HDFCBANK", 28.8), ("ICICIBANK", 23.4), ("KOTAKBANK", 12.3),
            ("AXISBANK",  9.9), ("SBIN",       7.8), ("INDUSINDBK", 5.0),
            ("BANDHANBNK",3.3), ("FEDERALBNK", 2.7), ("IDFCFIRSTB", 2.4),
            ("PNB",       2.2), ("AUBANK",     1.5), ("CUB",        0.7),
        ],
    },
    "FINNIFTY": {
        "nse_names": ["NIFTY FIN SERVICE", "Nifty Financial Services"],
        "all_indices_name": "NIFTY FIN SERVICE",
        "title": "Fin Nifty",
        "fallback_weights": [
            ("HDFCBANK", 18.2), ("ICICIBANK", 16.5), ("KOTAKBANK",  8.3),
            ("AXISBANK",  7.0), ("SBIN",       6.0), ("BAJFINANCE", 5.6),
            ("BAJAJFINSV",4.9), ("HDFCLIFE",   4.1), ("SBILIFE",    3.8),
            ("ICICIPRULI",3.0), ("ICICIGI",    2.8), ("SHRIRAMFIN", 2.6),
            ("CHOLAFIN",  2.3), ("PFC",        2.0), ("RECLTD",     1.9),
            ("MUTHOOTFIN",1.7), ("LICHSGFIN",  1.4), ("PNBHOUSING", 1.2),
            ("INDUSINDBK",1.2), ("IDFCFIRSTB", 1.0),
        ],
    },
    "MIDCPNIFTY": {
        "nse_names": ["NIFTY MID SELECT", "Nifty Midcap Select"],
        "all_indices_name": "NIFTY MID SELECT",
        "title": "MidCap Select",
        "fallback_weights": [
            ("PERSISTENT", 6.5), ("ZOMATO",    6.0), ("POLYCAB",   5.2),
            ("JSWENERGY",  4.9), ("CANBK",     4.5), ("BHEL",      4.2),
            ("LICHSGFIN",  3.9), ("ABCAPITAL", 3.7), ("MRF",       3.5),
            ("MFSL",       3.1), ("INDHOTEL",  3.0), ("COFORGE",   2.9),
            ("AUROPHARMA", 2.7), ("PAGEIND",   2.5), ("BHARATFORG",2.4),
            ("GODREJPROP", 2.3), ("SUPREMEIND",2.2), ("INDUSTOWER",2.1),
            ("TATACOMM",   2.0), ("VOLTAS",    1.9), ("BALKRISIND",1.8),
            ("FEDERALBNK", 1.7), ("MAXHEALTH", 1.6), ("PIIND",     1.5),
            ("OBEROIRLTY", 1.4),
        ],
    },
}


def _fetch_prev_week_ohlc(symbol: str) -> dict | None:
    """Return the previous COMPLETE trading week's O/H/L/C from bhavcopy cache.

    'Previous complete week' = Mon–Fri that ended before today.
    O = Monday's open, H = week's highest H, L = week's lowest L, C = Friday's close.
    Uses cached bhavcopy files — no new network calls if the week is already cached.
    """
    from datetime import date, timedelta

    index_map_local = {
        "NIFTY":      ("NIFTY 50",          ["NIFTY 50", "Nifty 50"]),
        "BANKNIFTY":  ("NIFTY BANK",        ["NIFTY BANK", "Nifty Bank"]),
        "FINNIFTY":   ("NIFTY FIN SERVICE", ["NIFTY FIN SERVICE", "Nifty Fin Service",
                                              "NIFTY FINANCIAL SERVICES"]),
        "MIDCPNIFTY": ("NIFTY MID SELECT",  ["NIFTY MID SELECT", "Nifty Mid Select",
                                              "NIFTY MIDCAP SELECT"]),
    }
    if symbol not in index_map_local:
        return None
    _, aliases = index_map_local[symbol]

    global _shared_fetcher
    fetcher = _shared_fetcher
    if not fetcher:
        return None
    sess = fetcher.session

    today = date.today()
    # Walk back to find the most recent Friday that is at least 1 day before today
    friday = today - timedelta(days=1)
    while friday.weekday() != 4:   # 4 = Friday
        friday -= timedelta(days=1)
    monday = friday - timedelta(days=4)

    week_rows: list[dict] = []
    for d in (monday + timedelta(days=i) for i in range(5)):
        if d.weekday() >= 5:   # skip Saturday/Sunday
            continue
        csv_text = _bhavcopy_for_date(d, sess)
        if not csv_text:
            continue
        row = _parse_bhavcopy_row(csv_text, aliases)
        if row:
            week_rows.append({**row, "date": d})

    if not week_rows:
        return None

    O = week_rows[0]["O"]
    H = max(r["H"] for r in week_rows)
    L = min(r["L"] for r in week_rows)
    C = week_rows[-1]["C"]
    week_start = week_rows[0]["date"].strftime("%d %b")
    week_end   = week_rows[-1]["date"].strftime("%d %b")
    return {
        "symbol": symbol, "open": round(O, 2), "high": round(H, 2),
        "low": round(L, 2), "close": round(C, 2),
        "source": "bhavcopy_week",
        "date": f"{week_start}–{week_end}",
        "days": len(week_rows),
    }


def _build_constituents_result(sym: str, raw_stocks: list, source: str = "nse",
                               data_quality: str = "live") -> dict:
    """Shared result builder.

    Extracted so the broker path and the NSE paths produce IDENTICAL
    output - same weights, same normalisation, same fields. Two
    separate builders would drift, and the drift would show up as
    contribution figures that quietly disagree depending on which
    source happened to answer.
    """
    cfg = _INDEX_CONFIG.get(sym.upper()) or _INDEX_CONFIG["NIFTY"]
    # Index level: prefer a live spot, then the session cache, then derive it
    # from the constituents themselves. Needed because point contributions are
    # scaled by it, and a zero here would silently zero every figure.
    index_value = 0.0
    try:
        se = _session_ohlc.get(sym.upper()) or {}
        index_value = float(se.get("close") or se.get("last") or 0)
    except Exception:
        pass
    if not index_value:
        try:
            ld = globals().get("_last_chain") or {}
            if isinstance(ld, dict) and ld.get("symbol", "").upper() == sym.upper():
                index_value = float(ld.get("underlying_value") or 0)
        except Exception:
            pass
    if not index_value:
        index_value = {"NIFTY": 24500.0, "BANKNIFTY": 52000.0,
                       "FINNIFTY": 23500.0, "MIDCPNIFTY": 12500.0}.get(sym.upper(), 24500.0)
    # ── Build result ─────────────────────────────────────────────────
    # Prefer live weights from index_weights.json; the hardcoded table is a
    # last resort, and the response says which was used so a stale figure is
    # visible rather than assumed correct.
    _wf = _load_index_weights().get(sym.upper()) or {}
    _weight_map = dict(_wf.get("weights") or {}) or dict(cfg["fallback_weights"])
    _weight_src = ("file:" + (_wf.get("method") or "?")) if _wf.get("weights") else "hardcoded fallback"
    stocks = [
        s for s in raw_stocks
        if s.get("symbol") not in (cfg["nse_names"] + [sym, "NIFTY 50", "NIFTY BANK", "NIFTY FIN SERVICE", "NIFTY MID SELECT"])
        and float(s.get("lastPrice") or 0) > 0
    ]
    stocks.sort(key=lambda s: float(s.get("totalTradedValue") or 0), reverse=True)

    total_tv = sum(float(s.get("totalTradedValue") or 0) for s in stocks) or 1.0
    # Prefer the WEIGHT TABLE whenever we have one. Traded value is only a
    # proxy for weight and a poor one intraday - a heavily traded mid-cap can
    # out-turnover a larger constituent for a session without being anywhere
    # near it in index weight. The table (recovered from point contributions)
    # is the real figure, so it wins; traded value is the fallback for when
    # there is no table, not the other way round.
    use_fixed = bool(_weight_map) or total_tv < 100

    # Pre-compute raw weights, then NORMALISE to sum to exactly 100%.
    # This is the critical fix: hardcoded fallback_weights are approximate
    # and almost never sum to exactly 100 (e.g. NIFTY hardcoded weights
    # summed to 105.1%, inflating every pts_contributed by 5%). Normalising
    # ensures the sum of all pts_contributed ≈ actual index point change.
    raw_weights: dict[str, float] = {}
    for s in stocks:
        stock_sym = s.get("symbol", "")
        if use_fixed:
            raw_weights[stock_sym] = _weight_map.get(stock_sym, 0.5)
        else:
            raw_weights[stock_sym] = float(s.get("totalTradedValue") or 0) / total_tv * 100

    weight_total = sum(raw_weights.values()) or 1.0
    norm_weights = {k: v / weight_total * 100 for k, v in raw_weights.items()}

    result = []
    for rank, s in enumerate(stocks, 1):
        stock_sym = s.get("symbol", "")
        wt  = norm_weights.get(stock_sym, 0.0)
        pct = float(s.get("pChange") or 0)
        pts = round(pct / 100 * wt / 100 * index_value, 2)
        result.append({
            "rank": rank,
            "symbol": stock_sym,
            "ltp":        round(float(s.get("lastPrice") or 0), 2),
            "prev_close": round(float(s.get("previousClose") or 0), 2),
            "change":     round(float(s.get("change") or 0), 2),
            "pct_change": round(pct, 2),
            "open":       round(float(s.get("open") or 0), 2),
            "volume":     int(float(s.get("totalTradedVolume") or 0)),
            "weight_est": round(wt, 2),
            "pts_contributed": pts,
            "pts_abs": abs(pts),
        })

    data = {
        "stocks": result,
        "index_value": index_value,
        "nifty_value": index_value,   # keep compat field
        "index_symbol": sym,
        "source": source,
        "weight_source": _weight_src,
        "weight_updated": (_wf.get("fetched") if _wf else None),
        "index_title": cfg["title"],
        "as_of": time.strftime("%H:%M:%S"),
        "data_quality": data_quality,   # "live" | "pre_open" | "fallback_quote"
        "note": (
            f"Weight from {'hardcoded approx' if use_fixed else 'session traded value'}. "
            f"Points contributed ≈ pChange × weight × {cfg['title']} value."
            + (" ⚠️ PRE-OPEN DATA — prices frozen at day's open, not live."
               if data_quality == "pre_open" else "")
        ),
    }
    if source in BROKER_SOURCES:
        try:
            _fy = _broker()
            data["feed"] = {"socket": _fy._eq_stats.get("socket", 0),
                            "rest": _fy._eq_stats.get("rest", 0)}
        except Exception:
            pass
    _nifty_cache[sym] = {"ts": time.time(), "data": data}
    return data


# ── CONSTITUENT SCORE for the Trend Engine ───────────────────────────
# The index is a weighted sum of its stocks, so what the stocks are doing
# is the most direct confirmation (or contradiction) of what the index is
# doing. Attached to every /api/chain response for the four indices so the
# Trend Engine has it on every PC, whichever tab is open.
#
# Fyers source: the constituent quotes stream on the socket (see
# constituent_quotes), so refreshing every few seconds costs no REST calls.
# Other sources: NSE is scraped only by the constituents widget itself; this
# reads that cache and never adds a fetch of its own.
_CONST_IDX = ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY")
_const_hist: dict = {}          # sym -> [(ts, {stock: ltp})]
_const_busy: dict = {}          # sym -> refresh thread running
_const_last_try: dict = {}


def _const_refresh_bg(sym: str) -> None:
    now = time.time()
    if _const_busy.get(sym) or now - _const_last_try.get(sym, 0) < 3:
        return
    _const_last_try[sym] = now
    _const_busy[sym] = True

    def _run():
        try:
            _fetch_nifty_constituents(sym, broker_only=True)
        except Exception as e:  # noqa: BLE001
            print(f"[constituents] background refresh {sym}: {e}")
        finally:
            _const_busy[sym] = False
    threading.Thread(target=_run, daemon=True).start()


def _constituent_summary(symbol: str) -> dict | None:
    sym = (symbol or "").upper()
    if sym not in _CONST_IDX:
        return None
    c = _nifty_cache.get(sym) or {}
    age = time.time() - c.get("ts", 0) if c else None
    if _is_broker() and (age is None or age > 4):
        _const_refresh_bg(sym)
    data = c.get("data") or {}
    rows = [r for r in (data.get("stocks") or []) if r.get("ltp")]
    if not rows:
        return {"index": sym, "available": False,
                "reason": ("loading constituent quotes" if _is_broker()
                           else "open the Home tab once - constituents load from NSE there")}
    return _constituent_score(sym, rows, data, c.get("ts", 0))


def _constituent_score(sym: str, rows: list, data: dict, ts: float) -> dict:
    """Weighted breadth three ways - vs previous close, vs today's open, and
    over the last ~5 minutes - folded into one -100..+100 score."""
    FLAT = 0.02                                    # % treated as unchanged
    tw = sum(float(r.get("weight_est") or 0) for r in rows) or 1.0

    def wb(fn):
        up = dn = 0.0
        nu = nd = 0
        for r in rows:
            ch = fn(r)
            if ch is None:
                continue
            w = float(r.get("weight_est") or 0) / tw
            if ch > FLAT:
                up += w; nu += 1
            elif ch < -FLAT:
                dn += w; nd += 1
        return up - dn, nu, nd, up, dn

    day_w, adv, dec, adv_w, dec_w = wb(lambda r: r.get("pct_change"))
    opn = lambda r: ((r["ltp"] - r["open"]) / r["open"] * 100) if r.get("open") else None
    open_w, o_adv, o_dec, _, _ = wb(opn)

    # 5-minute momentum from the server's own snapshot history
    hist = _const_hist.setdefault(sym, [])
    if not hist or ts - hist[-1][0] >= 2:
        hist.append((ts, {r["symbol"]: r["ltp"] for r in rows}))
    while hist and ts - hist[0][0] > 1200:
        hist.pop(0)
    mom_w = mom_pts = mom_win = None
    m_adv = m_dec = 0
    ref = None
    for t0, snap in hist:
        if ts - t0 >= 300:
            ref = (t0, snap)                     # newest snapshot >= 5 min old
    if ref is None and hist and ts - hist[0][0] >= 120:
        ref = hist[0]                            # warming up: use what exists
    mret = lambda r: None
    if ref:
        old = ref[1]
        mret = lambda r: ((r["ltp"] - old[r["symbol"]]) / old[r["symbol"]] * 100) if old.get(r["symbol"]) else None
        mom_w, m_adv, m_dec, _, _ = wb(mret)
        iv = float(data.get("index_value") or 0)
        mom_pts = round(sum((float(r.get("weight_est") or 0) / tw) * (mret(r) or 0) / 100 * iv
                            for r in rows), 1)
        mom_win = int(ts - ref[0])

    # heavyweights: the top five by weight, change since the open
    ranked = sorted(rows, key=lambda r: -(r.get("weight_est") or 0))
    heavy = ranked[:5]
    hw = sum(float(r.get("weight_est") or 0) for r in heavy) or 1.0
    heavy_open = sum(float(r.get("weight_est") or 0) * (opn(r) or 0) for r in heavy) / hw
    heavy_dir = max(-1.0, min(1.0, heavy_open / 0.5))

    # THE HEAVYWEIGHT BASKET: the names that carry the index - enough of the
    # top of the weight table to reach ~60% of it (Nifty: HDFC Bank, Reliance,
    # ICICI, Infosys, Bharti, L&T, ITC, TCS, Axis, SBI, Kotak, M&M...), at
    # least 5 and at most 12. What matters is not only how far they moved but
    # how MANY moved: nine of eleven rising is a rally; one stock carrying the
    # index is a print that fades.
    basket, cum = [], 0.0
    for r in ranked:
        basket.append(r)
        cum += float(r.get("weight_est") or 0) / tw * 100
        if (len(basket) >= 5 and cum >= 60) or len(basket) >= 12:
            break
    bw = sum(float(r.get("weight_est") or 0) for r in basket) or 1.0
    iv_ = float(data.get("index_value") or 0)

    def _agg(fn):
        vals = [(float(r.get("weight_est") or 0), fn(r)) for r in basket]
        vals = [(w, v) for w, v in vals if v is not None]
        if not vals:
            return None
        up = sum(1 for _, v in vals if v > FLAT)
        dn = sum(1 for _, v in vals if v < -FLAT)
        ret = sum(w * v for w, v in vals) / (sum(w for w, _ in vals) or 1)
        # index points these names alone account for (weight share x move)
        pts = sum(w / tw * v / 100 * iv_ for w, v in vals)
        return {"ret": round(ret, 3), "up": up, "dn": dn, "n": len(vals), "pts": round(pts, 1)}
    # THE REST OF THE INDEX over the same window: the other ~40% of weight.
    # The basket rising while the rest drifts the other way is a narrow,
    # fragile move; the rest agreeing (or flat) is a broad one.
    bset = {r["symbol"] for r in basket}
    rest = [r for r in rows if r["symbol"] not in bset]

    def _rest(fn):
        vals = [(float(r.get("weight_est") or 0), fn(r)) for r in rest]
        vals = [(w, v) for w, v in vals if v is not None]
        if not vals:
            return None
        return {"pts": round(sum(w / tw * v / 100 * iv_ for w, v in vals), 1),
                "up": sum(1 for _, v in vals if v > FLAT), "dn": sum(1 for _, v in vals if v < -FLAT),
                "n": len(vals), "share": round(sum(w for w, _ in vals) / tw * 100, 1)}
    hw_block = {"names": len(basket), "share": round(bw / tw * 100, 1),
                "m5": _agg(mret) if ref else None, "open": _agg(opn),
                "rest_m5": _rest(mret) if ref else None, "rest_open": _rest(opn),
                "win_s": int(ts - ref[0]) if ref else None}

    parts = [(0.40, open_w), (0.20, heavy_dir), (0.15, day_w)]
    if mom_w is not None:
        parts.append((0.25, mom_w))
    wsum = sum(w for w, _ in parts)
    score = round(100 * sum(w * v for w, v in parts) / wsum)
    return {
        "index": sym, "available": True, "n": len(rows),
        "age_s": round(time.time() - ts, 1) if ts else None,
        "source": data.get("source"), "feed": data.get("feed"),
        "weight_source": data.get("weight_source"),
        "score": max(-100, min(100, score)),
        "day": {"adv": adv, "dec": dec, "adv_w": round(adv_w * 100, 1),
                "dec_w": round(dec_w * 100, 1), "w": round(day_w, 3)},
        "open": {"adv": o_adv, "dec": o_dec, "w": round(open_w, 3)},
        "mom": ({"adv": m_adv, "dec": m_dec, "w": round(mom_w, 3), "pts": mom_pts,
                 "win_s": mom_win} if mom_w is not None else None),
        "heavy": [{"s": r["symbol"], "w": r.get("weight_est"), "pct": r.get("pct_change"),
                   "open_pct": round(opn(r), 2) if opn(r) is not None else None,
                   "m5_pct": round(mret(r), 3) if mret(r) is not None else None} for r in basket],
        "hw": hw_block,
        "heavy_open_pct": round(heavy_open, 2),
        "net_pts": round(sum(float(r.get("pts_contributed") or 0) for r in rows), 1),
    }


_stock_symbols_cache: dict = {"ts": 0, "symbols": []}


_const_once_locks: dict = {}
_const_once_bad: dict = {}      # sym -> (ts, result) of a recent empty/failed answer


def _constituents_once(symbol: str) -> dict:
    """One constituents fetch per index at a time, and a failure is remembered
    for 30 s. When the broker feed returns only part of the list, the fetch
    falls back to scraping NSE stock by stock - slow, and every browser tab
    re-asked every 30 s while the last attempt was still running, so those
    attempts piled up (each holding a handler thread and a browser connection)
    and starved the chain requests. Callers now queue behind the running fetch
    and then read its cached result."""
    sym = symbol.upper()
    bad = _const_once_bad.get(sym)
    if bad and time.time() - bad[0] < 30:
        return bad[1]
    lock = _const_once_locks.setdefault(sym, threading.Lock())
    with lock:
        bad = _const_once_bad.get(sym)
        if bad and time.time() - bad[0] < 30:
            return bad[1]
        res = _fetch_nifty_constituents(symbol)
        if not (res or {}).get("stocks"):
            _const_once_bad[sym] = (time.time(), res)
        else:
            _const_once_bad.pop(sym, None)
        return res


def _fetch_nifty_constituents(symbol: str = "NIFTY", broker_only: bool = False) -> dict:
    """
    Fetch constituents for NIFTY, BANKNIFTY, FINNIFTY, or MIDCPNIFTY.

    Three strategies tried in order:
      1. equity-stockIndices bulk fetch — currently 404s on NSE's site
         (endpoint appears to have been moved/retired), kept in case it's
         restored or inconsistent by region.
      2. Per-stock option-chain fetch (live LTP) for the top ~10-12 weighted
         constituents — reuses get_option_chain(), the proven endpoint
         already used for NIFTY/BANKNIFTY chains all session. previousClose
         comes from the local CSV cache, no extra network call.
      3. market-data-pre-open — TRUE last resort. This is frozen auction
         data from 9:00-9:15 IST that never updates again that session.
         (Note: /api/quote-equity, originally strategy 2, was removed
         entirely — it sits behind a hard Akamai "Access Denied" 403 wall
         regardless of headers/cookies/referer, confirmed across every
         symbol and every attempt.)

    Results are cached per index symbol for 60 s.
    """
    # ── strategy 0: the active BROKER feed ────────────────────────────
    # Tried first, before any NSE scraping, when a broker source is selected.
    # The constituent list comes from index_weights.json and the broker quotes
    # every name in it, so this works when NSE is unreachable, unwarmed or
    # rate-limiting - which is exactly when the NSE strategies below fail and
    # the widget used to show "Server not reachable" despite the server being
    # perfectly healthy and the data sitting in the feed.
    if _is_broker():
        try:
            _fy = _broker()
            if _fy.is_configured():
                _cfg0 = _INDEX_CONFIG.get(symbol.upper()) if "_INDEX_CONFIG" in globals() else None
                _names = list((_load_index_weights().get(symbol.upper()) or {}).get("weights") or {})
                if not _names and _cfg0:
                    _names = [n for n, _w in _cfg0.get("fallback_weights", [])]
                if _names:
                    _q = _fy.constituent_quotes(_names)
                    if len(_q) >= max(3, len(_names) // 3):
                        if _fy._eq_stats.get("rest"):
                            print(f"[constituents] {symbol}: {len(_q)} names from the {BROKER_NAME} feed "
                                  f"({_fy._eq_stats.get('socket', 0)} socket, {_fy._eq_stats.get('rest', 0)} REST)")
                        return _build_constituents_result(symbol, list(_q.values()),
                                                          source=RUN_DATA_SOURCE,
                                                          data_quality="live")
                    if _q:
                        print(f"[constituents] fyers returned only {len(_q)}/{len(_names)} "
                              f"- falling through to NSE")
        except Exception as e:  # noqa: BLE001
            print(f"[constituents] fyers path failed ({e}) - falling through to NSE")
    if broker_only:
        # background refresh for the Trend Engine: never scrape NSE from here
        return {}

    from nse_options_strategy import API_HEADERS, NSE_OC_PAGE, NSE_ALL_INDICES_API

    sym = symbol.upper()
    cfg = _INDEX_CONFIG.get(sym, _INDEX_CONFIG["NIFTY"])

    now = time.time()
    cached = _nifty_cache.get(sym)
    if cached and (now - cached.get("ts", 0)) < _NIFTY_CACHE_TTL:
        return cached["data"]

    global _shared_fetcher, _shared_fetcher_ts
    fetcher = (
        _shared_fetcher
        if (_shared_fetcher and getattr(_shared_fetcher, "_warmed", False)
            and (now - _shared_fetcher_ts) < _SHARED_FETCHER_MAX_AGE)
        else NSESession()
    )
    if not getattr(fetcher, "_warmed", False):
        fetcher._warm_up()
        _shared_fetcher = fetcher
        _shared_fetcher_ts = time.time()

    # Note: a separate "extra equity-page warm-up" used to live here, added
    # specifically to support /api/quote-equity. That endpoint is hard-
    # blocked by NSE's Akamai edge (confirmed: HTTP 403 "Access Denied" for
    # every symbol regardless of headers/cookies/referer) and has been
    # removed entirely from this codebase — so the extra warm-up call is
    # gone too, since it served no remaining purpose.

    h = dict(API_HEADERS)
    h["Referer"] = NSE_OC_PAGE   # used for allIndices (same family as /api/chain — works)

    # equity-stockIndices and market-data-pre-open are normally accessed
    # from NSE's live-market-data pages, NOT the option-chain page. NSE's
    # WAF validates Referer per endpoint family — using the option-chain
    # referer here is a likely cause of Strategy 1 silently degrading/
    # failing every time, forcing a permanent fallback to frozen pre-open
    # data (which never updates after the 9:00–9:15 auction).
    h_market = dict(API_HEADERS)
    h_market["Referer"] = "https://www.nseindia.com/market-data/live-equity-market"

    # Get the index spot value from allIndices
    index_value = 24000.0
    try:
        r = fetcher.session.get(NSE_ALL_INDICES_API, headers=h, timeout=10)
        if r.status_code == 200:
            for row in r.json().get("data", []):
                if row.get("index") == cfg["all_indices_name"]:
                    index_value = float(row.get("last") or row.get("lastPrice") or 24000)
                    break
    except Exception:  # noqa: BLE001
        pass

    # ── Strategy 1: equity-stockIndices with params= ─────────────────
    raw_stocks: list[dict] = []
    data_quality = "live"   # "live" | "pre_open" | "fallback_quote"
    for idx_name in cfg["nse_names"]:
        try:
            r = fetcher.session.get(
                "https://www.nseindia.com/api/equity-stockIndices",
                params={"index": idx_name},
                headers=h_market, timeout=12,
            )
            if r.status_code == 200:
                raw_stocks = r.json().get("data", [])
                if raw_stocks:
                    print(f"[constituents:{sym}] strategy1 equity-stockIndices OK "
                          f"({len(raw_stocks)} rows, idx_name={idx_name!r})")
                    break
                else:
                    print(f"[constituents:{sym}] strategy1 equity-stockIndices "
                          f"200 OK but 0 rows for idx_name={idx_name!r} — "
                          f"response body: {r.text[:200]}")
            else:
                print(f"[constituents:{sym}] strategy1 equity-stockIndices "
                      f"HTTP {r.status_code} for idx_name={idx_name!r} — "
                      f"body: {r.text[:200]}")
        except Exception as e:  # noqa: BLE001
            print(f"[constituents:{sym}] strategy1 exception for {idx_name!r}: {e}")
            continue

    # ── Strategy 2 (was 3): per-stock option chain for live LTP ──────
    # quote-equity sits behind a stricter Akamai bot-protection layer than
    # the rest of NSE's site — even with correct cookies/referer it returns
    # a hard "Access Denied" 403 for every symbol, every time. That's not
    # fixable from a script; NSE's edge is blocking the endpoint itself.
    #
    # Instead, reuse get_option_chain() — the exact function that has
    # successfully fetched NIFTY/BANKNIFTY chains all session. It works
    # identically for individual F&O stocks (confirmed in its own
    # docstring) and returns underlyingValue = live LTP. previousClose
    # comes from the local CSV cache (nse_data_cache/*.csv) that already
    # powers all 41 scanners — no extra network call, already proven
    # reliable.
    if not raw_stocks:
        print(f"[constituents:{sym}] strategy1 FAILED for all idx_names — "
              f"trying strategy2 per-stock option-chain fetch (live LTP) "
              f"for {len(cfg['fallback_weights'])} stocks, parallelized")
        from nse_pivot_scanner import get_daily_ohlc as _csv_ohlc

        def _fetch_one(sym_code: str) -> dict | None:
            try:
                chain = fetcher.get_option_chain(sym_code)
                last_price = float(chain.get("records", {}).get("underlyingValue") or 0)
                if last_price <= 0:
                    print(f"[constituents:{sym}] strategy2 option-chain for "
                          f"{sym_code}: no underlyingValue in response")
                    return None
                prev_close = None
                try:
                    row, err = _csv_ohlc(sym_code)
                    if row and not err:
                        prev_close = row.get("C")
                except Exception:
                    pass
                change  = (last_price - prev_close) if prev_close else 0
                pchange = (change / prev_close * 100) if prev_close else 0
                return {
                    "symbol":        sym_code,
                    "lastPrice":     last_price,
                    "previousClose": prev_close or last_price,
                    "change":        round(change, 2),
                    "pChange":       round(pchange, 2),
                    "totalTradedValue":  0,
                    "totalTradedVolume": 0,
                }
            except Exception as e:  # noqa: BLE001
                print(f"[constituents:{sym}] strategy2 option-chain exception "
                      f"for {sym_code}: {e}")
                return None

        # 8 concurrent workers balances speed (50 stocks would take 30-60s+
        # sequentially) against not overwhelming NSE's rate limiting. The
        # shared requests.Session's connection pool is thread-safe for
        # concurrent reads — this is a standard, well-established pattern.
        symbols = [s for s, _ in cfg["fallback_weights"]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_fetch_one, symbols))
        raw_stocks = [r for r in results if r is not None]

        if raw_stocks:
            data_quality = "fallback_quote"
            print(f"[constituents:{sym}] strategy2 option-chain fetch OK "
                  f"({len(raw_stocks)}/{len(cfg['fallback_weights'])} rows, LIVE LTP)")

    # ── Strategy 3 (was 2): market-data-pre-open — TRUE LAST RESORT ──
    # WARNING: this is PRE-MARKET AUCTION data (9:00–9:15 IST), captured
    # once at the opening auction and NEVER updated again that session.
    # Only used if both the bulk live endpoint AND individual live quotes
    # failed — using frozen data is strictly worse than no data with a
    # clear warning, which is why this now runs last instead of first.
    if not raw_stocks:
        print(f"[constituents:{sym}] strategy2 also failed — "
              f"falling back to strategy3 PRE-OPEN data (prices will be frozen at day's open!)")
        pre_open_key = {"NIFTY": "NIFTY", "BANKNIFTY": "BANKNIFTY"}.get(sym)
        if pre_open_key:
            try:
                r = fetcher.session.get(
                    "https://www.nseindia.com/api/market-data-pre-open",
                    params={"key": pre_open_key},
                    headers=h_market, timeout=12,
                )
                if r.status_code == 200:
                    for item in r.json().get("data", []):
                        meta = item.get("metadata") or {}
                        if meta.get("symbol") and meta.get("lastPrice"):
                            raw_stocks.append({
                                "symbol":        meta.get("symbol"),
                                "lastPrice":     meta.get("lastPrice"),
                                "previousClose": meta.get("previousClose"),
                                "change":        meta.get("change"),
                                "pChange":       meta.get("pChange"),
                                "totalTradedValue":  meta.get("totalTradedValue") or 0,
                                "totalTradedVolume": meta.get("totalTradedVolume") or 0,
                            })
                    if raw_stocks:
                        data_quality = "pre_open"
                        print(f"[constituents:{sym}] strategy3 PRE-OPEN data used "
                              f"({len(raw_stocks)} rows) — prices are FROZEN at day's open")
                else:
                    print(f"[constituents:{sym}] strategy3 pre-open HTTP {r.status_code}")
            except Exception as e:  # noqa: BLE001
                print(f"[constituents:{sym}] strategy3 exception: {e}")


    # ── broker feed fallback ──────────────────────────────────────────
    # Under DATA_SOURCE=fyers the NSE session may be unwarmed or blocked, but
    # the constituent list is already known from index_weights.json and the
    # broker can quote every name in it. Previously choosing a broker source
    # silently broke this widget, even though the data was in the feed.
    if not raw_stocks and _is_broker():
        try:
            _fy = _broker()
            names = list((_load_index_weights().get(sym.upper()) or {}).get("weights") or {})
            if not names:
                names = [n for n, _w in cfg["fallback_weights"]]
            q = _fy.constituent_quotes(names)
            if q:
                raw_stocks = list(q.values())
                print(f"[constituents] {sym}: {len(raw_stocks)} names from the {BROKER_NAME} feed")
        except Exception as e:  # noqa: BLE001
            print(f"[constituents] fyers fallback failed: {e}")

    if not raw_stocks:
        raise RuntimeError(
            f"No constituent data for {sym}. "
            + (f"{BROKER_NAME} returned nothing - check the token with /api/data-source."
               if _is_broker()
               else "Load an option chain first to warm the NSE session."))

    return _build_constituents_result(sym, raw_stocks, source="nse",
                                     data_quality=locals().get("data_quality", "live"))


def _stock_search(q: str) -> dict:
    """
    Return NSE symbols/names matching the query string.
    Searches the fno list + NSE equity index data.
    Results cached for 5 min to avoid repeated NSE calls.
    """
    from nse_options_strategy import API_HEADERS, NSE_OC_PAGE  # noqa: PLC0415

    # Build or refresh the symbol+name list
    now = time.time()
    sc  = _stock_symbols_cache
    if not sc["symbols"] or (now - sc["ts"]) > 300:
        symbols = []
        # Seed from fno list
        try:
            import nse_pivot_scanner as _ps  # noqa: PLC0415
            for sym in _ps.load_fno_symbols():
                symbols.append({"s": sym, "n": sym})
        except Exception:
            pass
        # Augment with NSE equity-stockIndices bulk fetch
        ftch = (
            _shared_fetcher
            if (_shared_fetcher and getattr(_shared_fetcher, "_warmed", False)
                and (now - _shared_fetcher_ts) < _SHARED_FETCHER_MAX_AGE)
            else None
        )
        if ftch:
            h = dict(API_HEADERS); h["Referer"] = NSE_OC_PAGE
            existing = {d["s"] for d in symbols}
            for idx in ("NIFTY 500", "NIFTY MIDCAP 100"):
                try:
                    r = ftch.session.get(
                        "https://www.nseindia.com/api/equity-stockIndices",
                        params={"index": idx}, headers=h, timeout=10,
                    )
                    if r.status_code == 200:
                        for item in r.json().get("data", []):
                            sym  = (item.get("symbol") or "").strip().upper()
                            name = (item.get("meta", {}) or {}).get("companyName", sym)
                            if sym and sym not in existing:
                                symbols.append({"s": sym, "n": name})
                                existing.add(sym)
                except Exception:
                    pass
        sc["symbols"] = symbols
        sc["ts"]      = now

    if not q:
        return {"results": sc["symbols"][:50]}

    # Filter: match against symbol prefix first, then substring in name
    q_up = q.upper()
    prefix = [d for d in sc["symbols"] if d["s"].startswith(q_up)]
    others = [d for d in sc["symbols"] if not d["s"].startswith(q_up)
              and (q_up in d["s"] or q_up in d["n"].upper())]
    return {"results": (prefix + others)[:50]}


# ── SCALPING TERMINAL: the engine's feed and broker, and its endpoints ───────
# nse_trade.Engine does the work (paper by default; LIVE only with
# NSE_TRADE_MODE=live AND the tab's ARM switch). These classes only connect it
# to the Zerodha adapter's live ticks and order calls.
_trade_eng = None
_trade_eng_lock = threading.Lock()


def _zmod():
    import nse_adapter_zerodha as _z
    return _z


class _ZFeed:
    """Quotes, depth, option metadata and spot for the engine - all from the
    adapter's in-memory tick store, so reading them costs no broker call."""
    @staticmethod
    def _key(inst):
        return inst if ":" in inst else "NFO:" + inst

    def quote(self, inst):
        z = _zmod()
        t = z._ticks.get(self._key(inst))
        if not t or not t.get("ltp"):
            return None
        return {"ltp": t.get("ltp"), "bid": t.get("bid") or 0, "ask": t.get("ask") or 0,
                "bid_qty": t.get("bid_qty"), "ask_qty": t.get("ask_qty"), "ts": t.get("ts") or 0}

    def depth(self, inst):
        d = _zmod()._depth.get(self._key(inst))
        return {"bids": list(d.get("bids") or []), "asks": list(d.get("asks") or [])} if d else None

    def meta(self, inst):
        m = _zmod()._meta_of.get(self._key(inst))
        return dict(m) if m else None

    def spot(self, under):
        z = _zmod()
        t = z._ticks.get(z._idx_key.get((under or "").upper()) or "")
        return float(t["ltp"]) if t and t.get("ltp") and time.time() - float(t.get("ts") or 0) < 10 else 0.0


class _ZBroker:
    def place(self, tradingsymbol, side, qty, price, tag=""):
        return _zmod().place_order(tradingsymbol, side, qty, price, tag)

    def status(self, order_id):
        return _zmod().order_status(order_id)

    def positions(self):
        return _zmod().net_positions()

    def margin(self, orders):
        return _zmod().order_margin(orders)


def _auto_ladder(sym):
    """(chain {strike: {CE, PE}} for the nearest live expiry, expiry) - memory only."""
    z = _zmod()
    spec = z._INDEX_SPEC.get((sym or "").upper())
    if not spec:
        raise ValueError(f"no mapping for {sym}")
    chains = z._opts.get((spec[2], spec[3])) or {}
    now = time.time()
    live = sorted(e for e in chains if e and z._settle_epoch(e) > now)
    if not live:
        raise ValueError(f"no live {sym} expiry in the instrument list")
    return chains[live[0]], live[0]


def _auto_chain(sym, max_age=300.0):
    """Newest cached option-chain payload of `sym` (any band) for Auto Trade's gamma filter and delta strikes.
    Memory first; only when nothing under max_age is cached does it ask _cached_chain (shared, coalesced), so
    the filter costs at most one chain build per 5 minutes and nothing while the page keeps the chain warm."""
    sym = (sym or "").upper()
    now, best = time.time(), None
    with _chain_meta_lock:
        for k, e in _chain_cache.items():
            if k.split("|", 1)[0].upper() == sym and isinstance(e.get("data"), dict) and e["data"].get("strikes") \
                    and now - e["ts"] < max_age and (best is None or e["ts"] > best["ts"]):
                best = e
    if best is not None:
        return best["data"]
    try:
        d, _m = _cached_chain(sym, None, 12, client="auto", max_age=max_age)
        return d if isinstance(d, dict) and d.get("strikes") else None
    except Exception:
        return None


def _auto_gex(sym):
    """Dealer gamma total (+ long / - short) from the cached chain, same sign rule as the GEX panel."""
    return _auto_mod.gex_total(_auto_chain(sym))


def _auto_flow(sym):
    """Near-month future's taker flow (aggressive buys / sells per minute) from the tick stream - memory only."""
    z = _zmod()
    pair = z._futures_pair((sym or "").upper())
    if not pair:
        return None
    key = pair[0][1]
    try:
        z._subscribe([key])
    except Exception:
        pass
    return z._flow_read(key)


def _auto_book(sym):
    """Grid book samples for the book-shift filter: total bid / offer of ATM +-5 round-hundred CE and PE from the
    full-mode tick stream (subscribed here, no REST call); the cached chain's totals fill any contract without ticks."""
    ladder, _exp = _auto_ladder(sym)
    spot = _ZFeed().spot(sym)
    ks = sorted(k for k in ladder if k % 100 == 0 and ladder[k].get("CE") and ladder[k].get("PE"))
    if not ks or not spot:
        return []
    i = min(range(len(ks)), key=lambda j: abs(ks[j] - spot))
    keys = [(ladder[k][t], 1 if t == "CE" else -1, k, t) for k in ks[max(0, i - 5): i + 6] for t in ("CE", "PE")]
    z = _zmod()
    try:
        z._subscribe([x[0] for x in keys])
    except Exception:
        pass
    tot = z.book_totals([x[0] for x in keys])
    chain = None
    out = []
    for inst, sg, k, t in keys:
        v = tot.get(inst)
        if v and v[0] and v[1] and (v[2] or 0) < 60:
            out.append((inst, sg, v[0], v[1]))
            continue
        if chain is None:
            chain = {r["strike"]: r for r in ((_auto_chain(sym) or {}).get("strikes") or [])}
        r = chain.get(k) or {}
        p = t.lower()
        out.append((inst, sg, r.get(p + "_tbq"), r.get(p + "_tsq")))
    return out


def _auto_pick(sym, typ, off, delta=None):
    """-> (inst, strike, atm): the contract at ATM + off points (snapped to a listed strike), nearest live expiry.
    With `delta`, the round-hundred strike whose |delta| (from the cached chain's IVs) is nearest it instead."""
    ladder, _exp = _auto_ladder(sym)
    spot = _ZFeed().spot(sym)
    if not spot:
        raise ValueError("no live index price")
    ks = sorted(k for k in ladder if ladder[k].get(typ) and k % 100 == 0)      # round-hundred strikes only, never the 50s
    if not ks:
        raise ValueError("no strikes listed")
    atm = min(ks, key=lambda k: abs(k - spot))
    if delta is not None:
        kd = _auto_mod.pick_by_delta(_auto_chain(sym), typ, float(delta))
        if kd is None:
            raise ValueError("no option chain with IVs for a delta strike")
        off = kd - atm
    k = min(ks, key=lambda x: abs(x - (atm + off)))
    inst = ladder[k][typ]
    try:
        _zmod()._subscribe([inst])
    except Exception:
        pass
    return inst, k, atm


def _auto_strikes(sym):
    """ATM and strike offsets for the tab's drop-downs (memory only)."""
    ladder, exp = _auto_ladder(sym)
    spot = _ZFeed().spot(sym)
    ks = sorted(k for k in ladder if k % 100 == 0)                          # round-hundred strikes only
    if not ks or not spot:
        return None
    atm = min(ks, key=lambda k: abs(k - spot))
    i = ks.index(atm)
    return {"atm": atm, "spot": spot, "expiry": exp,
            "list": [{"off": round(ks[j] - atm, 2), "strike": ks[j]} for j in range(max(0, i - 10), min(len(ks), i + 11))]}


# ── the trend rule, live (nse_trend.py) ──
_trend_lock = threading.Lock()
_trend_cache: dict = {}          # sym -> {"ts", "r"}
_trend_vix: dict = {}            # IST date -> the session's VIX open
_trend_logged: dict = {}         # trade id -> {"in": row, "out": row or None}; today's rows are read back on the first use
_TREND_LOG = _os.path.join(_REPLAY_DIR, "_trend_log.jsonl")


def _trend_day_vix(sym):
    day = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 19800))
    if not _trend_vix.get(day):
        d = _auto_chain(sym) or {}
        v = float(d.get("india_vix_open") or d.get("india_vix") or 0)
        if not v:
            return None
        _trend_vix.clear()
        _trend_vix[day] = v
    return _trend_vix[day]


def _trend_contract(sym, typ):
    """The option the rule was tested with (ITM points in the money) and its quote; memory only."""
    try:
        inst, k, _atm = _auto_pick(sym, typ, -_trend_mod.ITM if typ == "CE" else _trend_mod.ITM)
    except Exception:  # noqa: BLE001
        return None
    q = _ZFeed().quote(inst) or {}
    fresh = q and time.time() - float(q.get("ts") or 0) < 30
    return {"inst": inst, "strike": k, "typ": typ, "bid": q.get("bid") if fresh else None, "ask": q.get("ask") if fresh else None}


def _trend_quotes(sym, side):
    """What goes in the forward log at an entry: the tested contract, and the ATM pair of a synthetic future."""
    q = _trend_contract(sym, "CE" if side > 0 else "PE")
    if q:
        q["syn"] = []
        for typ in ("CE", "PE"):
            try:
                inst, k, _atm = _auto_pick(sym, typ, 0)
                x = _ZFeed().quote(inst) or {}
                q["syn"].append({"inst": inst, "strike": k, "typ": typ, "bid": x.get("bid"), "ask": x.get("ask")})
            except Exception:  # noqa: BLE001
                continue
    return q


def _trend_net(legs, lot):
    """Net points of [(sign, entry quote, exit quote)] at real bid / ask after charges, or None with a price missing."""
    net = 0.0
    for w, a, b in legs:
        o, c = (a.get("ask"), b.get("bid")) if w > 0 else (a.get("bid"), b.get("ask"))
        if not o or not c:
            return None
        net += w * (c - o) - _trade_mod.est_charges((o if w > 0 else c) * lot, (c if w > 0 else o) * lot, 2) / lot
    return round(net, 2)


def _trend_read(sym):
    """nse_trend.read on Kite's 1-minute bars, worked out once per closed minute. Completed sessions cost one history call
    per index a day; today's bars at most one per index a minute (REST, because the rule was tested on Kite's own bars)."""
    sym = (sym or "").upper()
    if sym not in _trend_mod.PAIR:
        return {"ok": False, "msg": "tested on NIFTY and BANKNIFTY only"}
    if RUN_DATA_SOURCE != "zerodha":
        return {"ok": False, "msg": "needs the Zerodha feed"}
    with _trend_lock:
        now = time.time()
        g = time.gmtime(now + 19800)
        mins = g.tm_hour * 60 + g.tm_min
        hit = _trend_cache.get(sym)
        if hit:
            if hit["r"].get("bar") == now // 60 * 60 - 60:
                return hit["r"]
            if now - hit["ts"] < (5 if g.tm_wday < 5 and 0 <= mins - _trend_mod.OPEN <= _trend_mod.EXIT + 3 else 300):
                return hit["r"]
        z = _zmod()
        bars, other = (z.fetch_bars(s, 1, back_days=30, sessions=16) for s in (sym, _trend_mod.PAIR[sym]))
        r = _trend_mod.read(bars, other, _trend_day_vix(sym), now)
        r["sym"] = sym
        _trend_cache[sym] = {"ts": now, "r": r}
        return r


def _trend_load_log(path=None):
    """Rows of the forward log by trade id."""
    out = {}
    try:
        with open(path or _TREND_LOG, encoding="utf-8") as fh:
            for ln in fh:
                try:
                    x = json.loads(ln)
                    out.setdefault(x["id"], {"in": None, "out": None})[x["k"]] = x
                except (ValueError, KeyError, TypeError):
                    continue
    except OSError:
        pass
    return out


def _trend_log(sym, r, now=None, path=None, quotes=None, quote=None):
    """Write down every entry and exit of the live rule when it happens, with the contract's real bid and ask: the only
    test on data nobody had seen when the rule was chosen. A trade first seen over 90 s late (a restart) gets no quote."""
    now, quotes, quote = now or time.time(), quotes or _trend_quotes, quote or _ZFeed().quote
    if not _trend_logged:
        _trend_logged.update(_trend_load_log(path))
        _trend_logged.setdefault("", {"in": 1, "out": 1})
    rows = []
    day = time.strftime("%Y-%m-%d", time.gmtime(now + 19800))
    for t in r.get("trades") or []:
        tid = f"{day}|{sym}|{t['m']}|{t['side']}"
        e = _trend_logged.setdefault(tid, {"in": None, "out": None})
        if e["in"] is None:
            q = quotes(sym, t["side"]) if now - t["t"] < 90 else None
            e["in"] = {"k": "in", "id": tid, "sym": sym, "side": t["side"], "t": t["t"], "seen": round(now, 1), "votes": t["votes"],
                       "spot": r.get("close"), "sigma": round(r.get("sigma") or 0, 1), "q": q}
            rows.append(e["in"])
        q0 = (e["in"] or {}).get("q")
        if "x" in t and e["out"] is None and q0 and "xq" not in e and now - t["xt"] < 90:
            # the fill is the next bar's open, known only a minute later: take the quotes when the exit is decided
            e["xq"] = {x["inst"]: {k: (quote(x["inst"]) or {}).get(k) for k in ("bid", "ask")} for x in [q0] + (q0.get("syn") or [])}
        if "x" in t and e["out"] is None and t.get("out") is not None:
            o = {"k": "out", "id": tid, "t": t["xt"], "seen": round(now, 1), "why": t["why"], "px": t["px"], "out": t["out"], "pts": t["pts"]}
            if e.get("xq"):
                lot, syn = 2 * (_auto_lot(sym) or 1), q0.get("syn") or []
                o["q"] = e["xq"]
                o["opt_net"] = _trend_net([(1, q0, o["q"][q0["inst"]])], lot)
                if len(syn) == 2:
                    o["syn_net"] = _trend_net([(1 if (x["typ"] == "CE") == (t["side"] > 0) else -1, x, o["q"][x["inst"]]) for x in syn], lot)
            e["out"] = o
            rows.append(o)
    if rows:
        with open(path or _TREND_LOG, "a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(x, default=str) + "\n" for x in rows)
    return rows


def _auto_lot(sym):
    try:
        return int((_ZFeed().meta(_auto_pick(sym, "CE", 0)[0]) or {}).get("lot") or 0)
    except Exception:  # noqa: BLE001
        return 0


def _trend_record(sym):
    """What the live rule has done since it went in: trades, win rate, index points, option points after costs."""
    done = [e["out"] for k, e in list((_trend_logged or _trend_load_log()).items())
            if k.split("|")[1:2] == [sym] and isinstance(e.get("out"), dict) and e["out"].get("pts") is not None]
    opt = [x["opt_net"] for x in done if x.get("opt_net") is not None]
    syn = [x["syn_net"] for x in done if x.get("syn_net") is not None]
    n = len(done)

    def avg_se(v):      # mean and its standard error (None under 2 trades)
        if not v:
            return None, None
        m = sum(v) / len(v)
        se = (sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) ** 0.5 if len(v) > 1 else None
        return round(m, 1), (round(se, 1) if se is not None else None)
    pa, ps = avg_se([x["pts"] for x in done])
    oa, os_ = avg_se(opt)
    sa, ss = avg_se(syn)
    first = min((k.split("|")[0] for k, e in (_trend_logged or {}).items() if k and k.split("|")[1:2] == [sym]), default=None)
    return {"n": n, "win": round(100 * sum(x["pts"] > 0 for x in done) / n) if n else None,
            "pts": round(sum(x["pts"] for x in done), 1), "opt_n": len(opt), "opt_pts": round(sum(opt), 1), "syn_n": len(syn), "syn_pts": round(sum(syn), 1),
            "pts_avg": pa, "pts_se": ps, "opt_avg": oa, "opt_se": os_, "syn_avg": sa, "syn_se": ss, "goal": 100, "since": first}


def _trend_loop():
    """Every minute of the session, a few seconds after the bar closes: read both indices and log entries and exits."""
    while True:
        try:
            now = time.time()
            g = time.gmtime(now + 19800)
            mins = g.tm_hour * 60 + g.tm_min
            if g.tm_wday < 5 and 556 + _trend_mod.START <= mins <= 918:
                for sym in _trend_mod.PAIR:
                    r = _trend_read(sym)
                    if r.get("ok"):
                        _trend_log(sym, r)
        except Exception as e:  # noqa: BLE001
            print(f"[trend] {type(e).__name__}: {e}")
        now = time.time()
        nxt = [now // 60 * 60 + s for s in (4, 20, 40, 64)]          # Kite's newest bar can lag the minute by a few seconds
        time.sleep(max(1.0, next(x for x in nxt if x > now + 0.5) - now))


def _trend_payload(sym):
    r = dict(_trend_read(sym))
    if r.get("ok"):
        r["contracts"] = {t: _trend_contract(r["sym"], t) for t in ("CE", "PE")}
        r["record"], r["tested"], r["names"] = _trend_record(r["sym"]), _trend_mod.TESTED[r["sym"]], _trend_mod.NAMES
    return r


# ── the engine's events on the phone ──
# Stops, targets and the square-off run on the server, so what they do must reach you without the page open: exits, failed
# exits, refusals of live orders, halts, the kill switch, waiting orders, and a held contract without a live price. Sent to
# Telegram from alert_config.json (enabled, telegram_token, telegram_chat_id); "trade_events": true (paper and live),
# "live" (live only) or false. No broker call; queued, batched and sent off the engine's thread.
_tn_q = None
_tn_lock = threading.Lock()


def _trade_note(row):
    """One engine journal row -> a line for the phone, or None for rows you saw yourself (manual entries, prompts)."""
    import html as _html
    ev, mode = row.get("ev"), row.get("mode")
    tag = "LIVE" if mode == "live" else "paper"
    nm = lambda i: str(i or "").replace("NFO:", "")      # noqa: E731
    rs = lambda v: f"₹{v:+,.0f}" if isinstance(v, (int, float)) else ""      # noqa: E731
    if ev == "fill" and row.get("why"):
        net = row.get("net")
        icon = "✅" if isinstance(net, (int, float)) and net > 0 else "🔻"
        out = f"{icon} [{tag}] {row['why']}: {'sold' if row.get('side') == 'SELL' else 'covered'} {row.get('qty')} {nm(row.get('inst'))} @ {row.get('price')} · net {rs(net)}"
    elif ev == "fill":
        if (row.get("src") or "manual") == "manual":
            return None
        out = f"🟢 [{tag}] {row.get('src')} entry: {'bought' if row.get('side') == 'BUY' else 'sold'} {row.get('qty')} {nm(row.get('inst'))} @ {row.get('price')}"
    elif ev == "exit_failed":
        out = f"🛑 [{tag}] EXIT FAILED {nm(row.get('inst'))} ({row.get('why')}): {row.get('msg')}. The position is still open."
    elif ev == "reject":
        if mode != "live":
            return None
        out = f"⚠️ [{tag}] order refused: {row.get('msg')}"
    elif ev == "halt":
        out = f"🛑 [{tag}] HALTED: {row.get('why')}"
    elif ev == "kill":
        out = f"⛔ [{tag}] kill switch {'ON' if row.get('on') else 'off'}" + (f" ({row['why']})" if row.get("why") else "") + (" · flattening" if row.get("flatten") else "")
    elif ev == "pending_done":
        out = f"⏱ [{tag}] waiting order {'sent' if row.get('ok') else 'NOT sent'}: {row.get('msg')}"
    elif ev == "group_exit":
        out = f"{'✅' if (row.get('pnl') or 0) > 0 else '🔻'} [{tag}] structure closed ({row.get('why')}) {rs(row.get('pnl'))}"
    elif ev == "stale":
        out = f"📡 [{tag}] no live price for {nm(row.get('inst'))} for {row.get('secs')} s: its stop and target cannot fire"
    elif ev == "fresh":
        out = f"📡 [{tag}] live price back for {nm(row.get('inst'))} after {row.get('secs')} s"
    else:
        return None
    return _html.escape(out, quote=False)


def _trade_notify(row):
    """Engine.on_event: format and queue, never block the engine."""
    global _tn_q
    try:
        msg = _trade_note(row)
        if not msg:
            return
        with _tn_lock:
            if _tn_q is None:
                import queue as _queue
                _tn_q = _queue.Queue(maxsize=500)
                threading.Thread(target=_tn_worker, name="trade-notify", daemon=True).start()
        _tn_q.put_nowait((msg, row.get("mode")))
    except Exception:  # noqa: BLE001
        pass


def _tn_worker():
    """Batch what arrives within 2 s into one message (Telegram allows about one a second per chat)."""
    import queue as _queue
    while True:
        batch = [_tn_q.get()]
        end = time.time() + 2.0
        while time.time() < end:
            try:
                batch.append(_tn_q.get(timeout=max(0.05, end - time.time())))
            except _queue.Empty:
                break
        try:
            cfg = nse_alerts.load_config()
            chat, want = cfg.get("telegram_chat_id") or cfg.get("chat_id"), cfg.get("trade_events", True)
            lines = [m for m, mode in batch if want is True or (want == "live" and mode == "live")]
            if lines and cfg.get("enabled") and cfg.get("telegram_token") and chat:
                for i in range(0, len(lines), 30):
                    nse_alerts.send_telegram_message(cfg["telegram_token"], chat, "\n".join(lines[i:i + 30]))
                    time.sleep(1.2)
        except Exception as e:  # noqa: BLE001
            print(f"[trade-notify] {type(e).__name__}: {e}")


def _trade_history(days=30, jdir=None, today=None):
    """Closed round trips from the engine's journal (trade_log/<day>.jsonl), newest day last. Days journalled before the
    full 'trade' row existed are rebuilt from their fills (no R, MFE or slippage there)."""
    import datetime as _dt
    jdir = jdir or _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "trade_log")
    today = today or time.strftime("%Y-%m-%d", time.gmtime(time.time() + 19800))
    first = (_dt.date.fromisoformat(today) - _dt.timedelta(days=max(0, int(days) - 1))).isoformat() if days else "0000"
    out, nd = [], 0
    try:
        names = sorted(f for f in _os.listdir(jdir) if f.endswith(".jsonl") and first <= f[:10] <= today)
    except OSError:
        names = []
    for fn in names:
        day, rows = fn[:10], []
        try:
            with open(_os.path.join(jdir, fn), encoding="utf-8") as fh:
                for ln in fh:
                    try:
                        rows.append(json.loads(ln))
                    except ValueError:
                        continue
        except OSError:
            continue
        full = [r for r in rows if r.get("ev") == "trade"]
        if full:
            got = [dict(r, day=day) for r in full]
        else:
            got, ent = [], {}
            for r in rows:
                if r.get("ev") != "fill":
                    continue
                if not r.get("why"):
                    ent.setdefault(r.get("inst"), []).append(dict(r, left=r.get("qty") or 0))
                    continue
                q_ = ent.get(r.get("inst")) or []
                e = next((x for x in q_ if x["left"] > 0), q_[-1] if q_ else None)      # first in, first out
                if e:
                    e["left"] -= r.get("qty") or 0
                inst, gross, net = str(r.get("inst") or ""), r.get("gross"), r.get("net")
                got.append({"t": r.get("t"), "day": day, "mode": r.get("mode"), "inst": inst, "typ": inst[-2:] if inst[-2:] in ("CE", "PE") else None,
                            "side": "long" if r.get("side") == "SELL" else "short", "role": (e or {}).get("role") or "main", "qty": r.get("qty"),
                            "exit": r.get("price"), "avg": (e or {}).get("price"), "gross": gross, "net": net,
                            "fee": round(gross - net, 2) if isinstance(gross, (int, float)) and isinstance(net, (int, float)) else 0,
                            "why": r.get("why"), "src": (e or {}).get("src"), "tag": (e or {}).get("tag") or "",
                            "opened": (e or {}).get("t"), "held_s": round(r["t"] - e["t"]) if e and r.get("t") else None})
        if got:
            nd += 1
            out.extend(got)
    return {"trades": out, "days": nd, "from": first, "to": today}


# Phone price alerts (nse_price_alerts.py): the index and any CE / PE strike, checked on every stream tick by the
# adapter's price hook, sent at once to ntfy and / or Telegram. Kite stream only; no REST call for a streaming contract.
_pa_obj = None
_pa_lock = threading.Lock()
_pa_loop_on = {"v": False}


def _pa():
    global _pa_obj
    if _pa_obj is None:
        with _pa_lock:
            if _pa_obj is None:
                import nse_price_alerts as _npa
                pa = _npa.PriceAlerts()
                pa.channels = _npa.Channels(nse_alerts.load_config,
                                            lambda: nse_alerts.load_config().get("ntfy_url") or pa.ntfy_url)
                pa._send = pa.channels.send
                _pa_obj = pa
    return _pa_obj


def _pa_label(sym, typ, expiry="", strike=None):
    if typ == "IDX":
        return {"NIFTY": "NIFTY 50", "BANKNIFTY": "NIFTY BANK"}.get(sym, sym)
    import datetime as _dt
    try:
        d = _dt.date.fromisoformat(expiry).strftime("%-d %b")
    except ValueError:
        d = expiry
    if typ == "FUT":
        return f"{sym} FUT {d}"
    k = float(strike or 0)
    return f"{sym} {int(k) if k == int(k) else k} {typ} {d}"


def _pa_tick_loop():
    """Every 20 s: hook the stream, keep armed contracts streaming (no REST), retire expired ones, and keep the
    phone channels' HTTPS connections warm during the session."""
    last_warm = 0.0
    while True:
        try:
            pa = _pa()
            g = time.gmtime(time.time() + 19800)
            mins = g.tm_hour * 60 + g.tm_min
            pa.expire(time.strftime("%Y-%m-%d", g), mins)
            keys = pa.armed_keys()
            if keys and RUN_DATA_SOURCE == "zerodha":
                z = _zmod()
                if getattr(z, "_price_hook", None) is None:
                    z.set_price_hook(pa.on_tick)
                z.alert_watch(keys, price=False)
                if g.tm_wday < 5 and 540 <= mins < 940 and time.time() - last_warm > 120:
                    last_warm = time.time()
                    pa.channels.warm()
        except Exception as e:  # noqa: BLE001
            print(f"[price-alerts] {type(e).__name__}: {e}")
        time.sleep(20)


def _pa_start():
    if RUN_DATA_SOURCE != "zerodha" or _pa_loop_on["v"]:
        return
    _pa_loop_on["v"] = True
    try:
        _zmod().set_price_hook(_pa().on_tick)
    except Exception as e:  # noqa: BLE001
        print(f"[price-alerts] hook not set: {e}")
    try:
        _tg_bot().start()                      # phone commands: polls Telegram, answers only your chat id
    except Exception as e:  # noqa: BLE001
        print(f"[tg-bot] not started: {e}")
    threading.Thread(target=_pa_tick_loop, name="price-alerts-keep", daemon=True).start()


def _pa_get(path, qs):
    """GET /api/palerts[/contracts|/quote]."""
    if path == "/api/palerts":
        pa = _pa()
        _pa_start()
        return {"alerts": pa.view(), "channels": pa.channels.status(), "stream": RUN_DATA_SOURCE == "zerodha", "now": time.time()}
    if RUN_DATA_SOURCE != "zerodha":
        return {"error": "price alerts need DATA_SOURCE=zerodha (the Kite stream)"}
    sym = (qs.get("sym", ["NIFTY"])[0] or "NIFTY").upper()
    if sym not in ("NIFTY", "BANKNIFTY"):
        return {"error": "NIFTY or BANKNIFTY"}
    z = _zmod()
    if path == "/api/palerts/contracts":
        return z.alert_contracts(sym) or {"error": "instrument list not available (Kite not connected?)"}
    if path == "/api/palerts/quote":
        typ = (qs.get("typ", ["IDX"])[0] or "IDX").upper()
        exp, k = qs.get("expiry", [""])[0], float(qs.get("strike", ["0"])[0] or 0)
        key = z.alert_key(sym, typ, exp, k)
        if not key:
            return {"error": "not listed"}
        return {"key": key, "label": _pa_label(sym, typ, exp, k), "ltp": (z.alert_watch([key]) or {}).get(key)}
    return {"error": "unknown"}


def _pa_add_body(body):
    """Add one alert from the page (sym / typ / expiry / strike, or the chart's key) or the phone bot. (HTTP status, reply)."""
    if RUN_DATA_SOURCE != "zerodha":
        return 200, {"ok": False, "msg": "price alerts need DATA_SOURCE=zerodha (the Kite stream)"}
    pa, z = _pa(), _zmod()
    if body.get("key"):                         # from the chart's +: whatever is charted (index, option, future)
        import re as _re_pa
        if not _re_pa.match(r"^(NFO:|NSE:)?[A-Z0-9 ]{3,30}$", str(body["key"])):
            return 400, {"ok": False, "msg": "bad instrument"}
        m = z.alert_meta(str(body["key"]))
        if not m:
            return 200, {"ok": False, "msg": "alerts cover the indices and their options and futures"}
        key, sym, typ, exp, k = m["key"], m["sym"], m["typ"], m["expiry"], m["strike"]
    else:
        sym, typ = str(body.get("sym") or "").upper(), str(body.get("typ") or "IDX").upper()
        if sym not in ("NIFTY", "BANKNIFTY") or typ not in ("IDX", "CE", "PE"):
            return 400, {"ok": False, "msg": "bad index or contract type"}
        exp = str(body.get("expiry") or "") if typ != "IDX" else ""
        try:
            k = float(body.get("strike") or 0) if typ != "IDX" else None
        except (TypeError, ValueError):
            return 400, {"ok": False, "msg": "bad strike"}
        if typ != "IDX" and not exp:            # the phone: the current expiry
            c = z.alert_contracts(sym) or {}
            if not c.get("expiries"):
                return 200, {"ok": False, "msg": "instrument list not available (Kite not connected?)"}
            exp = c["expiries"][0]
            if k not in (c.get("strikes") or {}).get(exp, []):
                return 200, {"ok": False, "msg": f"{sym} {int(k) if k == int(k) else k} {typ} is not listed for {_pa_label(sym, 'FUT', exp).split(' FUT ')[-1]}"}
        key = z.alert_key(sym, typ, exp, k or 0)
    if not key:
        return 200, {"ok": False, "msg": "that contract is not listed"}
    ltp = (z.alert_watch([key]) or {}).get(key)
    if getattr(z, "_price_hook", None) is None:
        z.set_price_hook(pa.on_tick)
    return 200, pa.add(key, _pa_label(sym, typ, exp, k), str(body.get("cond") or "auto"), body.get("price"), ltp=ltp,
                       note="".join(ch for ch in str(body.get("note") or "")[:120] if ch.isprintable()), sym=sym, typ=typ, expiry=exp, strike=k)


def _pa_rearm(aid):
    pa = _pa()
    r0 = next((x for x in pa.view() if x.get("id") == aid), None)
    ltp = None
    if r0 and RUN_DATA_SOURCE == "zerodha":
        try:
            ltp = (_zmod().alert_watch([r0["key"]]) or {}).get(r0["key"])
        except Exception:  # noqa: BLE001
            ltp = None
    return pa.rearm(aid, ltp)


_tg_bot_obj = None


def _tg_status():
    z, pa = _zmod(), _pa()
    st = z.status() if RUN_DATA_SOURCE == "zerodha" else {}
    ik = (getattr(z, "_idx_key", {}) or {}).get("NIFTY")
    t = ((getattr(z, "_ticks", {}) or {}).get(ik) or {}).get("ts") if ik else None
    tok = st.get("token") or {}
    eng = _trade_engine()
    today = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 19800))
    rows = pa.view()
    ch = pa.channels.status()
    return {"streaming": bool(st.get("streaming")), "tick_age": (time.time() - t) if t else None,
            "token": (f"valid, {tok.get('expires_in_h')} h left" if tok.get("valid") else tok.get("reason") or "–"),
            "mode": (eng.cfg.mode.upper() + (" · kill switch ON" if eng.kill else "") + (" · halted" if eng.halt else "")) if eng else "engine off",
            "armed": sum(1 for r in rows if r.get("state") == "armed"),
            "fired_today": sum(1 for r in rows if r.get("fired_at") and time.strftime("%Y-%m-%d", time.gmtime(r["fired_at"] + 19800)) == today),
            "channels": " · ".join(k for k in ("telegram", "ntfy") if ch[k]["on"]) or "none"}


def _tg_kill():
    eng = _trade_engine()
    if eng is None:
        return {"ok": False, "msg": "the Scalping engine is not running"}
    return eng.set_kill(True, flatten=False, why="phone (/kill)")


def _tg_chart(sp):
    """/chart: one session of candles as a PNG (nse_tgchart.py). Bars from the adapter's cache shared with the Scalper
    chart (completed sessions once a day, today's at most every 15 s): at most one history call."""
    if RUN_DATA_SOURCE != "zerodha":
        return {"msg": "charts need DATA_SOURCE=zerodha"}
    import nse_tgchart as _ntc
    z, pa, sym, typ, tf = _zmod(), _pa(), sp["sym"], sp["typ"], int(sp.get("tf") or 1)
    if typ == "IDX":
        fkey, akey, exp, k = sym, z.alert_key(sym, "IDX"), "", None
    else:
        c = z.alert_contracts(sym) or {}
        if not c.get("expiries"):
            return {"msg": "instrument list not available (Kite not connected?)"}
        exp, k = c["expiries"][0], float(sp["strike"])
        if k not in (c.get("strikes") or {}).get(exp, []):
            return {"msg": f"{sym} {int(k)} {typ} is not listed for the current expiry"}
        fkey = akey = z.alert_key(sym, typ, exp, k)
    title = _pa_label(sym, typ, exp, k)
    try:
        bars = z.fetch_bars(fkey, tf, back_days=7, sessions=2)
    except Exception as e:  # noqa: BLE001
        return {"msg": f"candles unavailable: {type(e).__name__}"}
    if not bars:
        return {"msg": "no candles yet"}
    D = 86400
    days = sorted({(b["t"] + 19800) // D for b in bars})
    last = [b for b in bars if (b["t"] + 19800) // D == days[-1]]
    prevs = [b for b in bars if (b["t"] + 19800) // D == days[-2]] if len(days) > 1 else []
    vw = _auto_mod.vwap_bands(last)[0] if typ == "IDX" else None
    lines = []
    today = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 19800))
    for r in pa.view():
        if r.get("key") != akey:
            continue
        if r.get("state") == "armed":
            lines.append({"price": r["price"], "label": f"🔔 {_ntc_cond(r['cond'])}" + (f" · {r['note'][:30]}" if r.get("note") else ""), "col": _ntc.AMB})
        elif r.get("state") == "fired" and r.get("fired_at") and time.strftime("%Y-%m-%d", time.gmtime(r["fired_at"] + 19800)) == today:
            lines.append({"price": r["price"], "label": f"🔔✓ fired {time.strftime('%H:%M', time.gmtime(r['fired_at'] + 19800))}", "col": _ntc.DIM, "dash": "2 5"})
    eng = _trade_engine()
    if eng is not None and typ != "IDX":
        for p_ in (eng.state().get("positions") or []):
            if ("NFO:" + str(p_.get("inst") or "").replace("NFO:", "")) != akey:
                continue
            lines.append({"price": p_["avg"], "label": f"entry {p_.get('side')} {p_.get('qty')}", "col": "#2563eb", "dash": "1 0"})
            if p_.get("eff_sl"):
                lines.append({"price": p_["eff_sl"], "label": "stop", "col": _ntc.DN, "dash": "1 0"})
            if (p_.get("exits") or {}).get("tp"):
                lines.append({"price": p_["exits"]["tp"], "label": "target", "col": _ntc.UP, "dash": "1 0"})
    png = _ntc.svg_to_png(_ntc.chart_svg(last, title, tf, prev_close=prevs[-1]["c"] if prevs else None, vwap=vw, lines=lines))
    if not png:
        return {"msg": "the picture needs macOS Quick Look (qlmanage)"}
    return {"png": png, "caption": f"{title} · {tf} min" + ("" if days[-1] == (time.time() + 19800) // D else " · last session")}


def _ntc_cond(c):
    return {">=": "rises to", "<=": "falls to", "x": "crosses"}.get(c, "")


def _tg_bot():
    """The phone bot (nse_tgbot.py): alerts and read-only commands, plus /kill with the PIN. Your chat id only."""
    global _tg_bot_obj
    if _tg_bot_obj is None:
        import nse_tgbot as _ntb
        pa = _pa()
        eng_state = lambda: (_trade_engine().state() if _trade_engine() is not None else None)        # noqa: E731
        _tg_bot_obj = _ntb.TgBot(nse_alerts.load_config, {
            "alert_add": lambda sp: _pa_add_body({"sym": sp["sym"], "typ": sp["typ"], "strike": sp["strike"], "cond": sp["cond"],
                                                  "price": sp["price"], "note": sp["note"]})[1],
            "alerts": pa.view, "delete": pa.delete, "rearm": _pa_rearm, "state": eng_state, "status": _tg_status, "kill": _tg_kill, "chart": _tg_chart})
    return _tg_bot_obj


def _pa_post(h, path, body):
    """POST /api/palerts/{add,del,test,ntfy}: same-origin page only (Origin check + X-Trade-Intent)."""
    why = _trade_guard(h, False) or (None if h.headers.get("X-Trade-Intent") == "1" else "missing X-Trade-Intent header")
    if why:
        h._send_json({"ok": False, "msg": why}, status=403)
        return
    pa = _pa()
    _pa_start()
    act = path[len("/api/palerts/"):]
    if act == "add":
        st, r = _pa_add_body(body)
        h._send_json(r, status=st)
        return
    if act == "del":
        h._send_json({"ok": True, "n": pa.delete(str(body.get("id") or ""))})
        return
    if act == "rearm":
        h._send_json(_pa_rearm(str(body.get("id") or "")))
        return
    if act == "test":
        res = pa.channels.send("Test alert", f"1OPTIONS phone alert test · {time.strftime('%H:%M:%S', time.gmtime(time.time() + 19800))}")
        h._send_json({"ok": bool(res) and all(v.get("ok") for v in res.values()), "res": res,
                      "msg": "" if res else "no channel is set up"})
        return
    if act == "telegram":
        st = pa.channels.status()["telegram"]
        if st.get("env"):
            h._send_json({"ok": False, "msg": "Telegram is set by NSE_TELEGRAM_TOKEN / NSE_TELEGRAM_CHAT_ID in the env file: change it there"})
            return
        if body.get("off"):
            nse_alerts.save_config_keys({"telegram_token": "", "telegram_chat_id": "", "telegram_bot": ""})
            h._send_json({"ok": True, "channels": pa.channels.status()})
            return
        tok = str(body.get("token") or "").strip()
        r = nse_alerts.telegram_find_chat(tok)
        lp = getattr(_tg_bot_obj, "last_private", None)
        if not r.get("ok") and r.get("bot") and lp and lp.get("tok") == tok and time.time() - lp.get("t", 0) < 900:
            r = {"ok": True, "bot": r["bot"], "chat_id": lp["id"], "name": lp.get("name", "")}      # the bot loop read your 'hi' first
        if not r.get("ok"):
            h._send_json({"ok": False, "msg": r.get("msg"), "bot": r.get("bot", "")})
            return
        nse_alerts.save_config_keys({"enabled": True, "telegram_token": tok, "telegram_chat_id": r["chat_id"], "telegram_bot": r["bot"]})
        sent = nse_alerts.send_telegram_message(tok, r["chat_id"], "✅ 1OPTIONS connected: price alerts and trade events will arrive here.")
        h._send_json({"ok": True, "bot": r["bot"], "name": r.get("name", ""), "sent": sent, "channels": pa.channels.status()})
        return
    if act == "ntfy":
        if body.get("off"):
            pa.ntfy_off()
        else:
            pa.ntfy_new()
        h._send_json({"ok": True, "channels": pa.channels.status()})
        return
    h._send_json({"ok": False, "msg": "unknown"}, status=404)


def _trade_engine():
    """The one engine, built on first use. None unless DATA_SOURCE=zerodha."""
    global _trade_eng
    if _trade_eng is not None:
        return _trade_eng
    if RUN_DATA_SOURCE != "zerodha":
        return None
    with _trade_eng_lock:
        if _trade_eng is None:
            cfg = _trade_mod.Config()
            eng = _trade_mod.Engine(_ZFeed(), _ZBroker(), cfg,
                                    journal_dir=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "trade_log"))
            eng.on_event = _trade_notify                  # exits, refusals, halts and stale prices to the phone (alert_config.json)
            eng.start()
            try:
                _auto_mod.BF.update(_auto_mod.bf_from_html(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "nse_dashboard.html")))       # book-shift maths follows the dashboard's _BF
            except Exception as e:  # noqa: BLE001
                print(f"[auto] _BF not read from the dashboard ({e}); using the built-in copy")
            eng.auto = _auto_mod.AutoTrader(eng, lambda sym, tf: _zmod().fetch_bars(sym, tf), _auto_pick, _auto_strikes,
                                            gex_fn=_auto_gex, book_fn=_auto_book, chain_fn=_auto_chain, flow_fn=_auto_flow,
                                            trend_fn=_trend_read)
            eng.auto.start()
            _trade_eng = eng
            print(f"[trade] Scalping engine ready - {cfg.mode.upper()} mode"
                  + ("" if cfg.mode == "paper" else " (orders go to Zerodha once ARMed in the tab)")
                  + "; no size or risk limits (every order goes out as pressed)")
    return _trade_eng


_TRADE_KEYS = ("sl_pts", "tp_pts", "tp1_pts", "tp1_pct", "trail_pts", "be_pts", "sl", "tp", "tp1", "u_stop", "u_target", "time_stop_s")


def _trade_exits(raw) -> dict:
    out = {}
    for k in _TRADE_KEYS:
        if isinstance(raw, dict) and k in raw:
            try:
                v = float(raw[k] or 0)
            except (TypeError, ValueError):
                continue
            if v == v and abs(v) < 1e9 and v >= 0:
                out[k] = v
    return out


def _trade_num(v) -> float:
    try:
        x = float(v or 0)
    except (TypeError, ValueError):
        return 0.0
    return x if (x == x and 0 <= x < 1e9) else 0.0


_margin_cache: dict = {}


def _trade_margin(eng, body: dict) -> dict:
    """What the broker would block for this order (all legs together). One broker call,
    made only when asked, cached for 20 s per identical request."""
    import re as _re_m
    legs = body.get("legs") if isinstance(body.get("legs"), list) else [{"inst": body.get("inst"), "side": body.get("side")}]
    lots = body.get("lots")
    if not isinstance(lots, int) or isinstance(lots, bool) or not 1 <= lots <= 50:
        return {"ok": False, "msg": "lots must be a whole number"}
    orders = []
    for lg in legs[:4]:
        inst = str((lg or {}).get("inst") or "")
        if not _re_m.match(r"^(NFO:)?[A-Z0-9]{8,30}$", inst):
            return {"ok": False, "msg": "bad instrument"}
        meta, q = eng.feed.meta(inst), eng.feed.quote(inst)
        if not meta or not q:
            return {"ok": False, "msg": "no quote for " + inst.split(":")[-1]}
        sd = "SELL" if str((lg or {}).get("side") or "BUY").upper().startswith("S") else "BUY"
        px = (q.get("bid") if sd == "SELL" else q.get("ask")) or q.get("ltp")
        orders.append({"tradingsymbol": meta.get("ts") or inst.split(":")[-1], "side": sd, "qty": lots * int(meta["lot"]), "price": px})
    key = repr(sorted((o["tradingsymbol"], o["side"], o["qty"]) for o in orders))
    hit = _margin_cache.get(key)
    if hit and time.time() - hit[0] < 20:
        return dict(hit[1], cached=True)
    if not eng.broker:
        return {"ok": False, "msg": "no broker connection"}
    try:
        m = eng.broker.margin(orders)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "msg": f"margin check failed: {type(e).__name__}: {str(e)[:120]}"}
    out = {"ok": True, "msg": f"margin Rs {m['required']:,.0f}", "required": m["required"], "initial": m["initial"]}
    _margin_cache[key] = (time.time(), out)
    if len(_margin_cache) > 40:
        _margin_cache.clear()
    return out


# ── Pro gauge (nse_pro_live) and pre-trade risk (nse_span): information only. Reads the cached chain, the minute
# tick archive, the trade engine's in-memory quotes and archive/; never a broker call, never an order.
_PRO_INDEX = {"NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank", "FINNIFTY": "Nifty Financial Services", "MIDCPNIFTY": "Nifty Midcap Select"}
_pro_daily_cache: dict = {}


def _pro_daily(sym: str):
    """(daily rows, 1-day historical scenarios) for the index, re-read when archive/index_daily.csv changes."""
    import nse_archive
    import nse_span
    p = _os.path.join(_DATA_ROOT, "archive", "index_daily.csv")
    mt = _os.path.getmtime(p) if _os.path.exists(p) else None
    hit = _pro_daily_cache.get(sym)
    if hit and hit[0] == mt:
        return hit[1], hit[2]
    rows = nse_archive.nifty_vix_daily(_DATA_ROOT, _PRO_INDEX.get(sym, "Nifty 50")) if mt else []
    scen = nse_span.historical_scenarios(rows)
    _pro_daily_cache[sym] = (mt, rows, scen)
    return rows, scen


def _pro_chain(sym: str):
    """The newest cached near-expiry chain for sym, or None. Never fetches."""
    best = None
    with _chain_meta_lock:
        for k, e in _chain_cache.items():
            if k.startswith(f"{sym}|near|") and isinstance(e, dict) and (best is None or e.get("ts", 0) > best.get("ts", 0)):
                best = e
    return (best or {}).get("data") or None


def _pro_risk_legs(items, chain=None):
    """items [(inst, BUY/SELL, lots)] -> (nse_span legs, under, lot, spot, atm_iv) from the engine's memory, or a message."""
    import nse_span
    eng = _trade_eng                    # never builds the engine (that would start Auto Trade); the Scalper tab does
    if eng is None:
        return "the Scalping engine is not running"
    legs, under, lot = [], None, None
    for inst, side, lots in items:
        meta, q = eng.feed.meta(inst), (eng.feed.quote(inst) or {})
        if not meta or meta.get("typ") not in ("CE", "PE"):
            return "no contract data for " + str(inst).split(":")[-1]
        under, lot = meta.get("under"), int(meta.get("lot") or 0)
        bid, ask, ltp = q.get("bid") or 0, q.get("ask") or 0, q.get("ltp") or 0
        px = (bid + ask) / 2 if bid and ask else ltp
        try:
            dte = max((_zmod()._settle_epoch(str(meta.get("expiry"))) - time.time()) / 86400.0, 1 / 24)
        except Exception:  # noqa: BLE001
            return "unknown expiry for " + str(inst).split(":")[-1]
        legs.append({"strike": float(meta["strike"]), "option_type": meta["typ"], "action": side, "qty_lots": int(lots),
                     "premium": px or None, "dte": dte})
    chain = chain or _pro_chain(under) or {}
    spot = eng.feed.spot(under) or float(chain.get("underlying_value") or 0)
    if not spot or not lot:
        return "no live spot for " + str(under)
    atm = float(chain.get("atm_iv") or 0)
    for l in legs:
        iv = nse_span.implied_vol(l["premium"] or 0, spot, l["strike"], l["dte"] / 365.0, l["option_type"])
        l["iv"] = iv or atm or 15.0
        if l["premium"] is None:
            l.pop("premium")
    return legs, under, lot, spot, (atm or sorted(l["iv"] for l in legs)[len(legs) // 2])


def _wizard(symbol: str, expiry, capital: float, target, loss, view: str, hold: str = "expiry", risk: str = "stop", naked: bool = True) -> dict:
    """Strategy wizard (Strategy tab): the chosen expiry (any listed one; empty = the nearest) plus up to three later
    expiries for calendars, through the shared
    chain cache, so a run costs at most one quote call per expiry that is not already on screen. No orders.
    A near expiry within 15 minutes of its close (or past it, before the feed rolls) gives way to the next one."""
    import nse_pro_live as PL
    import nse_wizard as W
    symbol = (symbol or "NIFTY").upper()
    near, _m = _cached_chain(symbol, expiry or None, 4, client="wizard", max_age=15)
    if near.get("error") or not near.get("strikes"):
        return {"ok": False, "msg": near.get("error") or "no chain"}
    if expiry and near.get("expiry") != expiry:                 # never price one expiry as another
        return {"ok": False, "msg": f"the {expiry} chain did not load (the feed sent {near.get('expiry') or 'none'})"}
    rolled = None
    if near.get("dte") is not None and float(near["dte"]) < 15 / 1440:
        nxt = W.far_expiries(near.get("all_expiries"), near.get("expiry"))[:1]
        d = _cached_chain(symbol, nxt[0], 4, client="wizard", max_age=15)[0] if nxt else {}
        if not (d.get("strikes") and d.get("expiry") == nxt[0]):
            return {"ok": False, "msg": f"the {near.get('expiry')} expiry has closed and the next one did not load"}
        rolled, near = near.get("expiry"), d
    fars, skipped = [], []
    have = near.get("expiries_data") or {}                  # the NSE source already carries the other expiries
    for e in W.far_expiries(near.get("all_expiries"), near.get("expiry")):
        try:
            if (have.get(e) or {}).get("strikes"):
                fars.append(dict(near, expiry=e, dte=have[e]["dte"], strikes=have[e]["strikes"]))
                continue
            d, _m = _cached_chain(symbol, e, 4, client="wizard", max_age=30)
            if d.get("strikes") and d.get("expiry") == e:
                fars.append(d)
            else:
                skipped.append(e)
        except Exception:  # noqa: BLE001
            skipped.append(e)
    out = W.recommend(near, fars, capital, target, loss, view, symbol, hold=hold, clock=(PL.calib() or {}).get("clock"), risk=risk, naked=naked)
    return dict(out, skipped=skipped, rolled=rolled, session=near.get("session_state"), timestamp=near.get("timestamp"))


def _pro_risk(items) -> dict:
    import nse_span
    r = _pro_risk_legs(items)
    if isinstance(r, str):
        return {"ok": False, "msg": r}
    legs, under, lot, spot, atm = r
    _rows, scen = _pro_daily(under)
    rep = nse_span.risk_report(legs, spot, atm, min(l["dte"] for l in legs), lot, under, scen)
    return dict(rep, ok=True, under=under, spot=round(spot, 2), atm_iv=round(atm, 2), legs=len(legs),
                mixed_expiry=len({round(l["dte"], 2) for l in legs}) > 1)


def _pro_live(sym: str) -> dict:
    import nse_pro_live as L
    from datetime import datetime as _dtp
    sym = (sym or "NIFTY").upper()
    d = _pro_chain(sym) or {}
    now = _dtp.now(L.IST)
    px = {}
    for me, p in _load_archive(sym, now.strftime("%Y-%m-%d")).items():
        px[_ist_min_of(me * 60) - 555] = p
    rows, _scen = _pro_daily(sym)
    prev_vix = next((r[5] for r in reversed(rows) if r[0] < now.date() and r[5]), None)
    cal = L.calib(_os.path.join(_DATA_ROOT, "guide", "pro_calib.json"))
    use = cal if (cal and cal.get("sym") == sym) else {}
    out = L.gauge(now, float(d.get("underlying_value") or 0), float(d.get("atm_iv") or 0), float(d.get("expiry_epoch") or 0),
                  float(d.get("india_vix") or 0), prev_vix, px, use, L.read_events(_DATA_ROOT))
    out.update(ok=True, sym=sym, chain=bool(d), spot=d.get("underlying_value"),
               calib_days=((use.get("ver") or {}).get("n_days")), daily_days=len(rows))
    eng = _trade_eng
    if eng is not None:
        try:
            held = [p for p in (eng.state().get("positions") or []) if p.get("under") == sym and p.get("qty")]
            if held:
                out["book"] = _pro_risk([(p["inst"], "BUY" if p["side"] == "long" else "SELL", p["lots"] or 1) for p in held])
        except Exception as e:  # noqa: BLE001
            out["book"] = {"ok": False, "msg": f"{type(e).__name__}: {e}"}
    return out


_BOOK_MAX_NAMES = 90   # /api/trade/state?b=: strike grid contracts per request (memory lookup, no broker call)

def _trade_state_payload(q: str = "", u: str = "", t: str = "", b: str = "") -> dict:
    eng = _trade_engine()
    if eng is None:
        return {"enabled": False, "why": "The Scalping terminal needs DATA_SOURCE=zerodha (live option quotes and order calls)."}
    st = eng.state()
    st["auto"] = eng.auto.state()
    z = _zmod()
    try:
        zs = z.status()
    except Exception:
        zs = {}
    st["feed"] = {"streaming": bool(zs.get("streaming")), "connected": bool(zs.get("connected")), "error": zs.get("last_error") or ""}
    st["broker_ready"] = bool(zs.get("connected"))
    # live quotes + depth for the ticket's instruments, straight from the tick
    # store (no broker call): the tab asks for what it is showing
    import re as _re_q
    feed, now = eng.feed, time.time()
    qs = {}
    for inst in [x for x in (q or "").split(",") if _re_q.match(r"^(NFO:)?[A-Z0-9]{8,30}$", x)][:12]:
        qq = feed.quote(inst)
        if qq:
            d = feed.depth(inst) or {}
            qs[inst] = {**qq, "age": round(now - float(qq.get("ts") or 0), 1),
                        "bids": (d.get("bids") or [])[:5], "asks": (d.get("asks") or [])[:5]}
    st["quotes"] = qs
    # total bid / offer quantity per strike for the chart's strike grid (memory only, no broker call)
    # every grid cell: Depth up to +-20 = 41 strikes x CE / PE = 82 (a 24 cap once left the upper half of a +-10 grid on the snapshot)
    bk_names = [x for x in (b or "").split(",") if _re_q.match(r"^(NFO:)?[A-Z0-9]{8,30}$", x)][:_BOOK_MAX_NAMES]
    try:
        st["book"] = _zmod().book_totals(bk_names) if bk_names else {}
    except Exception:
        st["book"] = {}
    spot_ok = bool(_re_q.match(r"^[A-Z]{3,12}$", u or ""))
    if spot_ok:
        st["spot"] = feed.spot(u)
    # tick tape since the caller's cursors ("NAME:seq,NAME:seq"; NAME is an
    # option symbol or the underlying for the spot), newest rows only
    tp = {}
    for part in [x for x in (t or "").split(",") if x][:14]:
        name, _, cur = part.rpartition(":")
        if not cur.isdigit() or not name:
            continue
        if name in qs or (":" in name and _re_q.match(r"^(NFO:)?[A-Z0-9]{8,30}$", name)):
            key = name
        elif spot_ok and name == u:
            key = _zmod()._idx_key.get(u) or ""
        else:
            continue
        if key:
            tp[name] = _zmod().tape_since(key, int(cur), 1500)
    st["tape"] = tp
    return st


def _book_hist_payload(b: str = "") -> dict:
    """The last hour of book totals for the strike grids' contracts, so a grid that was off screen (another tab, a hidden
    window, a page reload) rebuilds its norms instead of warming up again. Tick-store memory only, no broker call."""
    import re as _re_q
    names = [x for x in (b or "").split(",") if _re_q.match(r"^(NFO:)?[A-Z0-9]{8,30}$", x)][:_BOOK_MAX_NAMES]
    try:
        hist = _zmod().book_history(names) if names and _trade_engine() is not None else {}
    except Exception:
        hist = {}
    return {"now": time.time(), "hist": hist}


def _trade_guard(h, mutating: bool):
    """Why this request may not touch the engine, or None. A page on ANOTHER
    site must not be able to place an order from your browser: a cross-site
    POST needs no preflight when its type is text/plain, and the server answers
    CORS '*', so the request itself is vetted - same Origin as the Host it was
    sent to, a custom header only our page adds, and the PIN if one is set."""
    org = h.headers.get("Origin")
    if org:
        from urllib.parse import urlparse as _up
        if _up(org).netloc != (h.headers.get("Host") or ""):
            return "cross-site request refused"
    if not mutating:
        return None
    if h.headers.get("X-Trade-Intent") != "1":
        return "missing X-Trade-Intent header"
    eng = _trade_engine()
    pin = eng.cfg.pin if eng else ""
    if pin:
        import hmac as _hm
        if not _hm.compare_digest((h.headers.get("X-Trade-Pin") or "").encode(), pin.encode()):
            time.sleep(0.5)
            return "wrong or missing trade PIN"
    return None


def _trade_post(h, path: str, body: dict) -> None:
    why = _trade_guard(h, True)
    if why:
        h._send_json({"ok": False, "msg": why}, status=403)
        return
    eng = _trade_engine()
    if eng is None:
        h._send_json({"ok": False, "msg": "Scalping terminal needs DATA_SOURCE=zerodha"}, status=409)
        return
    import re as _re_tr
    name_ok = lambda s: bool(_re_tr.match(r"^(NFO:)?[A-Z0-9]{8,30}$", str(s or "")))          # noqa: E731
    inst = str(body.get("inst") or "")
    if path in ("order", "exit", "modify") and not body.get("legs") and not body.get("grp") and not name_ok(inst):
        h._send_json({"ok": False, "msg": "bad instrument"}, status=400)
        return
    try:
        if path == "order":
            lots = body.get("lots")
            if not isinstance(lots, int) or isinstance(lots, bool):
                h._send_json({"ok": False, "msg": "lots must be a whole number"}, status=400)
                return
            side = str(body.get("side") or "BUY").upper()
            if side not in ("BUY", "SELL"):
                h._send_json({"ok": False, "msg": "side must be BUY or SELL"}, status=400)
                return
            spec = {"inst": inst, "side": side, "lots": lots, "exits": _trade_exits(body.get("exits")),
                    "tag": "".join(ch for ch in str(body.get("tag") or "")[:24] if ch.isalnum() or ch in " -_/+.")}
            hedge = str(body.get("hedge") or "")
            if hedge:
                if not name_ok(hedge):
                    h._send_json({"ok": False, "msg": "bad hedge instrument"}, status=400)
                    return
                spec["hedge"] = hedge
            legs = body.get("legs")
            if legs:
                if not isinstance(legs, list) or not all(isinstance(x, dict) and name_ok(x.get("inst")) for x in legs):
                    h._send_json({"ok": False, "msg": "bad legs"}, status=400)
                    return
                spec["legs"] = [{"inst": str(x["inst"]), "side": "SELL" if str(x.get("side") or "BUY").upper().startswith("S") else "BUY"} for x in legs[:4]]
                spec["g_sl"] = _trade_num(body.get("g_sl"))
                spec["g_tp"] = _trade_num(body.get("g_tp"))
                spec["kind"] = "".join(ch for ch in str(body.get("kind") or "")[:16] if ch.isalnum())
            trig = body.get("trigger")
            if isinstance(trig, dict) and trig:
                r = eng.add_pending(spec, {"kind": trig.get("kind"), "op": trig.get("op"), "level": _trade_num(trig.get("level"))},
                                    ttl_s=_trade_num(trig.get("ttl_s")) or 1800)
            else:
                r = eng.place(spec, req_id=str(body.get("req_id") or "")[:40] or None, src=str(body.get("src") or "manual")[:12])
        elif path == "cancel":
            r = eng.cancel_pending(str(body.get("id") or "")[:20] or None)
        elif path == "exit":
            r = eng.exit(inst, max(1, min(100, int(body.get("pct") or 100))), why=str(body.get("why") or "manual")[:40], wait=True)
        elif path == "modify":
            if body.get("grp"):
                r = eng.modify_group(str(body["grp"])[:20], sl=_trade_num(body.get("g_sl")) if "g_sl" in body else None,
                                     tp=_trade_num(body.get("g_tp")) if "g_tp" in body else None)
            else:
                ex = _trade_exits(body.get("exits"))
                if body.get("clear"):
                    ex["clear"] = True
                r = eng.modify(inst, ex)
        elif path == "margin":
            r = _trade_margin(eng, body)
        elif path == "flatten":
            r = eng.flatten("flatten all", wait=True)
        elif path == "auto":
            r = eng.auto.configure(body)
        elif path == "kill":
            r = eng.set_kill(bool(body.get("on")), flatten=bool(body.get("flatten")), why="manual (tab)")
        elif path == "arm":
            r = eng.set_armed(bool(body.get("on")))
        elif path == "reconcile":
            r = eng.reconcile(adopt=bool(body.get("adopt")))
        else:
            h._send_json({"ok": False, "msg": "unknown trade action"}, status=404)
            return
    except Exception as e:  # noqa: BLE001
        print(f"[trade] {path} failed: {type(e).__name__}: {e}")
        r = {"ok": False, "msg": f"{type(e).__name__}: {e}"}
    r["state"] = _trade_state_payload()
    h._send_json(r)


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # The default listen backlog is 5. Several browsers on the LAN, each
    # polling a dozen endpoints, burst past that and the extra connections
    # are REFUSED - which a browser reports as "can't reach the server"
    # although the server is up. Queued connections cost nothing.
    request_queue_size = 128
    _tls = False
    def finish_request(self, request, client_address):
        # TLS handshake in THIS client's thread (a slow or hostile client
        # must not hold up accept()); a failed handshake is just a scan or
        # a plain-http client knocking on the https port
        if self._tls:
            if _acc.redirect_plain_http(request):   # http:// typed at the https port
                return
            _acc.handshake(request)
        super().finish_request(request, client_address)
    def handle_error(self, request, client_address):
        import sys as _s, ssl as _ssl_
        exc = _s.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, _ssl_.SSLError, TimeoutError)):
            return                      # routine client disconnect / failed handshake
        super().handle_error(request, client_address)


# The dashboard page, once per version of the file: 2.9 MB read and sent on every
# load was the slowest thing a remote browser did. A browser revalidates each
# load (Cache-Control: no-cache), so an edited file is still picked up at once.
_page_cache: dict = {}
_page_lock = threading.Lock()


def _page_load(fpath):
    st = _os.stat(fpath)
    sig = (st.st_mtime_ns, st.st_size)
    with _page_lock:
        if _page_cache.get("sig") != sig:
            with open(fpath, "rb") as f:
                raw = f.read()
            # the page's session clock (SESS) follows this server's close, not a literal in the HTML
            _cas = 930 if SESSION_END_MIN >= 945 else 915 if SESSION_END_MIN >= 940 else 0   # cash auction start (nse_session.cas_for)
            raw = raw.replace(b"<head>", b"<head><script>window.NSE_SESS={end:%d,cas:%d}</script>" % (SESSION_END_MIN, _cas), 1)
            _page_cache.update(sig=sig, raw=raw, gz=_gzip.compress(raw, 6),
                               etag='"' + _hashlib.sha256(raw).hexdigest()[:24] + '"')
        return dict(_page_cache)


class Handler(BaseHTTPRequestHandler):
    # Keep-alive. On HTTP/1.0 every poll paid for a new TCP connection and a new
    # TLS handshake, twice a second on the Scalper tab. Every response below
    # carries a Content-Length, except the SSE stream, which says Connection: close.
    protocol_version = "HTTP/1.1"
    timeout = 75            # an idle keep-alive connection must not hold a thread forever

    # Quiet the default per-request console spam; we print our own concise log line.
    def log_message(self, fmt, *args):
        pass

    def send_response(self, *a, **k):
        self._responded = True
        super().send_response(*a, **k)

    def end_headers(self):
        # Not every POST route reads its body (a refused or unknown one), and
        # the leftover bytes would be parsed as the next request on this
        # connection. A POST is rare enough to give its connection up.
        if self.command == "POST" and not self.close_connection:
            self.send_header("Connection", "close")
        super().end_headers()

    def _gzip_ok(self, n):
        # Worth it on a real network only: on loopback it just costs CPU.
        return (n >= 8192 and "gzip" in (self.headers.get("Accept-Encoding") or "")
                and not _acc.is_loopback(self.client_address[0]))

    def _send_json(self, payload: dict, status: int = 200):
        # An error path answering after a route has already answered would put
        # stray bytes on a connection that is about to be reused.
        if getattr(self, "_responded", False):
            self.close_connection = True
            return
        body = json.dumps(payload).encode("utf-8")
        _zipped = self._gzip_ok(len(body))
        if _zipped:
            body = _gzip.compress(body, 1)
        # A browser that navigated away, refreshed, or closed a tab leaves a
        # dead socket behind. Writing to it raises BrokenPipeError, which is
        # normal client behaviour rather than a server fault - swallow it (and
        # remember it, so the caller's error handler does not try to reply on
        # the same dead socket and produce a second traceback).
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if _zipped:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self._client_gone = True
        except Exception as e:  # noqa: BLE001
            self._client_gone = True
            print(f"[!] response write failed: {e}")

    # ── connection-loss handling ──────────────────────────────────────
    # ThreadingHTTPServer prints a full traceback for every client that hangs
    # up mid-response. With a dashboard that opens SSE streams and polls on a
    # timer, that is routine (tab closed, page refreshed, laptop slept) and
    # floods the console. These overrides turn it into a one-line debug note.
    def handle_one_request(self):
        self._responded = False
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        # a route that returned without answering: on keep-alive the browser
        # would wait for an answer that is never coming
        if not self._responded:
            self.close_connection = True

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_error(self, fmt, *args):
        msg = fmt % args if args else fmt
        if any(s in str(msg) for s in ("Broken pipe", "Connection reset", "Errno 32", "Errno 54", "timed out")):
            return
        print(f"[http] {msg}")

    def do_OPTIONS(self):
        if not _acc.guard(self, getattr(self.server, "_tls", False)):
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if not _acc.guard(self, getattr(self.server, "_tls", False)):
            return
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        # name this request for the broker's call counter, so the Diagnostics
        # tab can say WHICH computer and endpoint the API calls came from
        if _is_broker() and parsed.path.startswith("/api/"):
            try:
                _broker()._who.name = f"{self.client_address[0] if self.client_address else '?'} {parsed.path}"
            except Exception:
                pass

        if parsed.path == "/api/health":
            self._send_json({"status": "ok"})
            return

        if parsed.path == "/api/self-test":
            sym_ = (qs.get("symbol", ["NIFTY"])[0] or "NIFTY").upper()
            try:
                self._send_json(_self_test(sym_))
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)}, status=500)
            return

        if parsed.path == "/api/broker-diag":
            # The Diagnostics tab: the configured source's login, stream,
            # API usage and caches, read from memory - no broker call.
            try:
                self._send_json(_broker_diag())
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)}, status=500)
            return

        if parsed.path == "/api/data-audit":
            # Every assumption the dashboard makes about the feed, checked
            # against what is actually arriving. Built after a whole class of
            # silent failures - depth in an unexpected format, quantities in
            # shares read as contracts, IV that was never sent, subscriptions
            # lost on reconnect - each of which looked like data, not like an
            # error. Nothing here costs a broker call.
            symbol = (qs.get("symbol", ["NIFTY"])[0] or "NIFTY").upper()
            try:
                self._send_json(_data_audit(symbol))
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)}, status=500)
            return

        if parsed.path == "/api/depth-debug":
            # Raw Fyers messages for one contract, beside what the dashboard
            # computes from them: ?symbol=FUT, ?symbol=22700CE, ?symbol=NIFTY26OCTFUT
            try:
                _fyd = _broker()
                q = (qs.get("symbol", ["FUT"])[0] or "FUT")
                self._send_json({"match": q, "contracts": _fyd.raw_debug(q)})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)}, status=500)
            return

        if parsed.path == "/api/feed-status":
            # The live feed's REAL state. /api/health always answers "ok" while
            # the server process is up, even when the broker socket has gone
            # quiet - which is exactly the failure that freezes every index at
            # once. This reports whether ticks are actually arriving.
            try:
                _fyx = _broker()
                st = _fyx.status()
                with _fyx._lock:
                    last = max((v.get("ts", 0) for v in _fyx._ticks.values()), default=0)
                    n_sym = len(_fyx._ticks)
                age = (time.time() - last) if last else None
                try:
                    rest = _fyx.rest_usage()
                except Exception:
                    rest = None
                verdict = ("NO TICKS YET" if age is None
                           else "LIVE" if age < 10
                           else f"STALLED - last tick {int(age)}s ago")
                self._send_json({
                    "verdict": verdict,
                    "last_tick_age_s": None if age is None else round(age, 1),
                    "symbols_ticking": n_sym,
                    "connected": st.get("connected"),
                    "streaming": st.get("streaming"),
                    "subscribed": st.get("subscribed"),
                    "ticks_total": st.get("ticks"),
                    "last_error": st.get("last_error"),
                    "token": st.get("token"),
                    "rest_calls_today": rest,
                    # the futures books, contract by contract: subscribed for
                    # depth, how old the 5-level ladder is, and the totals
                    "depth": (_fyx.depth_status(sorted(x for x in _fyx._depth_subs if x.endswith("FUT")) or
                                                sorted(x for x in _fyx._ticks if x.endswith("FUT")))
                              if hasattr(_fyx, "depth_status") else None),
                })
            except Exception as e:  # noqa: BLE001
                self._send_json({"verdict": "ADAPTER UNAVAILABLE", "error": str(e)})
            return

        if parsed.path == "/api/chain":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            expiry = qs.get("expiry", [None])[0]
            try:
                band = int(qs.get("band", ["12"])[0])
            except ValueError:
                band = 12

            # Basic format sanity so an obviously-malformed symbol fails fast.
            if not symbol or not symbol.replace("-", "").replace("&", "").isalnum():
                self._send_json({"error": f"'{symbol}' doesn't look like a valid NSE symbol."}, status=400)
                return

            # Option chains exist ONLY for F&O instruments (the indices + the
            # ~180 F&O stocks). A cash-only stock has no options, so reject it
            # up front with a clear message instead of a confusing NSE error.
            # If the F&O list can't be loaded (NSE unreachable), fall through
            # and let the fetch attempt decide, rather than blocking everything.
            try:
                fno_set = {s.upper() for s in nse_lot_sizes.get_fno_symbol_list()}
            except Exception:
                fno_set = set()
            if fno_set and symbol not in fno_set:
                self._send_json({
                    "error": f"'{symbol}' is not an F&O symbol — it has no option chain. "
                             f"Option chains are available only for NIFTY/BANKNIFTY/FINNIFTY and "
                             f"the ~180 F&O stocks. (For cash stocks, use the Gann/Levels/esoteric "
                             f"tabs, which work on any NSE stock.)",
                    "not_fno": True,
                }, status=400)
                return

            client = self.client_address[0] if self.client_address else "?"
            try:
                max_age = max(0.0, min(300.0, float(qs.get("maxage", ["0"])[0] or 0)))
            except ValueError:
                max_age = 0.0
            try:
                data, meta = _cached_chain(symbol, expiry, band, client=client, max_age=max_age)
                # tell the UI how this was served (cache hit vs live fetch)
                try:
                    data = dict(data)
                    data["_cache"] = meta
                except Exception:
                    pass
                if not expiry:
                    try:
                        _ctx_record(symbol.upper(), data)
                    except Exception as e:  # noqa: BLE001
                        print(f"[ctx] record failed: {e}")
                try:
                    cs_ = _constituent_summary(symbol)
                    if cs_:
                        data["constituents"] = cs_
                except Exception as e:  # noqa: BLE001
                    print(f"[constituents] summary failed: {e}")
                if meta["cache"] != "miss":
                    print(f"[cache {meta['cache']}] /api/chain {symbol} age={meta['age']}s -> {client}")
                else:
                    print(f"[FETCH] /api/chain {symbol} exp={expiry} band={band} -> {client}")
                self._send_json(data)
            except NSEFetchError as e:
                print(f"[!] Fetch error: {e}")
                self._send_json({"error": str(e)}, status=502)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass          # client disconnected mid-response; nothing to report
            except Exception as e:  # noqa: BLE001 - surface anything unexpected to the UI rather than hanging it
                print(f"[!] Unexpected error: {e}")
                if not getattr(self, "_client_gone", False):
                    self._send_json({"error": f"Unexpected server error: {e}"}, status=500)
            return

        if parsed.path == "/api/history":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            try:
                days = int(qs.get("days", ["1"])[0])
            except ValueError:
                days = 1
            try:
                records = nse_history_store.read_history(symbol, days=days)
                records = nse_history_store.downsample(records, max_points=500)
                self._send_json({"symbol": symbol, "days": days, "points": records})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"History read failed: {e}"}, status=500)
            return

        if parsed.path == "/api/vix":
            try:
                fetcher = NSESession()
                vix = _get_india_vix(fetcher)
                self._send_json({"india_vix": vix})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)}, status=502)
            return

        if parsed.path == "/api/fno-symbols":
            try:
                symbols = nse_lot_sizes.get_fno_symbol_list()
                self._send_json({"symbols": symbols, "count": len(symbols)})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Could not fetch F&O symbol list: {e}"}, status=502)
            return

        if parsed.path == "/api/paper-trades":
            status_filter = qs.get("status", ["all"])[0]
            try:
                settle_expired_paper_trades()
                trades = nse_paper_trades.get_trades(status_filter)
                for t in trades:
                    if t["status"] == "open":
                        t["live_pnl"] = _compute_open_trade_pnl(t)
                stats = nse_paper_trades.summary_stats(nse_paper_trades.get_trades("all"))
                self._send_json({"trades": trades, "stats": stats})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Could not load paper trades: {e}"}, status=500)
            return

        if parsed.path == "/api/ohlc-debug":
            # Calls every NSE source directly and reports the RAW response shape
            # for each one. Use this to see exactly what NSE returns right now —
            # field names in NSE's APIs are not officially documented and can
            # change without notice, so this is the ground-truth diagnostic.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            results = {}
            try:
                from nse_options_strategy import API_HEADERS, NSE_OC_PAGE, NSE_ALL_INDICES_API
                from datetime import date, timedelta

                global _shared_fetcher, _shared_fetcher_ts
                fetcher = (
                    _shared_fetcher
                    if (_shared_fetcher and getattr(_shared_fetcher, "_warmed", False)
                        and (time.time() - _shared_fetcher_ts) < _SHARED_FETCHER_MAX_AGE)
                    else NSESession()
                )
                if not getattr(fetcher, "_warmed", False):
                    fetcher._warm_up()
                    _shared_fetcher = fetcher
                    _shared_fetcher_ts = time.time()
                h = dict(API_HEADERS); h["Referer"] = NSE_OC_PAGE

                index_map = {
                    "NIFTY":      ("NIFTY%2050",            "NIFTY 50"),
                    "BANKNIFTY":  ("NIFTY%20BANK",          "NIFTY BANK"),
                    "FINNIFTY":   ("NIFTY%20FIN%20SERVICE", "NIFTY FIN SERVICE"),
                    "MIDCPNIFTY": ("NIFTY%20MID%20SELECT",  "NIFTY MID SELECT"),
                }
                if symbol not in index_map:
                    self._send_json({"error": f"{symbol} not in index_map", "valid": list(index_map)})
                    return
                idx_code, idx_name = index_map[symbol]
                idx_enc = idx_name.replace(" ", "%20")
                today = date.today()

                # ── Source 1: indicesHistory ──
                try:
                    url = (f"https://www.nseindia.com/api/historical/indicesHistory"
                           f"?indexType={idx_enc}"
                           f"&from={(today-timedelta(days=10)).strftime('%d-%m-%Y')}"
                           f"&to={(today-timedelta(days=1)).strftime('%d-%m-%Y')}")
                    r1 = fetcher.session.get(url, headers=h, timeout=12)
                    results["1_indicesHistory"] = {
                        "url": url, "status": r1.status_code,
                        "raw_keys": list(r1.json().keys()) if r1.status_code == 200 else None,
                        "data_sample": (r1.json().get("data", {}).get("indexCloseOnlineRecords", [])[-2:]
                                        if r1.status_code == 200 else None),
                        "body_snippet": r1.text[:300] if r1.status_code != 200 else None,
                    }
                except Exception as e:
                    results["1_indicesHistory"] = {"error": str(e)}

                # ── Source 2: chart-databyindex ──
                try:
                    url2 = f"https://www.nseindia.com/api/chart-databyindex?index={idx_code}&indices=true"
                    r2 = fetcher.session.get(url2, headers=h, timeout=12)
                    body2 = r2.json() if r2.status_code == 200 else None
                    results["2_chartDataByIndex"] = {
                        "url": url2, "status": r2.status_code,
                        "raw_keys": list(body2.keys()) if isinstance(body2, dict) else None,
                        "grapthData_sample": (body2.get("grapthData", [])[-2:]
                                               if isinstance(body2, dict) else None),
                        "graphData_sample": (body2.get("graphData", [])[-2:]
                                              if isinstance(body2, dict) else None),
                        "body_snippet": r2.text[:300] if r2.status_code != 200 else None,
                    }
                except Exception as e:
                    results["2_chartDataByIndex"] = {"error": str(e)}

                # ── Source 4: allIndices ──
                try:
                    r4 = fetcher.session.get(NSE_ALL_INDICES_API, headers=h, timeout=10)
                    matched_row = None
                    if r4.status_code == 200:
                        for row in r4.json().get("data", []):
                            name = (row.get("index") or row.get("indexSymbol") or "").upper()
                            if idx_name.upper() in name or name in idx_name.upper():
                                matched_row = row
                                break
                    results["4_allIndices"] = {
                        "url": NSE_ALL_INDICES_API, "status": r4.status_code,
                        "matched_row": matched_row,
                        "body_snippet": r4.text[:300] if r4.status_code != 200 else None,
                    }
                except Exception as e:
                    results["4_allIndices"] = {"error": str(e)}

                # ── Source 5: equity-stockIndices ──
                try:
                    r5 = fetcher.session.get(
                        "https://www.nseindia.com/api/equity-stockIndices",
                        params={"index": idx_name}, headers=h, timeout=10)
                    results["5_equityStockIndices"] = {
                        "status": r5.status_code,
                        "data_sample": r5.json().get("data", [])[:2] if r5.status_code == 200 else None,
                        "body_snippet": r5.text[:300] if r5.status_code != 200 else None,
                    }
                except Exception as e:
                    results["5_equityStockIndices"] = {"error": str(e)}

                # ── Final result the dashboard actually uses ──
                results["final_result"] = _fetch_prev_day_ohlc(symbol)
                self._send_json({"symbol": symbol, "sources": results})
            except Exception as e:
                self._send_json({"error": str(e), "partial_results": results})
            return

        if parsed.path == "/api/health":
            self._send_json(_build_health_response())
            return

        if parsed.path == "/api/accumulation-scan":
            # Scans the local daily OHLCV cache for institutional footprints.
            #
            # What this can and cannot see, stated plainly: the cache has no
            # delivery percentage, which is the single best accumulation
            # signal, so this infers from VOLUME and WHERE PRICE CLOSES IN ITS
            # RANGE instead. A fund buying 2% of a company does it over many
            # sessions, and that leaves a pattern - repeated days of heavy
            # volume closing in the upper part of the range, while price has
            # not yet moved far. Markup comes after accumulation, not during.
            #
            # Every threshold is relative to the stock's OWN history. A 70%
            # close-location stock at 70% is nothing; a 40% stock at 70% is a
            # footprint, and a fixed cutoff cannot tell them apart.
            import csv as _csv
            cache = _os.environ.get("NSE_DATA_CACHE") or _os.path.join(
                _os.path.dirname(_os.path.abspath(__file__)), "..", "nse_data_cache")
            cache = _os.path.abspath(cache)
            if not _os.path.isdir(cache):
                self._send_json({"error": f"Cache folder not found: {cache}. "
                                          f"Set NSE_DATA_CACHE in env to its path."}, status=404)
                return
            try:
                look = int(qs.get("lookback", ["10"])[0])        # days of footprint
                base = int(qs.get("baseline", ["60"])[0])        # days of baseline
                minv = float(qs.get("minvol", ["200000"])[0])    # skip illiquid names
                want = (qs.get("mode", ["accumulation"])[0] or "accumulation").lower()
            except Exception:
                look, base, minv, want = 10, 60, 200000.0, "accumulation"
            need = look + base + 5
            # ── universe: Nifty 500 ───────────────────────────────────
            # Two ways to define it, in order of preference.
            #
            # If a list file exists in the cache folder (nifty500.txt or .csv,
            # one symbol per line) that is authoritative - an actual index
            # membership list beats any proxy.
            #
            # Otherwise fall back to the top 500 by median daily TURNOVER.
            # That is a close approximation: the Nifty 500 is built on free
            # float market cap, and turnover tracks it well enough for this
            # purpose. It is also self-maintaining, which a pasted list is
            # not - index membership changes twice a year and a stale list
            # quietly scans the wrong universe.
            universe = None
            for lf in ("nifty500.txt", "nifty500.csv", "NIFTY500.txt", "NIFTY500.csv"):
                lp = _os.path.join(cache, lf)
                if _os.path.isfile(lp):
                    try:
                        with open(lp, "r", encoding="utf-8") as fh:
                            universe = {ln.strip().upper().replace(".NS", "").split(",")[0]
                                        for ln in fh if ln.strip() and not ln.lower().startswith("symbol")}
                        print(f"[scan] universe from {lf}: {len(universe)} symbols")
                    except Exception:
                        universe = None
                    break
            if universe is None:
                turn = []
                for fn in sorted(_os.listdir(cache)):
                    if not fn.lower().endswith(".csv"):
                        continue
                    try:
                        with open(_os.path.join(cache, fn), "r", newline="", encoding="utf-8") as fh:
                            rr = list(_csv.DictReader(fh))
                        if len(rr) < base:
                            continue
                        rr = rr[-base:]
                        vals = sorted(float(x["Close"]) * float(x["Volume"]) for x in rr)
                        turn.append((vals[len(vals) // 2], fn[:-4].upper()))
                    except Exception:
                        continue
                turn.sort(reverse=True)
                universe = {sym for _, sym in turn[:500]}
                print(f"[scan] universe by turnover: {len(universe)} symbols "
                      f"(drop a nifty500.txt in the cache folder to use the real list)")

            results, scanned, skipped = [], 0, 0
            for fn in sorted(_os.listdir(cache)):
                if not fn.lower().endswith(".csv"):
                    continue
                sym = fn[:-4].upper()
                if universe and sym not in universe:
                    continue
                path = _os.path.join(cache, fn)
                try:
                    with open(path, "r", newline="", encoding="utf-8") as fh:
                        rows = list(_csv.DictReader(fh))
                    if len(rows) < need:
                        skipped += 1
                        continue
                    rows = rows[-need:]
                    o = [float(r["Open"]) for r in rows]
                    h = [float(r["High"]) for r in rows]
                    lo = [float(r["Low"]) for r in rows]
                    c = [float(r["Close"]) for r in rows]
                    v = [float(r["Volume"]) for r in rows]
                except Exception:
                    skipped += 1
                    continue
                scanned += 1
                bv = v[:base]
                avg_v = sum(bv) / max(1, len(bv))
                if avg_v < minv:
                    continue
                # close location in range, per day: 1.0 = closed on the high
                def cl(i):
                    rng = h[i] - lo[i]
                    return 0.5 if rng <= 0 else (c[i] - lo[i]) / rng
                base_cl = sum(cl(i) for i in range(base)) / max(1, base)
                win = range(len(c) - look, len(c))
                # the footprint: heavy volume days closing high in their range
                heavy, heavy_up, vol_sum = 0, 0, 0.0
                for i in win:
                    vol_sum += v[i]
                    if v[i] > avg_v * 1.5:
                        heavy += 1
                        if cl(i) > max(0.6, base_cl + 0.12):
                            heavy_up += 1
                        elif cl(i) < min(0.4, base_cl - 0.12):
                            heavy_up -= 1
                recent_cl = sum(cl(i) for i in win) / look
                vol_ratio = (vol_sum / look) / max(1.0, avg_v)
                px_chg = (c[-1] / c[len(c) - look - 1] - 1.0) * 100.0
                base_px = (c[base - 1] / c[0] - 1.0) * 100.0
                # Quiet accumulation is the valuable case: volume is up and
                # closes are strong, but price has NOT run yet. Once price has
                # already moved the information is in the price.
                quiet = abs(px_chg) < 6.0
                score = 0.0
                score += min(40.0, max(0.0, (vol_ratio - 1.0) * 55.0))
                score += (recent_cl - base_cl) * 110.0
                score += heavy_up * 5.5
                if quiet:
                    score += 12.0
                if want == "distribution":
                    score = -score
                if abs(score) < 25:
                    continue
                results.append({
                    "symbol": sym, "score": round(score, 1),
                    "vol_ratio": round(vol_ratio, 2),
                    "close_loc": round(recent_cl, 2), "base_close_loc": round(base_cl, 2),
                    "heavy_days": heavy, "heavy_net": heavy_up,
                    "px_chg": round(px_chg, 2), "base_px_chg": round(base_px, 2),
                    "last": c[-1], "avg_vol": int(avg_v), "quiet": quiet,
                })
            results.sort(key=lambda r: -abs(r["score"]))
            self._send_json({"mode": want, "scanned": scanned, "skipped": skipped,
                             "lookback": look, "baseline": base,
                             "universe": len(universe) if universe else 0,
                             "results": results[:60], "cache": cache})
            return

        if parsed.path == "/api/participant-oi":
            # Participant-wise open interest (NSE, after the close): FII, DII,
            # Pro and Client, long and short separately, across index and
            # stock futures and options. It names WHO holds what - the one
            # thing the option chain cannot. On demand only (Desk ▸ Fetch).
            # Each session's file is downloaded once and kept on disk, so a
            # 20-session history costs one NSE request per new day.
            try:
                n = max(2, min(30, int(qs.get("days", ["20"])[0] or 20)))
            except ValueError:
                n = 20
            want = (qs.get("date", [""])[0] or "").strip() or None
            try:
                res = _poi_series(n, want)
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"participant OI failed: {e}"}, status=500)
                return
            if not res["series"]:
                self._send_json({"error": res.get("why") or "No participant OI file found. NSE publishes it after the close on trading days, usually by about 7:30pm IST."})
                return
            last = res["series"][-1]
            rows = [dict(r, who=w) for w, r in last["rows"].items()]
            # kept for older pages: the last five FII index-futures ratios
            fh = []
            for d_ in res["series"][-5:]:
                f_ = d_["rows"].get("FII")
                if f_:
                    lg, sh = f_["fut_idx_long"], f_["fut_idx_short"]
                    fh.append({"date": d_["date"], "long": lg, "short": sh, "ratio": (lg / sh) if sh else None, "net": lg - sh})
            self._send_json({"date": last["date"], "rows": rows, "fii_history": fh, "series": res["series"],
                             "downloaded": res["downloaded"], "from_cache": res["cached"]})
            return

        if parsed.path == "/api/fii-dii":
            try:
                self._send_json(_fetch_fii_dii())
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)})
            return

        if parsed.path == "/api/gift-nifty":
            try:
                self._send_json(_fetch_gift_nifty())
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)})
            return

        if parsed.path == "/api/relative-strength":
            so = _session_ohlc
            result = {}
            for sym, spot in _index_spot_cache.items():
                entry = so.get(sym, {})
                open_ = entry.get("open") or spot
                result[sym] = {
                    "spot": spot,
                    "open": open_,
                    "pct": round((spot - open_) / open_ * 100, 2) if open_ else 0,
                }
            self._send_json(result)
            return

        if parsed.path == "/api/weekly-ohlc":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            try:
                data = _fetch_prev_week_ohlc(symbol)
                if data:
                    self._send_json(data)
                else:
                    self._send_json({"error": f"No weekly OHLC available for {symbol}. "
                                              "Bhavcopy files may not be cached yet."})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)})
            return

        if parsed.path == "/api/refresh-weights":
            try:
                _weights_cache.clear()
                report: dict = {}
                data = _refresh_all_weights(report=report)
                ok = any(not r.get("error") for r in report.values())
                # Say what actually happened per index. This used to answer
                # ok:true with the OLD data when nothing had been fetched.
                self._send_json({"ok": ok,
                                 "updated": data.get("_updated"),
                                 "indices": report,
                                 "nifty50": (data.get("NIFTY") or {}).get("weights", {}) and
                                            list((data.get("NIFTY") or {}).get("weights", {}).keys())})
            except Exception as e:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(e)})
            return

        if parsed.path == "/api/wizard":
            # information only: legs, strikes and lots for a capital / target / max loss (Strategy tab)
            try:
                import nse_span
                g = lambda k, dflt="": qs.get(k, [dflt])[0]  # noqa: E731
                sym_ = g("symbol", "NIFTY").upper()
                if sym_ not in nse_span.INDEX_SYMBOLS:
                    self._send_json({"ok": False, "msg": "index options only: stock options settle by delivery"})
                else:
                    num = lambda k: None if g(k, "0").strip().lower() in ("unlimited", "inf", "none") else float(g(k, "0"))  # noqa: E731
                    self._send_json(_wizard(sym_, g("expiry"), float(g("capital", "0")), num("target"), num("loss"), g("view", "any"), g("hold", "expiry"), g("risk", "stop"),
                                                      g("naked", "1").strip().lower() not in ("0", "off", "false", "no")))
            except Exception as e:  # noqa: BLE001
                self._send_json({"ok": False, "msg": f"{type(e).__name__}: {e}"})
            return

        if parsed.path in ("/api/pro/live", "/api/pro/risk"):
            # information only: the live Pro gauge (Home) and the ticket's margin / tail preview (Scalper)
            try:
                if parsed.path == "/api/pro/live":
                    self._send_json(_pro_live(qs.get("sym", ["NIFTY"])[0]))
                else:
                    lots = int(qs.get("lots", ["1"])[0])
                    items = []
                    for part in (qs.get("legs", [""])[0] or "").split(",")[:4]:
                        inst, _, sd = part.rpartition("~")
                        if inst and sd in ("B", "S") and 1 <= lots <= 50:
                            items.append((inst, "BUY" if sd == "B" else "SELL", lots))
                    self._send_json(_pro_risk(items) if items else {"ok": False, "msg": "legs=INST~B|S,... and lots=1..50"})
            except Exception as e:  # noqa: BLE001
                self._send_json({"ok": False, "msg": f"{type(e).__name__}: {e}"})
            return

        if parsed.path == "/api/trend":
            try:
                self._send_json(_trend_payload(qs.get("symbol", ["NIFTY"])[0]))
            except Exception as e:  # noqa: BLE001
                self._send_json({"ok": False, "msg": f"{type(e).__name__}: {e}"})
            return

        if parsed.path == "/api/cleanup":
            # ?dry=1 to see what would go without removing anything
            dry = qs.get("dry", ["0"])[0] in ("1", "true", "yes")
            try:
                self._send_json(_run_cleanup(dry=dry))
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)}, status=500)
            return

        if parsed.path == "/api/candle-health":
            out = {"runs": _recon_state["runs"],
                   "last_run": _recon_state["last"],
                   "age_sec": round(time.time() - _recon_state["last"], 1) if _recon_state["last"] else None,
                   "total_filled": _recon_state["filled"],
                   "total_upgraded": _recon_state["upgraded"],
                   "symbols": _recon_state["report"]}
            self._send_json(out)
            return

        if parsed.path == "/api/candles-debug":
            # Tells you exactly WHY the chart is not filling: which sources were
            # tried, what each returned, and where it failed. Built because
            # three rounds of fixes to the backfill produced no visible change
            # and there was no way to see which stage was breaking.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            day = time.strftime("%Y-%m-%d")
            rep = {"symbol": symbol, "day": day, "checks": []}

            def add(name, ok, detail):
                rep["checks"].append({"source": name, "ok": bool(ok), "detail": str(detail)[:300]})

            # 1. shared NSE session
            f = _shared_fetcher
            add("shared_session",
                f is not None,
                f"exists={f is not None} warmed={getattr(f, '_warmed', None)}"
                + ("" if f is not None else " - no option chain has been loaded yet, so nothing can reach NSE"))

            # 2. NSE chart feed, tried live right now
            idx_names = {"NIFTY": "NIFTY 50", "BANKNIFTY": "NIFTY BANK",
                         "FINNIFTY": "NIFTY FIN SERVICE", "MIDCPNIFTY": "NIFTY MID SELECT"}
            if symbol in idx_names and f is not None:
                try:
                    from nse_options_strategy import API_HEADERS, NSE_OC_PAGE
                    from urllib.parse import quote_plus as _qp
                    h = dict(API_HEADERS)
                    h["Referer"] = NSE_OC_PAGE
                    u = ("https://www.nseindia.com/api/chart-databyindex?index="
                         + _qp(idx_names[symbol]) + "&indices=true")
                    r = f.session.get(u, headers=h, timeout=12)
                    body = (r.text or "")[:200]
                    n = 0
                    if r.status_code == 200:
                        try:
                            pl = r.json()
                            n = len(pl.get("grapthData") or pl.get("graphData") or pl.get("data") or [])
                        except Exception as e:  # noqa: BLE001
                            body = f"json parse failed: {e} | {body}"
                    add("nse_chart_feed", r.status_code == 200 and n > 0,
                        f"HTTP {r.status_code}, {n} raw points. url={u} body~={body}")
                except Exception as e:  # noqa: BLE001
                    add("nse_chart_feed", False, f"{type(e).__name__}: {e}")
            else:
                add("nse_chart_feed", False, "skipped - no warmed session or unknown symbol")

            # 3. Yahoo
            try:
                y = _yahoo_intraday(symbol, 1)
                add("yahoo", len(y) > 0, f"{len(y)} session points returned")
            except Exception as e:  # noqa: BLE001
                add("yahoo", False, f"{type(e).__name__}: {e}")

            # 4. local files
            rpath = _os.path.join(_REPLAY_DIR, f"{symbol}_{day}.jsonl")
            apath = _os.path.join(_TICK_DIR, f"{symbol}_{day}.csv")
            for label, p in (("replay_file", rpath), ("tick_archive", apath)):
                if _os.path.exists(p):
                    try:
                        lines = sum(1 for _ in open(p, encoding="utf-8"))
                    except Exception:
                        lines = -1
                    add(label, lines > 0, f"{p} exists, {lines} lines")
                else:
                    add(label, False, f"{p} does not exist")

            # 5. what a real call produces right now
            try:
                import urllib.request as _u, ssl as _ssl
                _tls = getattr(self.server, "_tls", False)
                inner = f"{'https' if _tls else 'http'}://127.0.0.1:{self.server.server_address[1]}/api/intraday-candles?symbol={symbol}&interval=5&force=1"
                _cx = _ssl._create_unverified_context() if _tls else None      # our own loopback, own certificate
                with _u.urlopen(inner, timeout=25, context=_cx) as rr:
                    j = json.loads(rr.read().decode())
                add("actual_result", bool(j.get("candles")),
                    f"source={j.get('source')} coverage={j.get('coverage')} "
                    f"candles={j.get('count')} error={j.get('error')}")
            except Exception as e:  # noqa: BLE001
                add("actual_result", False, f"{type(e).__name__}: {e}")

            rep["verdict"] = ("Backfill sources are all failing - see the first check that reads ok=false"
                              if not any(x["ok"] for x in rep["checks"][:3])
                              else "At least one backfill source is working")
            self._send_json(rep)
            return

        if parsed.path == "/api/trade/state":
            why = _trade_guard(self, False)
            if why:
                self._send_json({"enabled": False, "why": why}, status=403)
                return
            _qs = parse_qs(parsed.query)
            self._send_json(_trade_state_payload((_qs.get("q") or [""])[0], (_qs.get("u") or [""])[0], (_qs.get("t") or [""])[0], (_qs.get("b") or [""])[0]))
            return

        if parsed.path == "/api/trade/book-hist":
            why = _trade_guard(self, False)
            if why:
                self._send_json({"hist": {}, "msg": why}, status=403)
                return
            self._send_json(_book_hist_payload((parse_qs(parsed.query).get("b") or [""])[0]))
            return

        if parsed.path == "/api/trade/candles":
            why = _trade_guard(self, False)
            if why:
                self._send_json({"enabled": False, "msg": why}, status=403)
                return
            _qs = parse_qs(parsed.query)
            try:
                _tf = int((_qs.get("tf") or ["1"])[0])
                _inst = (_qs.get("inst") or [""])[0]
                _sym = (_qs.get("sym") or [""])[0].upper()
                eng = _trade_engine()
                if _tf not in _zmod().BAR_TFS:                  # 1 minute to a month (1440 day, 10080 week, 43200 month)
                    raise ValueError("tf must be one of " + ", ".join(map(str, _zmod().BAR_TFS)) + " minutes")
                if _inst:
                    if not eng or not (eng.feed.meta(_inst) or _zmod()._kind.get(_ZFeed._key(_inst)) == "FUT"):
                        raise ValueError("not a listed index option or future")
                    key = _inst
                elif _sym in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
                    key = _sym
                else:
                    raise ValueError("inst or sym required")
                rows = _zmod().fetch_bars(key, _tf, deep=True)
                self._send_json({"bars": [[b["t"], b["o"], b["h"], b["l"], b["c"], b["v"]] for b in rows], "tf": _tf})
            except Exception as e:  # noqa: BLE001
                self._send_json({"bars": None, "msg": f"{type(e).__name__}: {str(e)[:160]}"}, status=200)
            return

        if parsed.path in ("/api/palerts", "/api/palerts/contracts", "/api/palerts/quote"):
            try:
                self._send_json(_pa_get(parsed.path, qs))
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"{type(e).__name__}: {str(e)[:160]}"})
            return

        if parsed.path == "/api/trade/history":
            try:
                d_ = qs.get("days", ["30"])[0]
                self._send_json(_trade_history(0 if d_ == "all" else max(1, min(3650, int(d_)))))
            except Exception as e:  # noqa: BLE001
                self._send_json({"trades": [], "error": f"{type(e).__name__}: {e}"})
            return

        if parsed.path == "/api/trade/journal":
            eng = _trade_engine()
            rows = []
            try:
                fp = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "trade_log", f"{eng.day if eng else ''}.jsonl")
                if eng and _os.path.exists(fp):
                    with open(fp, encoding="utf-8") as f:
                        rows = [json.loads(x) for x in f.read().splitlines()[-300:] if x.strip()]
            except Exception as e:  # noqa: BLE001
                rows = [{"ev": "error", "msg": str(e)}]
            self._send_json({"rows": rows})
            return

        if parsed.path == "/api/turn-times":
            try:
                sym_ = (qs.get("symbol", ["NIFTY"])[0] or "NIFTY").upper()
                dd = int(qs.get("days", ["60"])[0] or 60)
                self._send_json(_turn_study(sym_, dd))
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)}, status=500)
            return
        if parsed.path == "/api/dir-history":
            # The Scalper direction pane: today's points after `since`, plus the previous session with prev=1.
            sym_ = (qs.get("symbol", ["NIFTY"])[0] or "NIFTY").upper()
            try:
                since = float(qs.get("since", ["0"])[0] or 0)
            except ValueError:
                since = 0.0
            self._send_json(_dir_history(sym_, since, qs.get("prev", ["0"])[0] == "1"))
            return

        if parsed.path == "/api/ctx-history":
            sym_ = (qs.get("symbol", ["NIFTY"])[0] or "NIFTY").upper()
            try:
                since = float(qs.get("since", ["0"])[0] or 0)
            except ValueError:
                since = 0.0
            pts = _ctx_history(sym_, since)
            self._send_json({"symbol": sym_, "day": _ctx_day(), "points": pts,
                             "backfilling": (sym_, _ctx_day()) in _ctx_backfilling})
            return

        if parsed.path == "/api/warm-candles":
            # Previous trading session(s) for indicator warm-up. The chart asks
            # once per symbol, interval and day; the bars are drawn nowhere.
            symbol = (qs.get("symbol", ["NIFTY"])[0] or "NIFTY").upper()
            try:
                interval = max(1, min(60, int(qs.get("interval", ["1"])[0])))
            except Exception:
                interval = 1
            base = (qs.get("date", [""])[0] or "").strip() or _ctx_day()
            import re as _re3
            if not _re3.match(r"^\d{4}-\d{2}-\d{2}$", base):
                self._send_json({"error": "date must be YYYY-MM-DD"}, status=400)
                return
            try:
                n = max(0, min(5, int(qs.get("days", [str(_warm_days_cfg())])[0])))
            except ValueError:
                n = _warm_days_cfg()
            try:
                bars, days = _warm_bars(symbol, base, n)
            except Exception as e:  # noqa: BLE001
                self._send_json({"symbol": symbol, "candles": [], "dates": [], "error": str(e)})
                return
            rows = _aggregate_candles(bars, interval) if interval > 1 else bars
            self._send_json({"symbol": symbol, "interval": interval, "base": base, "dates": days,
                             "candles": rows, "count": len(rows), "source": RUN_DATA_SOURCE,
                             "has_volume": any((r.get("v") or 0) > 0 for r in rows)})
            return

        if parsed.path == "/api/intraday-candles":
            # Intraday OHLC candles for the chart widget.
            # Source 1: NSE chart-databyindex (live intraday data for indices);
            #           rows are [ts_ms, price] or [ts_ms,O,H,L,C] and get
            #           aggregated into N-minute candles here.
            # Source 2: today's replay archive (1 spot sample/min) — works with
            #           no extra network call once the recorder has run.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            try:
                interval = max(1, min(60, int(qs.get("interval", ["5"])[0])))
            except Exception:
                interval = 5
            # ── historical mode ───────────────────────────────────────
            # An explicit date short-circuits every live source: NSE's
            # intraday feed and the tick archive only hold today, so asking
            # them for a past session would silently return today's candles
            # under a historical label - worse than an empty chart.
            on_date = (qs.get("date", [""])[0] or "").strip()
            if on_date:
                import re as _re2
                if not _re2.match(r"^\d{4}-\d{2}-\d{2}$", on_date):
                    self._send_json({"error": "date must be YYYY-MM-DD"}, status=400)
                    return
                try:
                    _fyh = _broker()
                    print(f"[history] {symbol} {on_date} interval={interval}m requested")
                    # one 1-minute series per date, aggregated here: any
                    # interval (2m, 10m) and one cached call for all of them
                    rows = _aggregate_candles(_fyh.fetch_candles(symbol, 1, 1, on_date=on_date), interval)
                    print(f"[history] {symbol} {on_date}: returned {len(rows)} candle(s)")
                except Exception as e:  # noqa: BLE001
                    self._send_json({"candles": [], "error": f"history fetch failed: {e}"})
                    return
                if not rows:
                    self._send_json({"candles": [], "source": f"{RUN_DATA_SOURCE}-history {on_date}",
                                     "error": f"No candles for {on_date}. "
                                              f"A market holiday, a weekend, or beyond what "
                                              f"{BROKER_NAME} will serve at this resolution."})
                    return
                # coverage is a "HH:MM-HH:MM" STRING on the live path and the
                # client splits it. Returning an object here threw
                # `coverage.split is not a function` and killed the whole
                # chart render - the shape has to match, not merely exist.
                def _hm(ts):
                    g = time.gmtime(int(ts) + 5 * 3600 + 1800)
                    return f"{g.tm_hour:02d}:{g.tm_min:02d}"
                cov = f"{_hm(rows[0]['t'])}-{_hm(rows[-1]['t'])}" if rows else ""
                # has_volume was missing here, so a replayed day was drawn as if
                # it had no volume: VWAP fell back to equal weights and every
                # volume-based check silently switched off.
                self._send_json({"candles": rows, "source": f"{RUN_DATA_SOURCE}-history {on_date}",
                                 "historical": True, "date": on_date,
                                 "coverage": cov, "gaps": [],
                                 "has_volume": any((r.get("v") or 0) > 0 for r in rows)})
                return
            idx_names = {"NIFTY": "NIFTY 50", "BANKNIFTY": "NIFTY BANK",
                         "FINNIFTY": "NIFTY FIN SERVICE", "MIDCPNIFTY": "NIFTY MID SELECT"}

            def _bucket(ticks, mins):
                out, cur = [], None
                for ts, px in sorted(ticks):
                    b = _sess_bucket(ts, mins)
                    if cur is None or cur["t"] != b:
                        if cur:
                            out.append(cur)
                        # "n" = tick count in the bucket. Index feeds carry no
                        # traded volume, so this is the only activity weight
                        # available; the client uses it for a tick-weighted
                        # VWAP and labels it honestly as such.
                        cur = {"t": b, "o": px, "h": px, "l": px, "c": px, "n": 1}
                    else:
                        cur["h"] = max(cur["h"], px)
                        cur["l"] = min(cur["l"], px)
                        cur["c"] = px
                        cur["n"] = cur.get("n", 1) + 1
                if cur:
                    out.append(cur)
                # Chain opens: with one spot sample per minute a 1m bucket holds
                # a single tick, giving O==H==L==C — an invisible, colourless
                # candle. Setting each open to the previous close produces a
                # continuous, properly coloured series (standard practice when
                # building candles from a sparse tick stream).
                bucket2 = interval * 60
                for i in range(1, len(out)):
                    if out[i]["t"] - out[i - 1]["t"] > bucket2:
                        continue          # do not chain across a recording gap
                    po = out[i - 1]["c"]
                    out[i]["o"] = po
                    out[i]["h"] = max(out[i]["h"], po)
                    out[i]["l"] = min(out[i]["l"], po)
                return out

            # ── Gather ticks from EVERY available source and merge them ──
            # A server started at 09:30 must still show 09:15 onward, so we:
            #   1. pull NSE's own intraday series (full day from the open),
            #      warming the session ourselves if nothing has warmed it yet
            #   2. add today's replay samples (covers any NSE gap)
            #   3. add the on-disk tick archive (survives server restarts)
            # then de-duplicate to one price per minute.
            ticks, srcs = [], []
            # ?force=1 makes the endpoint re-warm a session and re-pull NSE's
            # full-day series even if the local archive already has coverage.
            # Used by the chart's "fill from 9:15" button, so a server started
            # late can recover the morning on demand rather than only at boot.
            force = qs.get("force", ["0"])[0] in ("1", "true", "yes")

            def _warm_fetcher():
                """Return a usable session, preferring the one already working.

                Still used under DATA_SOURCE=fyers. Fyers supplies option-chain
                and index data, but the stock scanner, watchlist, pivots and
                results calendar are EQUITY endpoints with no Fyers wiring, and
                turning the NSE warm-up off at startup silently broke all nine.
                Warming lazily keeps them working while costing nothing on a
                session where nothing asks for them.

                The shared fetcher is what serves the option chain, so if the
                dashboard is loading data at all, that session is good. Reuse
                it rather than performing a fresh handshake - a new warm-up can
                fail (rate limit, cookie churn) while the working session sits
                idle, which made the backfill look broken even though NSE was
                perfectly reachable.
                """
                global _shared_fetcher
                f = _shared_fetcher
                if f is not None:
                    return f              # reuse whatever is serving the chain
                try:
                    f = NSESession()
                    f._warm_up()
                    try:
                        f._warmed = True
                    except Exception:
                        pass
                    if _shared_fetcher is None:
                        _shared_fetcher = f
                    return f
                except Exception as e:  # noqa: BLE001
                    print(f"[candles] could not warm a session: {e}")
                    return None

            # 0 ── Fyers history: genuine OHLC with TRADED VOLUME for the whole
            # session regardless of when this server started. That removes the
            # backfill problem entirely rather than working around it, and it
            # is the only source here that carries real volume - NSE gives one
            # spot sample a minute, from which volume cannot be recovered.
            if _is_broker():
                try:
                    _fy = _broker()
                    # ONE history series per symbol: the 1-minute bars, which
                    # every interval is built from here. Each chart interval
                    # used to be its own Fyers history call, so PCs on 1m, 3m
                    # and 5m cost three calls a minute for one symbol.
                    fc1 = _fy.fetch_candles(symbol, 1, 1)
                    _archive_minutes(symbol, fc1)
                    _warm_save_today(symbol, fc1)
                    fc = _aggregate_candles(fc1, interval) if interval > 1 else fc1
                    if fc:
                        today_yday = time.gmtime(time.time() + 5 * 3600 + 1800).tm_yday
                        for cd in fc:
                            g = time.gmtime(cd["t"] + 5 * 3600 + 1800)
                            # date AND session, not just session - a multi-day
                            # history response would otherwise draw yesterday's
                            # candles alongside today's
                            if g.tm_yday != today_yday:
                                continue
                            if not _in_session(g.tm_hour * 60 + g.tm_min):
                                continue
                            ticks.append((float(cd["t"]), float(cd["c"])))
                        srcs.append(f"{RUN_DATA_SOURCE}({len(fc)})")
                        # real candles supersede reconstruction entirely
                        def _today_session(cd):
                            g = time.gmtime(cd["t"] + 5 * 3600 + 1800)
                            return (g.tm_yday == today_yday
                                    and _in_session(g.tm_hour * 60 + g.tm_min))
                        out = [cd for cd in fc if _today_session(cd)]
                        # Measure gaps rather than assuming there are none.
                        # Fyers history normally covers the whole session, but a
                        # partial response would otherwise be reported as clean.
                        fgaps = []
                        if out:
                            bucket = interval * 60
                            for a, b in zip(out, out[1:]):
                                miss = int((b["t"] - a["t"]) / bucket) - 1
                                if miss > 0:
                                    fgaps.append({"from": a["t"], "to": b["t"],
                                                  "mins": miss * interval,
                                                  "from_px": a["c"], "to_px": b["o"]})
                        # (the tick archive is kept current by _archive_minutes
                        # above, from the 1-minute series only)
                        if out:
                            first = _ist_hm_g(out[0]["t"]); last = _ist_hm_g(out[-1]["t"])
                            self._send_json({"symbol": symbol, "interval": interval,
                                             "source": f"{RUN_DATA_SOURCE}({len(out)})",
                                             "coverage": f"{first}-{last}",
                                             "gaps": fgaps,
                                             "gap_mins": sum(g["mins"] for g in fgaps),
                                             "candles": out, "count": len(out),
                                             "has_volume": True})
                            return
                except Exception as e:  # noqa: BLE001
                    print(f"[fyers] candles unavailable, falling back: {e}")

            # 1 ── NSE intraday series (authoritative back-history for today)
            # COOLDOWN after a fully empty answer. Each attempt is five calls,
            # and when NSE's chart feed is down it was retried on every candle
            # request - many times a minute, every one empty. That is pure load
            # on NSE, and repeated empty hits are what trips its anti-bot layer,
            # which would then take the WORKING option chain down with it.
            # A forced backfill still bypasses the cooldown.
            _cd = _nse_chart_cooldown.get(symbol, 0)
            if symbol in idx_names and not force and time.time() < _cd:
                srcs.append("nse_chart(cooldown)")
            elif symbol in idx_names:
                if force:
                    print(f"[candles] FORCED backfill for {symbol} - re-warming session")
                ftch = _warm_fetcher()
                if ftch is not None:
                    try:
                        from nse_options_strategy import API_HEADERS, NSE_OC_PAGE
                        # '+' not %20 - the same encoding that made every
                        # equity-stockIndices name 404. quote() breaks this feed.
                        from urllib.parse import quote_plus as _q
                        h = dict(API_HEADERS)
                        h["Referer"] = NSE_OC_PAGE
                        name = idx_names[symbol]
                        # This feed has appeared under more than one spelling.
                        # Try each and keep the first that returns real points,
                        # recording the failures so an empty chart is explainable.
                        # NSE serves index intraday under several shapes. The
                        # "&indices=true" form wants the index name; the plain
                        # form wants a SYMBOL identifier. Sending the wrong one
                        # returns HTTP 200 with an EMPTY array rather than an
                        # error, which is why this failed silently for so long.
                        nospace = name.replace(" ", "")
                        urls = [
                            f"https://www.nseindia.com/api/chart-databyindex?index={_q(name)}&indices=true",
                            f"https://www.nseindia.com/api/chart-databyindex?index={_q(nospace)}&indices=true",
                            f"https://www.nseindia.com/api/chart-databyindex?index={_q(nospace.upper())}&indices=true",
                            f"https://www.nseindia.com/api/chart-databyindex-dynamic?index={_q(name)}&type=symbol",
                            # equity-style identifier used by some index pages
                            f"https://www.nseindia.com/api/chart-databyindex?index={_q(name)}",
                        ]
                        got, why = 0, []
                        for url in urls:
                            try:
                                r = ftch.session.get(url, headers=h, timeout=12)
                            except Exception as e:  # noqa: BLE001
                                why.append(f"{type(e).__name__}")
                                continue
                            if r.status_code != 200:
                                why.append(f"HTTP{r.status_code}")
                                continue
                            try:
                                pl = r.json()
                            except Exception:
                                why.append("badjson")
                                continue
                            # Accept any of the shapes NSE has used, and if a
                            # 200 arrives with none of them, print the actual
                            # keys - an "empty" that repeats forever means the
                            # data is there under a name we are not reading.
                            rows = []
                            if isinstance(pl, dict):
                                for k in ("grapthData", "graphData", "data",
                                          "chartData", "indexChart", "records"):
                                    v = pl.get(k)
                                    if isinstance(v, list) and v:
                                        rows = v
                                        break
                                    if isinstance(v, dict):
                                        for k2 in ("grapthData", "graphData", "data"):
                                            v2 = v.get(k2)
                                            if isinstance(v2, list) and v2:
                                                rows = v2
                                                break
                                    if rows:
                                        break
                            elif isinstance(pl, list):
                                rows = pl
                            if not rows:
                                shape = (f"keys={list(pl)[:8]}" if isinstance(pl, dict)
                                         else f"type={type(pl).__name__}")
                                body = (r.text or "")[:200].replace("\n", " ")
                                why.append("empty")
                                print(f"[candles] 200 but no series: {shape} | body~={body}")
                                continue
                            # Keep anything inside today's IST session; the old
                            # code compared against LOCAL midnight, which is wrong
                            # on any server not running in IST.
                            for row in rows:
                                if not isinstance(row, (list, tuple)) or len(row) < 2:
                                    continue
                                try:
                                    ts = float(row[0]) / 1000.0
                                    px = float(row[4]) if len(row) >= 5 else float(row[1])
                                except Exception:
                                    continue
                                g = time.gmtime(ts + 5 * 3600 + 1800)
                                mins = g.tm_hour * 60 + g.tm_min
                                if g.tm_yday != time.gmtime(time.time() + 5 * 3600 + 1800).tm_yday:
                                    continue
                                if not (_in_session(mins)):
                                    continue
                                ticks.append((ts, px))
                                got += 1
                            if got:
                                srcs.append(f"nse_chart({got})")
                                break
                            why.append("no-session-points")
                        if not got:
                            _nse_chart_cooldown[symbol] = time.time() + _NSE_CHART_COOLDOWN_S
                            print(f"[candles] chart feed gave nothing for {name}: {', '.join(why[:4])}"
                                  f" - not asking again for {_NSE_CHART_COOLDOWN_S // 60} min")
                            srcs.append("nse_chart(0)")
                        else:
                            _nse_chart_cooldown.pop(symbol, None)
                    except Exception as e:  # noqa: BLE001
                        print(f"[candles] chart feed failed: {e}")

            # 2 ── today's replay snapshots
            day = time.strftime("%Y-%m-%d")
            rpath = _os.path.join(_REPLAY_DIR, symbol + "_" + day + ".jsonl")
            if _os.path.exists(rpath):
                got = 0
                try:
                    with open(rpath, encoding="utf-8") as f:
                        for line in f:
                            try:
                                s = json.loads(line)
                                v, t = s.get("underlying_value"), s.get("_replay_ts")
                                if v and t:
                                    ticks.append((float(t), float(v)))
                                    got += 1
                            except Exception:
                                continue
                except Exception:
                    pass
                if got:
                    srcs.append(f"replay({got})")

            # 2b ── ANY earlier replay file for today, including one written by
            # a previous run of the server before it was restarted. The current
            # process only appends to today's file, but a crash-restart can
            # leave more than one archive shard around; sweep them all so a
            # mid-day restart does not orphan the morning.
            try:
                import glob as _glob
                for extra in sorted(_glob.glob(_os.path.join(_REPLAY_DIR, f"{symbol}_{day}*.jsonl"))):
                    if extra == rpath:
                        continue
                    got = 0
                    with open(extra, encoding="utf-8") as f:
                        for line in f:
                            try:
                                s = json.loads(line)
                                v, t = s.get("underlying_value"), s.get("_replay_ts")
                                if v and t:
                                    ticks.append((float(t), float(v)))
                                    got += 1
                            except Exception:
                                continue
                    if got:
                        srcs.append(f"replay-shard({got})")
            except Exception:
                pass

            # 3 ── persistent tick archive (so a restart never loses back-history)
            apath = _os.path.join(_TICK_DIR, symbol + "_" + day + ".csv")
            if _os.path.exists(apath):
                got = 0
                try:
                    with open(apath, encoding="utf-8") as f:
                        for line in f:
                            p = line.strip().split(",")
                            if len(p) >= 2:
                                try:
                                    ticks.append((float(p[0]), float(p[1])))
                                    got += 1
                                except Exception:
                                    continue
                except Exception:
                    pass
                if got:
                    srcs.append(f"archive({got})")

            # 4 ── Yahoo Finance backfill (no auth, no warm-up).
            # Only consulted when the local sources leave real holes, and its
            # points are dropped for any minute we already hold - NSE data
            # always wins where both exist, so this fills gaps rather than
            # overwriting authoritative prices.
            if symbol in _YAHOO_SYMBOLS and _yahoo_on():
                have_mins = {int(t // 60) for t, _ in ticks}
                need_fill = force or not have_mins
                if have_mins and not need_fill:
                    lo_m, hi_m = min(have_mins), max(have_mins)
                    missing = (hi_m - lo_m + 1) - len(have_mins)
                    # the morning is missing if our earliest sample is late
                    g0 = time.gmtime(lo_m * 60 + 5 * 3600 + 1800)
                    starts_late = (g0.tm_hour * 60 + g0.tm_min) > 560   # after 09:20
                    need_fill = missing > 2 or starts_late
                if need_fill:
                    ypts = _yahoo_intraday(symbol, interval)
                    added = 0
                    for ts, px in ypts:
                        if int(ts // 60) in have_mins:
                            continue          # never overwrite a real NSE sample
                        ticks.append((ts, px))
                        added += 1
                    if added:
                        srcs.append(f"yahoo({added})")

            # ── keep only REGULAR SESSION ticks (09:15 to the close, SESSION_END_MIN) ──
            # NSE's intraday feed also carries the pre-open call auction
            # (09:00-09:15), whose indicative prices are not tradable and
            # distort the first candle plus every level derived from it.
            # This filter is on wall-clock IST, so a server started late still
            # keeps the full 09:15-onward back-history it fetched.
            def _ist_parts(ts):
                # IST = UTC+5:30, computed without relying on the host timezone
                ist = time.gmtime(ts + 5 * 3600 + 1800)
                return ist.tm_hour * 60 + ist.tm_min, ist.tm_sec, ist.tm_wday
            MKT_OPEN, MKT_CLOSE = SESSION_OPEN_MIN, SESSION_END_MIN
            before = len(ticks)
            ticks = [(ts, px) for (ts, px) in ticks
                     if MKT_OPEN <= _ist_parts(ts)[0] < MKT_CLOSE]
            dropped = before - len(ticks)
            if dropped:
                srcs.append(f"-preopen({dropped})")

            # ── report and interpolate GAPS ───────────────────────────
            # A mid-session restart leaves a hole: the archive stops when the
            # old process died and resumes when the new one warms up. We do
            # NOT invent prices inside a hole - that would draw candles that
            # never traded. Instead the gaps are measured and returned, so the
            # chart can show them honestly and the UI can say what is missing.
            gaps = []
            if ticks:
                by_min_pre = {}
                for ts, px in sorted(ticks):
                    by_min_pre.setdefault(int(ts // 60), px)
                mins_sorted = sorted(by_min_pre)
                for a, b in zip(mins_sorted, mins_sorted[1:]):
                    if b - a > 2:                     # more than a 2-minute hole
                        gaps.append({"from": a * 60, "to": b * 60,
                                     "mins": b - a - 1,
                                     "from_px": by_min_pre[a], "to_px": by_min_pre[b]})

            # ── de-duplicate to one sample per minute (first writer wins) ──
            if ticks:
                by_min = {}
                for ts, px in sorted(ticks):
                    by_min.setdefault(int(ts // 60), (ts, px))
                ticks = sorted(by_min.values())
                # persist the merged series so tomorrow's restart-at-noon works too
                try:
                    _os.makedirs(_TICK_DIR, exist_ok=True)
                    with open(apath, "w", encoding="utf-8") as f:
                        for ts, px in ticks:
                            f.write(f"{int(ts)},{px}\n")
                except Exception as e:  # noqa: BLE001
                    print(f"[candles] archive write failed: {e}")

            if not ticks:
                self._send_json({"error": "no intraday data yet - the NSE chart feed is unreachable and nothing has been recorded today",
                                 "candles": [], "symbol": symbol, "interval": interval})
                return
            candles = _bucket(ticks, interval)
            # report coverage in IST regardless of the server's own timezone
            def _ist_hm(ts):
                g = time.gmtime(ts + 5 * 3600 + 1800)
                return f"{g.tm_hour:02d}:{g.tm_min:02d}"
            first, last = _ist_hm(ticks[0][0]), _ist_hm(ticks[-1][0])
            self._send_json({"symbol": symbol, "interval": interval,
                             "source": "+".join(srcs) or "none",
                             "coverage": f"{first}-{last}",
                             "gaps": gaps,
                             "gap_mins": sum(g["mins"] for g in gaps),
                             "candles": candles, "count": len(candles),
                             "asOf": time.strftime("%H:%M:%S")})
            return

        if parsed.path == "/api/alert-stream":
            # Server-Sent Events: one long-lived connection per browser tab.
            # This IS the connected-systems registry — if the socket is open
            # the tab is live, and when it closes the tab disappears with no
            # heartbeat guesswork.
            ip = self.client_address[0] if self.client_address else "?"
            cl = _sse_register(ip)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")     # no length: the stream ends when the socket does
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                with _sse_lock:
                    same = sum(1 for x in _sse_clients if x["ip"] == ip)
                    total = len(_sse_clients)
                hello = {"type": "hello", "client_id": cl["id"], "ip": ip,
                         "tabs_here": same, "total_tabs": total}
                self.wfile.write(f"data: {json.dumps(hello)}\n\n".encode())
                self.wfile.flush()
                print(f"[sse] connected {cl['id']} ({same} tab(s) on {ip}, {total} total)")
                while True:
                    try:
                        ev = cl["q"].get(timeout=15)
                        if "__raw" in ev:
                            self.wfile.write(ev["__raw"])      # pre-encoded tick batch
                        else:
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    except Exception:
                        self.wfile.write(b": keepalive\n\n")   # keeps proxies from closing
                    self.wfile.flush()
            except Exception:
                pass
            finally:
                _sse_unregister(cl)
                with _sse_lock:
                    print(f"[sse] disconnected {cl['id']} ({len(_sse_clients)} remain)")
            return

        if parsed.path == "/api/audio-status":
            # Browsers POST/GET their real audio capability here so failures on
            # a remote machine are visible instead of invisible: is the voice
            # toggle on, does the browser expose speechSynthesis, have voices
            # loaded, and has the page received the user gesture Chrome
            # requires before it will speak at all.
            ip = self.client_address[0] if self.client_address else "?"
            cid = qs.get("id", [""])[0]
            st = {
                "ip": ip, "id": cid,
                "toggle": qs.get("toggle", ["?"])[0],
                "synth": qs.get("synth", ["?"])[0],
                "voices": qs.get("voices", ["0"])[0],
                "unlocked": qs.get("unlocked", ["?"])[0],
                "spoke_ok": qs.get("spoke", ["?"])[0],
                "ua": (self.headers.get("User-Agent") or "")[:60],
                "ts": time.time(),
            }
            with _sse_lock:
                global _audio_status
                try:
                    _audio_status
                except NameError:
                    _audio_status = {}
                if cid:
                    _audio_status[cid] = st
                for k, v in list(_audio_status.items()):
                    if time.time() - v["ts"] > 120:
                        _audio_status.pop(k, None)
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/audio-report":
            now = time.time()
            with _sse_lock:
                reg = dict(globals().get("_audio_status") or {})
                live = {x["id"]: x for x in _sse_clients}
                by_ip = {}
                for x in _sse_clients:
                    by_ip.setdefault(x["ip"], []).append(x)
                speakers = {ip: sorted(v, key=lambda z: z["seq"])[0]["id"] for ip, v in by_ip.items()}
            rows = []
            for cid, st in sorted(reg.items(), key=lambda kv: kv[1]["ip"]):
                ready = (st["toggle"] == "1" and st["synth"] == "1"
                         and int(st["voices"] or 0) > 0 and st["unlocked"] == "1")
                rows.append({**st, "age": round(now - st["ts"], 1),
                             "connected": cid in live,
                             "is_speaker": speakers.get(st["ip"]) == cid,
                             "ready": ready})
            self._send_json({"clients": rows, "systems": len(by_ip),
                             "speaker_per_machine": speakers})
            return

        if parsed.path == "/api/alert-emit":
            # Generic relay: a browser that detects something locally (a pivot
            # or level touch, a user-defined alert) hands it to the server,
            # which de-duplicates against ONE shared history and broadcasts it
            # to every system. Without this each browser kept its own fired-map
            # and systems drifted out of sync — some announcing, some silent.
            key = qs.get("key", [""])[0]
            text = qs.get("text", [""])[0]
            kind = qs.get("kind", ["level"])[0]
            # the index this alert belongs to, so every browser can apply its
            # own per-index filter. Without it, relayed level touches reached
            # machines that had muted that index.
            sym = (qs.get("symbol", [""])[0] or "").upper()
            try:
                cool = float(qs.get("cooldown", ["300"])[0])
            except Exception:
                cool = 300.0
            if not key or not text:
                self._send_json({"ok": False, "error": "key and text required"})
                return
            now = time.time()
            with _sse_lock:
                global _relay_fired
                try:
                    _relay_fired
                except NameError:
                    _relay_fired = {}
                for k, t in list(_relay_fired.items()):
                    if now - t > 3600:
                        _relay_fired.pop(k, None)
                last = _relay_fired.get(key, 0)
                fresh = now - last >= cool
                if fresh:
                    _relay_fired[key] = now
            if not fresh:
                self._send_json({"ok": True, "broadcast": False,
                                 "reason": "already announced", "age": round(now - last, 1)})
                return
            _sse_broadcast({"type": kind, "ts": now, "key": key, "text": text,
                            "symbol": sym or None})
            with _sse_lock:
                n = len(_sse_clients)
            print(f"[relay] {kind}: {text[:60]} -> {n} tab(s)")
            self._send_json({"ok": True, "broadcast": True, "sent_to": n})
            return

        if parsed.path == "/api/m920":
            # One source of truth for the 09:20 lines so every system draws
            # and alerts on exactly the same values.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            lv = _m920.get(symbol)
            self._send_json(lv or {"error": "not frozen yet (before 09:20 IST or no chain data)"})
            return

        if parsed.path == "/api/connected":
            now = time.time()
            with _sse_lock:
                by_ip = {}
                for x in _sse_clients:
                    by_ip.setdefault(x["ip"], []).append(
                        {"id": x["id"], "seq": x["seq"], "up_sec": round(now - x["ts"])})
                speakers = {ip: sorted(v, key=lambda z: z["seq"])[0]["id"]
                            for ip, v in by_ip.items()}
                total = len(_sse_clients)
            self._send_json({"systems": len(by_ip), "total_tabs": total,
                             "by_machine": by_ip, "speaker_per_machine": speakers})
            return

        if parsed.path == "/api/alert-test":
            # fire a synthetic alert down the stream so multi-machine audio can
            # be verified without waiting for real market flow
            _sse_broadcast({"type": "test", "ts": time.time(),
                            "text": "Alert stream test. This system is announcing alerts.",
                            "kind": "test alert", "bias": "neutral"})
            with _sse_lock:
                n = len(_sse_clients)
            self._send_json({"sent_to": n})
            return

        if parsed.path == "/api/tab-ping":
            # Browsers heartbeat here so the server knows how many tabs each
            # computer has open. Used for the "tabs on this PC" readout and to
            # let clients see whether they are alone or one of several.
            tab = qs.get("tab", [""])[0]
            ip = self.client_address[0] if self.client_address else "?"
            now = time.time()
            with _chain_meta_lock:
                global _tab_registry
                try:
                    _tab_registry
                except NameError:
                    _tab_registry = {}
                if tab:
                    _tab_registry[(ip, tab)] = now
                # forget tabs silent for 45s (closed or asleep)
                for k, ts in list(_tab_registry.items()):
                    if now - ts > 45:
                        _tab_registry.pop(k, None)
                mine = sorted(t for (i, t) in _tab_registry if i == ip)
                machines = {}
                for (i, t) in _tab_registry:
                    machines[i] = machines.get(i, 0) + 1
            self._send_json({"ip": ip, "tabs_here": len(mine), "tab_ids": mine,
                             "machines": machines, "total_tabs": sum(machines.values()),
                             "is_first_tab": bool(mine) and mine[0] == tab})
            return

        if parsed.path == "/api/alert-claim":
            # Multi-browser voice de-duplication.
            # With several tabs/computers open, every one of them would
            # otherwise speak the same alert at once. Each client asks to
            # "claim" an event key; exactly ONE gets granted inside the TTL
            # window and speaks, the rest stay silent but still show toasts.
            key = qs.get("key", [""])[0]
            try:
                ttl = float(qs.get("ttl", ["300"])[0])
            except Exception:
                ttl = 300.0
            who = qs.get("who", ["?"])[0]
            # scope=machine (default): one speaker PER COMPUTER, so several tabs
            #   on the same PC never overlap while a second PC still announces.
            # scope=global: exactly one speaker across the whole network.
            scope = qs.get("scope", ["machine"])[0]
            ip = self.client_address[0] if self.client_address else "?"
            if scope == "machine":
                key = f"{ip}::{key}"
            if not key:
                self._send_json({"granted": False, "error": "key required"})
                return
            now = time.time()
            with _chain_meta_lock:
                global _alert_claims
                try:
                    _alert_claims
                except NameError:
                    _alert_claims = {}
                for k, v in list(_alert_claims.items()):
                    if now - v["ts"] > max(v["ttl"], 60) * 2:
                        _alert_claims.pop(k, None)
                cur = _alert_claims.get(key)
                if cur and now - cur["ts"] < cur["ttl"]:
                    self._send_json({"granted": False, "owner": cur["who"],
                                     "age": round(now - cur["ts"], 1)})
                    return
                _alert_claims[key] = {"ts": now, "ttl": ttl, "who": who}
            self._send_json({"granted": True, "key": key, "ttl": ttl})
            return

        if parsed.path == "/api/data-source":
            info = {"source": RUN_DATA_SOURCE, "streams": _adapter_streams(),
                    "polling": bool(_poller_symbols)}
            if _is_broker():
                try:
                    _fy = _broker()
                    info["broker"] = _fy.status()
                    info["broker"]["rest_today"] = _fy.rest_usage()
                    info["broker"]["name"] = BROKER_NAME
                    info["broker"].setdefault("login_script", _BROKER_LOGIN.get(RUN_DATA_SOURCE, ("", "", "", ""))[2])
                    info[RUN_DATA_SOURCE] = info["broker"]
                    info["configured"] = _fy.is_configured()
                except Exception as e:  # noqa: BLE001
                    info["broker"] = info[RUN_DATA_SOURCE] = {"last_error": str(e)}
            if RUN_DATA_SOURCE == "arrow":
                try:
                    import nse_adapter_arrow as _arrow
                    info["arrow"] = _arrow.status()
                    info["configured"] = _arrow.is_configured()
                except Exception as e:  # noqa: BLE001
                    info["arrow"] = {"last_error": str(e)}
            self._send_json(info)
            return

        if parsed.path == "/api/cache-stats":
            now = time.time()
            with _chain_meta_lock:
                entries = [{"key": k, "age": round(now - v["ts"], 1), "shared_hits": v["hits"]}
                           for k, v in _chain_cache.items()]
                clients = {ip: round(now - t, 1) for ip, t in _cache_stats["clients"].items()
                           if now - t < 300}
                s = dict(_cache_stats)
            served, cached = s["served"], s["from_cache"]
            self._send_json({
                "ttl": _CHAIN_TTL,
                "served": served, "from_cache": cached, "fetches": s["fetches"],
                "coalesced": s["coalesced"],
                "hit_rate": round(cached / served * 100, 1) if served else 0.0,
                "nse_calls_saved": max(0, served - s["fetches"]),
                "entries": sorted(entries, key=lambda x: x["age"]),
                "active_clients": clients,
                "poller": _poller_symbols,
                "tabs": (lambda: (lambda reg: {"total": len(reg),
                                               "by_machine": {i: sum(1 for (x, _) in reg if x == i)
                                                              for (i, _) in reg}})(
                    {k: v for k, v in (globals().get("_tab_registry") or {}).items()
                     if time.time() - v < 45}))(),
            })
            return

        if parsed.path == "/api/today-open":
            # Official TODAY open for an index (allIndices feed) — needed for
            # TradingView-parity Woodie pivots. The polled session open can be
            # minutes late if the server starts after 09:15; this is the real
            # opening print. Cached 5 minutes.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            names = {"NIFTY": "NIFTY 50", "BANKNIFTY": "NIFTY BANK",
                     "FINNIFTY": "NIFTY FIN SERVICE", "MIDCPNIFTY": "NIFTY MID SELECT"}
            try:
                global _today_open_cache
                try:
                    _today_open_cache
                except NameError:
                    _today_open_cache = {}
                ck = symbol + time.strftime("%Y-%m-%d")
                hit = _today_open_cache.get(ck)
                if hit and time.time() - hit[0] < 300:
                    self._send_json(hit[1])
                    return
                from nse_options_strategy import API_HEADERS, NSE_OC_PAGE
                fetcher = _shared_fetcher if (_shared_fetcher and getattr(_shared_fetcher, "_warmed", False)) else None
                if fetcher is None:
                    self._send_json({"error": "session not warmed — load a chain first", "open": None})
                    return
                h = dict(API_HEADERS); h["Referer"] = NSE_OC_PAGE
                r = fetcher.session.get("https://www.nseindia.com/api/allIndices", headers=h, timeout=10)
                row = next((x for x in r.json().get("data", []) if x.get("index") == names.get(symbol)), None)
                if not row or not row.get("open"):
                    self._send_json({"error": "index not found in allIndices", "open": None})
                    return
                out = {"symbol": symbol, "open": float(row["open"]), "source": "allIndices_official",
                       "asOf": time.strftime("%H:%M:%S")}
                _today_open_cache[ck] = (time.time(), out)
                self._send_json(out)
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "open": None})
            return

        if parsed.path == "/api/ohlc":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            try:
                ohlc = _fetch_prev_day_ohlc(symbol)
                self._send_json(ohlc)
            except Exception as e:  # noqa: BLE001
                se = _session_ohlc.get(symbol, {})
                self._send_json({"symbol": symbol,
                    "open": se.get("open") or 0, "high": se.get("high") or 0,
                    "low": se.get("low") or 0, "close": se.get("close") or 0,
                    "prev_close": None, "source": "session", "error": str(e)})
            return

        if parsed.path == "/api/drafts":
            try:
                self._send_json({"drafts": nse_drafts.get_drafts()})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Could not load drafts: {e}"}, status=500)
            return

        if parsed.path == "/api/ltp-history":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            try:
                strike = float(qs.get("strike", ["0"])[0])
            except ValueError:
                strike = 0.0
            side = (qs.get("side", ["CE"])[0]).upper()
            self._send_json(_ltp_history_series(symbol, strike, side))
            return

        if parsed.path == "/api/confluence-backtest":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            ms = int(qs.get("min_score", ["3"])[0])
            self._send_json(compute_confluence_backtest(symbol, ms))
            return

        if parsed.path == "/api/alert-journal":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            self._send_json(compute_alert_journal(symbol))
            return

        if parsed.path == "/api/anchored-vwap":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            day = qs.get("day", [None])[0]
            self._send_json(compute_anchored_vwap(symbol, day))
            return

        if parsed.path == "/api/gap-orb-stats":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            self._send_json(compute_gap_orb_stats(symbol))
            return

        if parsed.path == "/api/calendar-seasonality":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            self._send_json(compute_calendar_seasonality(symbol))
            return

        if parsed.path == "/api/level-stats":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            self._send_json(compute_level_stats(symbol))
            return

        if parsed.path == "/api/tpo-levels":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            self._send_json(compute_tpo_levels(symbol))
            return

        if parsed.path == "/api/maxpain-stats":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            self._send_json(compute_maxpain_stats(symbol))
            return

        if parsed.path == "/api/tod-seasonality":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            self._send_json(compute_tod_seasonality(symbol))
            return

        if parsed.path == "/api/results-calendar":
            fetcher = _shared_fetcher or NSESession()
            self._send_json({"events": _fetch_results_calendar(fetcher)})
            return

        if parsed.path == "/api/replay-dates":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            self._send_json({"symbol": symbol, "dates": _replay_dates(symbol)})
            return

        if parsed.path == "/api/option-candles":
            # Intraday candles for a single OPTION (one strike, CE or PE),
            # rebuilt from the replay archive - which already stores the whole
            # chain every minute, so this needs no extra NSE traffic.
            # Also returns the strike's OI series, because for an option the
            # OI trace is as informative as the price trace.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            side = (qs.get("side", ["CE"])[0]).upper()
            try:
                strike = float(qs.get("strike", ["0"])[0])
            except Exception:
                strike = 0.0
            try:
                interval = max(1, min(60, int(qs.get("interval", ["5"])[0])))
            except Exception:
                interval = 5
            day = qs.get("date", [time.strftime("%Y-%m-%d")])[0]
            path = _os.path.join(_REPLAY_DIR, f"{symbol}_{day}.jsonl")
            if not strike or side not in ("CE", "PE"):
                self._send_json({"error": "strike and side (CE|PE) required", "candles": []})
                return
            if not _os.path.exists(path):
                self._send_json({"error": "no recorded chain for that day yet", "candles": []})
                return
            try:
                ticks, ois, ivs = [], [], []
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            s = json.loads(line)
                        except Exception:
                            continue
                        ts = s.get("_replay_ts")
                        if not ts:
                            continue
                        for st_ in (s.get("strikes") or []):
                            if st_.get("strike") != strike:
                                continue
                            ltp = st_.get("ce_ltp" if side == "CE" else "pe_ltp")
                            oi = st_.get("ce_oi" if side == "CE" else "pe_oi")
                            iv = st_.get("ce_iv" if side == "CE" else "pe_iv")
                            if ltp:
                                ticks.append((float(ts), float(ltp)))
                                ois.append((float(ts), float(oi or 0)))
                                ivs.append((float(ts), float(iv or 0)))
                            break
                if not ticks:
                    self._send_json({"error": f"{int(strike)} {side} not present in today's recording",
                                     "candles": []})
                    return
                # keep only regular-session samples (IST), same rule as the index
                def _ist_min(t):
                    g = time.gmtime(t + 5 * 3600 + 1800)
                    return g.tm_hour * 60 + g.tm_min
                ticks = [(t, v) for t, v in ticks if _in_session(_ist_min(t))]
                ois = [(t, v) for t, v in ois if _in_session(_ist_min(t))]
                out, cur = [], None
                for ts, px in sorted(ticks):
                    b = _sess_bucket(ts, interval)
                    if cur is None or cur["t"] != b:
                        if cur:
                            out.append(cur)
                        cur = {"t": b, "o": px, "h": px, "l": px, "c": px, "n": 1}
                    else:
                        cur["h"] = max(cur["h"], px)
                        cur["l"] = min(cur["l"], px)
                        cur["c"] = px
                        cur["n"] += 1
                if cur:
                    out.append(cur)
                # Chain opens so a one-sample bucket is not a flat, invisible
                # bar - but ONLY across contiguous candles. Chaining across a
                # recording gap would stretch the first post-gap candle over
                # the entire missing move, inventing a range that never traded
                # and corrupting the day high/low computed from it.
                bucket = interval * 60
                for i in range(1, len(out)):
                    if out[i]["t"] - out[i - 1]["t"] > bucket:
                        continue          # a gap sits between: leave the open alone
                    po = out[i - 1]["c"]
                    out[i]["o"] = po
                    out[i]["h"] = max(out[i]["h"], po)
                    out[i]["l"] = min(out[i]["l"], po)
                oi_series = []
                seen = set()
                for ts, v in sorted(ois):
                    b = _sess_bucket(ts, interval)
                    if b in seen:
                        oi_series[-1] = {"t": b, "oi": v}
                    else:
                        seen.add(b)
                        oi_series.append({"t": b, "oi": v})
                self._send_json({"symbol": symbol, "strike": strike, "side": side,
                                 "interval": interval, "candles": out, "count": len(out),
                                 "oi": oi_series,
                                 "iv_last": ivs[-1][1] if ivs else None})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "candles": []})
            return

        if parsed.path == "/api/eod-report":
            # End-of-day session review, rebuilt from the replay archive.
            # This is the honest version of an "accuracy tracker": rather than
            # asserting a hit rate, it reports what actually happened to the
            # levels the dashboard drew that morning - which were touched,
            # which held, which broke - so the claim can be checked instead of
            # believed. It reads only recorded data, so it costs NSE nothing.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            day = qs.get("date", [time.strftime("%Y-%m-%d")])[0]
            path = _os.path.join(_REPLAY_DIR, f"{symbol}_{day}.jsonl")
            apath = _os.path.join(_TICK_DIR, f"{symbol}_{day}.csv")
            spots = []
            if _os.path.exists(apath):
                try:
                    for line in open(apath, encoding="utf-8"):
                        p = line.strip().split(",")
                        if len(p) >= 2:
                            spots.append((float(p[0]), float(p[1])))
                except Exception:
                    pass
            snaps = []
            if _os.path.exists(path):
                for line in open(path, encoding="utf-8"):
                    try:
                        s = json.loads(line)
                        if s.get("_replay_ts") and s.get("underlying_value"):
                            snaps.append(s)
                    except Exception:
                        continue
            if not spots and not snaps:
                self._send_json({"error": "nothing recorded for that day", "ok": False})
                return
            if not spots and snaps:
                spots = [(float(s["_replay_ts"]), float(s["underlying_value"])) for s in snaps]
            spots.sort()
            prices = [p for _, p in spots]
            o, hi, lo, c_ = prices[0], max(prices), min(prices), prices[-1]

            # the 09:20 lines as they were frozen that morning
            lines = {}
            m920 = _m920.get(symbol)
            if m920 and m920.get("day") == day:
                lines = {k: m920[k] for k in ("EOR+1", "EOR", "EOS", "EOS-1") if k in m920}
            elif snaps:
                # reconstruct from the 09:20 snapshot if the live one is gone
                for s in snaps:
                    g = time.gmtime(s["_replay_ts"] + 5 * 3600 + 1800)
                    if g.tm_hour * 60 + g.tm_min >= 560:
                        sp, iv = s.get("underlying_value"), s.get("atm_iv")
                        if sp and iv:
                            sg = sp * (iv / 100.0) * (1.0 / 365.0) ** 0.5
                            lines = {"EOR+1": sp + sg, "EOR": sp + 0.5 * sg,
                                     "EOS": sp - 0.5 * sg, "EOS-1": sp - sg}
                        break

            level_report = []
            for lab, v in sorted(lines.items(), key=lambda kv: -kv[1]):
                touched = any(abs(p - v) <= max(4.0, v * 0.0006) for p in prices)
                broke_up = max(prices) > v + max(8.0, v * 0.0012)
                broke_dn = min(prices) < v - max(8.0, v * 0.0012)
                is_res = lab.startswith("EOR")
                held = (touched and not broke_up) if is_res else (touched and not broke_dn)
                level_report.append({
                    "label": lab, "value": round(v, 1), "touched": touched,
                    "held": bool(held),
                    "verdict": "held" if held else ("broke" if touched else "never reached"),
                })

            # OI extremes and where the walls ended up
            wall_note = {}
            if snaps:
                last = snaps[-1]
                st = last.get("strikes") or []
                if st:
                    ce = max(st, key=lambda x: x.get("ce_oi") or 0)
                    pe = max(st, key=lambda x: x.get("pe_oi") or 0)
                    first = snaps[0]
                    fst = first.get("strikes") or []
                    ce0 = max(fst, key=lambda x: x.get("ce_oi") or 0) if fst else None
                    pe0 = max(fst, key=lambda x: x.get("pe_oi") or 0) if fst else None
                    wall_note = {
                        "call_wall_open": ce0.get("strike") if ce0 else None,
                        "call_wall_close": ce.get("strike"),
                        "put_wall_open": pe0.get("strike") if pe0 else None,
                        "put_wall_close": pe.get("strike"),
                        "pcr_open": first.get("pcr"), "pcr_close": last.get("pcr"),
                    }

            rng = hi - lo
            body = abs(c_ - o)
            self._send_json({
                "ok": True, "symbol": symbol, "day": day,
                "open": round(o, 2), "high": round(hi, 2), "low": round(lo, 2),
                "close": round(c_, 2), "range": round(rng, 2),
                "change_pct": round((c_ - o) / o * 100, 2) if o else 0,
                "trend_day": bool(rng and body / rng >= 0.6),
                "body_pct": round(body / rng * 100, 1) if rng else 0,
                "minutes": len(spots), "snapshots": len(snaps),
                "lines": level_report, "walls": wall_note,
            })
            return

        if parsed.path == "/api/pcr-history":
            # Session PCR curve from the replay archive.
            # Returns BOTH ratios, because they answer different questions:
            #   OI-PCR     = accumulated positioning (where money already sits)
            #   Volume-PCR = what is trading TODAY (where conviction is now)
            # The spread between them is where fresh intent shows up - a rising
            # volume-PCR against a flat OI-PCR means puts are being bought now,
            # long before the OI figure reflects it.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            day = qs.get("date", [time.strftime("%Y-%m-%d")])[0]
            try:
                step = max(1, min(60, int(qs.get("step", ["5"])[0])))
            except Exception:
                step = 5
            try:
                band = max(0.5, min(10.0, float(qs.get("band", ["3"])[0])))
            except Exception:
                band = 3.0
            path = _os.path.join(_REPLAY_DIR, f"{symbol}_{day}.jsonl")
            if not _os.path.exists(path):
                self._send_json({"error": "no recorded chain for that day yet", "rows": []})
                return
            try:
                rows, last_bucket = [], None
                for line in open(path, encoding="utf-8"):
                    try:
                        s = json.loads(line)
                    except Exception:
                        continue
                    ts, spot = s.get("_replay_ts"), s.get("underlying_value")
                    strikes = s.get("strikes") or []
                    if not ts or not spot or not strikes:
                        continue
                    g = time.gmtime(ts + 5 * 3600 + 1800)
                    mins = g.tm_hour * 60 + g.tm_min
                    if not (_in_session(mins)):
                        continue
                    bucket = int(ts // (step * 60)) * (step * 60)
                    if bucket == last_bucket:
                        continue
                    last_bucket = bucket
                    ce_oi = pe_oi = ce_vol = pe_vol = 0.0
                    n_ce = n_pe = 0
                    for st_ in strikes:
                        k = st_.get("strike")
                        if not k or abs(k - spot) / spot * 100 > band:
                            continue
                        ce_oi += float(st_.get("ce_oi") or 0)
                        pe_oi += float(st_.get("pe_oi") or 0)
                        ce_vol += float(st_.get("ce_volume") or 0)
                        pe_vol += float(st_.get("pe_volume") or 0)
                        n_ce += 1
                        n_pe += 1
                    if not ce_oi:
                        continue
                    pcr_oi = pe_oi / ce_oi
                    pcr_vol = (pe_vol / ce_vol) if ce_vol else None
                    # whole-chain PCR as the server itself reported it, when present
                    rows.append({
                        "t": bucket, "spot": round(spot, 2),
                        "pcr_oi": round(pcr_oi, 3),
                        "pcr_vol": round(pcr_vol, 3) if pcr_vol else None,
                        "pcr_reported": s.get("pcr"),
                        "ce_oi": int(ce_oi), "pe_oi": int(pe_oi),
                    })
                if not rows:
                    self._send_json({"error": "no in-session snapshots recorded yet", "rows": []})
                    return
                first, last = rows[0], rows[-1]
                spreads = [r["pcr_vol"] - r["pcr_oi"] for r in rows if r["pcr_vol"] is not None]
                self._send_json({
                    "symbol": symbol, "day": day, "step": step, "band": band,
                    "rows": rows, "count": len(rows),
                    "open_pcr": first["pcr_oi"], "last_pcr": last["pcr_oi"],
                    "chg": round(last["pcr_oi"] - first["pcr_oi"], 3),
                    "hi": round(max(r["pcr_oi"] for r in rows), 3),
                    "lo": round(min(r["pcr_oi"] for r in rows), 3),
                    "spread_now": round(spreads[-1], 3) if spreads else None,
                    "spread_max": round(max(spreads, key=abs), 3) if spreads else None,
                })
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "rows": []})
            return

        if parsed.path == "/api/oi-history":
            # Per-strike OPEN INTEREST through the session, rebuilt from the
            # replay archive. The migration card samples two points (30/60 min
            # back); this returns the whole curve so a wall can be watched
            # building or dissolving strike by strike.
            #
            # Returns both the absolute OI level and the change since the
            # first recorded snapshot, because they answer different questions:
            # level says where the wall IS, change says where it is FORMING.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            day = qs.get("date", [time.strftime("%Y-%m-%d")])[0]
            side = (qs.get("side", ["BOTH"])[0]).upper()
            try:
                step = max(1, min(60, int(qs.get("step", ["5"])[0])))
            except Exception:
                step = 5
            try:
                band = max(0.5, min(10.0, float(qs.get("band", ["4"])[0])))
            except Exception:
                band = 4.0
            path = _os.path.join(_REPLAY_DIR, f"{symbol}_{day}.jsonl")
            if not _os.path.exists(path):
                self._send_json({"error": "no recorded chain for that day yet", "cols": []})
                return
            try:
                cols, last_bucket, base = [], None, {}
                for line in open(path, encoding="utf-8"):
                    try:
                        s = json.loads(line)
                    except Exception:
                        continue
                    ts, spot = s.get("_replay_ts"), s.get("underlying_value")
                    strikes = s.get("strikes") or []
                    if not ts or not spot or not strikes:
                        continue
                    # regular session only (IST), same rule as the candles
                    g = time.gmtime(ts + 5 * 3600 + 1800)
                    mins = g.tm_hour * 60 + g.tm_min
                    if not (_in_session(mins)):
                        continue
                    bucket = int(ts // (step * 60)) * (step * 60)
                    if bucket == last_bucket:
                        continue
                    last_bucket = bucket
                    ce, pe = {}, {}
                    for st_ in strikes:
                        k = st_.get("strike")
                        if not k or abs(k - spot) / spot * 100 > band:
                            continue
                        c_oi = float(st_.get("ce_oi") or 0)
                        p_oi = float(st_.get("pe_oi") or 0)
                        ce[k] = c_oi
                        pe[k] = p_oi
                        base.setdefault(("CE", k), c_oi)
                        base.setdefault(("PE", k), p_oi)
                    cols.append({"t": bucket, "spot": round(spot, 2), "ce": ce, "pe": pe})
                if not cols:
                    self._send_json({"error": "no in-session snapshots recorded yet", "cols": []})
                    return
                # per-strike summary: where it started, where it is, net build
                last = cols[-1]
                summary = []
                for (sd, k), start in base.items():
                    if side != "BOTH" and sd != side:
                        continue
                    now = (last["ce"] if sd == "CE" else last["pe"]).get(k)
                    if now is None:
                        continue
                    summary.append({"strike": k, "side": sd, "start": start, "now": now,
                                    "chg": now - start,
                                    "pct": round((now - start) / start * 100, 1) if start else 0})
                summary.sort(key=lambda x: -abs(x["chg"]))
                self._send_json({"symbol": symbol, "day": day, "step": step, "band": band,
                                 "cols": cols, "count": len(cols),
                                 "summary": summary[:12],
                                 "spot": last["spot"]})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "cols": []})
            return

        if parsed.path == "/api/gex-history":
            # Per-minute gamma structure from today's replay snapshots.
            # The archive already records the whole chain every minute, so the
            # heatmap and the flip time-series come free - no extra NSE load.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            day = qs.get("date", [time.strftime("%Y-%m-%d")])[0]
            try:
                step = max(1, int(qs.get("step", ["5"])[0]))       # minutes per column
            except Exception:
                step = 5
            path = _os.path.join(_REPLAY_DIR, f"{symbol}_{day}.jsonl")
            if not _os.path.exists(path):
                self._send_json({"error": "no replay data for that day", "cols": []})
                return
            try:
                import math as _m
                def _norm_cdf(x):
                    return 0.5 * (1.0 + _m.erf(x / _m.sqrt(2.0)))
                def _gamma(S, K, T, iv, r=0.07):
                    if S <= 0 or K <= 0 or T <= 0 or iv <= 0.01:
                        return 0.0
                    sq = iv * _m.sqrt(T)
                    d1 = (_m.log(S / K) + (r + iv * iv / 2) * T) / sq
                    pdf = _m.exp(-d1 * d1 / 2) / _m.sqrt(2 * _m.pi)
                    return pdf / (S * sq)

                cols, last_bucket = [], None
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            s = json.loads(line)
                        except Exception:
                            continue
                        ts = s.get("_replay_ts")
                        spot = s.get("underlying_value")
                        strikes = s.get("strikes") or []
                        if not ts or not spot or not strikes:
                            continue
                        bucket = int(ts // (step * 60)) * (step * 60)
                        if bucket == last_bucket:
                            continue                     # one column per bucket
                        last_bucket = bucket
                        dte = max(0.25, s.get("dte") or 1)
                        T = dte / 365.0
                        lot = s.get("lot_size") or 75
                        per_strike, near = {}, []
                        for st_ in strikes:
                            k = st_.get("strike")
                            if not k or abs(k - spot) / spot > 0.05:
                                continue
                            gc = _gamma(spot, k, T, (st_.get("ce_iv") or 0) / 100.0)
                            gp = _gamma(spot, k, T, (st_.get("pe_iv") or 0) / 100.0)
                            # same naive dealer convention as the client GEX panel
                            gex = (gc * (st_.get("ce_oi") or 0) - gp * (st_.get("pe_oi") or 0)) * lot * spot * spot * 0.01
                            per_strike[k] = round(gex)
                            near.append((gex, st_))
                        cum = sum(g for g, _s in near)
                        flip = gamma_flip([s_ for _g, s_ in near], spot, T, cum)
                        flip = round(flip, 1) if flip else None
                        king = max(per_strike.items(), key=lambda kv: abs(kv[1]))[0] if per_strike else None
                        cols.append({"t": bucket, "spot": round(spot, 2),
                                     "gex": per_strike, "total": round(cum),
                                     "flip": flip, "king": king})
                self._send_json({"symbol": symbol, "day": day, "step": step,
                                 "cols": cols, "count": len(cols)})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "cols": []})
            return

        if parsed.path == "/api/oi-migration":
            # Intraday OI velocity from TODAY's replay snapshots: compares the
            # latest snapshot's per-strike OI against snapshots ~30 and ~60 min
            # earlier. Shows which walls are BUILDING (absorbing fresh writing)
            # and which are DECAYING — the live version of the static OI panel.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            day = qs.get("date", [time.strftime("%Y-%m-%d")])[0]
            path = _os.path.join(_REPLAY_DIR, f"{symbol}_{day}.jsonl")
            try:
                if not _os.path.exists(path):
                    self._send_json({"error": "no replay data yet today — snapshots record while the chain auto-refreshes", "rows": []})
                    return
                snaps = []
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            snaps.append(json.loads(line))
                        except Exception:
                            continue
                if len(snaps) < 2:
                    self._send_json({"error": "need ≥2 snapshots (≈2 min of recording)", "rows": []})
                    return
                latest = snaps[-1]
                t_now = latest.get("_replay_ts", 0)
                def _closest(mins):
                    tgt = t_now - mins * 60
                    return min(snaps[:-1], key=lambda s: abs(s.get("_replay_ts", 0) - tgt))
                s30, s60 = _closest(30), _closest(60)
                def _oi_map(snap):
                    m = {}
                    for st in snap.get("strikes", []):
                        m[st.get("strike")] = (st.get("ce_oi") or 0, st.get("pe_oi") or 0)
                    return m
                mNow, m30, m60 = _oi_map(latest), _oi_map(s30), _oi_map(s60)
                spot = latest.get("underlying_value") or 0
                rows = []
                for k, (ce, pe) in mNow.items():
                    if k is None or not spot or abs(k - spot) / spot > 0.04:
                        continue
                    c30, p30 = m30.get(k, (ce, pe))
                    c60, p60 = m60.get(k, (ce, pe))
                    rows.append({"strike": k,
                                 "ce_oi": ce, "pe_oi": pe,
                                 "ce_d30": ce - c30, "pe_d30": pe - p30,
                                 "ce_d60": ce - c60, "pe_d60": pe - p60})
                rows.sort(key=lambda r: -(abs(r["ce_d60"]) + abs(r["pe_d60"])))
                mins30 = round((t_now - s30.get("_replay_ts", t_now)) / 60)
                mins60 = round((t_now - s60.get("_replay_ts", t_now)) / 60)
                self._send_json({"symbol": symbol, "spot": spot, "rows": rows[:14],
                                 "win30": mins30, "win60": mins60,
                                 "asOf": time.strftime("%H:%M:%S", time.localtime(t_now)),
                                 "nSnaps": len(snaps)})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "rows": []})
            return

        if parsed.path == "/api/replay-ohlc":
            # Daily OHLC per recorded replay day, extracted from each day's
            # snapshots (open = first, close = last, H/L = min/max of spot).
            # This is the fuel for the client-side "Claims on Trial" tests —
            # the history grows automatically each day the dashboard runs.
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            try:
                out = []
                for day in _replay_dates(symbol):
                    path = _os.path.join(_REPLAY_DIR, f"{symbol}_{day}.jsonl")
                    # Each day's file was re-read and every snapshot re-parsed
                    # on every request, from every browser. A past day never
                    # changes, so the summary is cached against the file's
                    # size and mtime and only today's file is ever re-read.
                    try:
                        st_ = _os.stat(path)
                        ck = (path, st_.st_size, int(st_.st_mtime))
                    except Exception:
                        ck = None
                    if ck and _replay_ohlc_cache.get(path, (None,))[0] == ck:
                        row = _replay_ohlc_cache[path][1]
                        if row:
                            out.append(row)
                        continue
                    vals, ts0 = [], None
                    try:
                        with open(path, encoding="utf-8") as f:
                            for line in f:
                                try:
                                    s = json.loads(line)
                                    v = s.get("underlying_value")
                                    if v:
                                        vals.append(float(v))
                                except Exception:
                                    continue
                    except Exception:
                        continue
                    row = ({"day": day, "O": vals[0], "H": max(vals), "L": min(vals),
                            "C": vals[-1], "n": len(vals)} if len(vals) >= 3 else None)
                    if ck:
                        _replay_ohlc_cache[path] = (ck, row)
                    if row:
                        out.append(row)
                self._send_json({"symbol": symbol, "days": out, "count": len(out)})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "days": []})
            return

        if parsed.path == "/api/replay-index":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            day = qs.get("date", [time.strftime("%Y-%m-%d")])[0]
            self._send_json(_replay_index(symbol, day))
            return

        if parsed.path == "/api/replay-snap":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            day = qs.get("date", [time.strftime("%Y-%m-%d")])[0]
            try:
                idx = int(qs.get("i", ["0"])[0])
            except ValueError:
                idx = 0
            snap = _replay_snapshot(symbol, day, idx)
            if snap is None:
                self._send_json({"error": "snapshot not found"}, status=404)
            else:
                self._send_json(snap)
            return

        if parsed.path == "/api/oi-timeline":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            self._send_json(_oi_timeline_grid(symbol))
            return

        if parsed.path == "/api/iv-rank":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            try:
                records = nse_history_store.read_history(symbol, days=30)
                ivs = [r["atm_iv"] for r in records if r.get("atm_iv") and r["atm_iv"] > 0]
                if len(ivs) < 5:
                    self._send_json({"symbol": symbol, "iv_rank": None,
                                     "msg": f"Need ≥5 data points, have {len(ivs)}"})
                    return
                lo, hi = min(ivs), max(ivs)
                # Return full IV history for charting (downsampled)
                iv_history = nse_history_store.downsample(
                    [{"t": r["t"], "iv": r["atm_iv"]} for r in records if r.get("atm_iv")], 300
                )
                self._send_json({
                    "symbol": symbol,
                    "iv_rank": {
                        "current": round(ivs[-1], 2) if ivs else None,
                        "low": round(lo, 2), "high": round(hi, 2),
                        "rank_pct": round((ivs[-1] - lo) / (hi - lo) * 100, 1) if hi > lo else 50.0,
                        "period_days": len(set(r["t"] // 86400 for r in records)),
                        "samples": len(ivs),
                    },
                    "iv_history": iv_history,
                })
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"IV rank calculation failed: {e}"}, status=500)
            return

        # ── 17 new historical-data scanners (explicit blocks) ────────────────
        def _scan17(mod_name, run_fn, lbl):
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            try:
                import importlib; m = importlib.import_module(mod_name)
                self._send_json(getattr(m, run_fn)(source=source, force=force))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
        def _sym17(mod_name, lbl):
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import importlib; m = importlib.import_module(mod_name)
                if mod_name == "nse_beta_scanner":
                    nr = m._load_nifty_rets(); r = m.scan_stock(symbol, nr) if nr else None
                elif mod_name == "nse_momrank_scanner":
                    r = {"error": "Per-symbol rank not available — run full scan first"}
                else:
                    r = m.scan_stock(symbol)
                self._send_json(r if r else {"error": f"No {lbl} data for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})

        if parsed.path == "/api/nr7-scanner":          _scan17("nse_nr7_scanner","run_nr7_scanner","NR7"); return
        if parsed.path == "/api/nr7-scanner/symbol":   _sym17("nse_nr7_scanner","NR7"); return
        if parsed.path == "/api/insidebar-scanner":    _scan17("nse_insidebar_scanner","run_insidebar_scanner","InsideBar"); return
        if parsed.path == "/api/insidebar-scanner/symbol": _sym17("nse_insidebar_scanner","InsideBar"); return
        if parsed.path == "/api/atrpct-scanner":       _scan17("nse_atrpct_scanner","run_atrpct_scanner","ATR%"); return
        if parsed.path == "/api/atrpct-scanner/symbol": _sym17("nse_atrpct_scanner","ATR%"); return
        if parsed.path == "/api/zscore-scanner":       _scan17("nse_zscore_scanner","run_zscore_scanner","ZScore"); return
        if parsed.path == "/api/zscore-scanner/symbol": _sym17("nse_zscore_scanner","ZScore"); return
        if parsed.path == "/api/consec-scanner":       _scan17("nse_consec_scanner","run_consec_scanner","Consecutive"); return
        if parsed.path == "/api/consec-scanner/symbol": _sym17("nse_consec_scanner","Consecutive"); return
        if parsed.path == "/api/madist-scanner":       _scan17("nse_madist_scanner","run_madist_scanner","MADist"); return
        if parsed.path == "/api/madist-scanner/symbol": _sym17("nse_madist_scanner","MADist"); return
        if parsed.path == "/api/roundnum-scanner":     _scan17("nse_roundnum_scanner","run_roundnum_scanner","RoundNum"); return
        if parsed.path == "/api/roundnum-scanner/symbol": _sym17("nse_roundnum_scanner","RoundNum"); return
        if parsed.path == "/api/sar-scanner":          _scan17("nse_sar_scanner","run_sar_scanner","SAR"); return
        if parsed.path == "/api/sar-scanner/symbol":   _sym17("nse_sar_scanner","SAR"); return
        if parsed.path == "/api/donchian-scanner":     _scan17("nse_donchian_scanner","run_donchian_scanner","Donchian"); return
        if parsed.path == "/api/donchian-scanner/symbol": _sym17("nse_donchian_scanner","Donchian"); return
        if parsed.path == "/api/aroon-scanner":        _scan17("nse_aroon_scanner","run_aroon_scanner","Aroon"); return
        if parsed.path == "/api/aroon-scanner/symbol": _sym17("nse_aroon_scanner","Aroon"); return
        if parsed.path == "/api/hv-scanner":           _scan17("nse_hv_scanner","run_hv_scanner","HV"); return
        if parsed.path == "/api/hv-scanner/symbol":    _sym17("nse_hv_scanner","HV"); return
        if parsed.path == "/api/stage-scanner":        _scan17("nse_stage_scanner","run_stage_scanner","Stage"); return
        if parsed.path == "/api/stage-scanner/symbol": _sym17("nse_stage_scanner","Stage"); return
        if parsed.path == "/api/beta-scanner":         _scan17("nse_beta_scanner","run_beta_scanner","Beta"); return
        if parsed.path == "/api/beta-scanner/symbol":  _sym17("nse_beta_scanner","Beta"); return
        if parsed.path == "/api/squeeze-scanner":      _scan17("nse_squeeze_scanner","run_squeeze_scanner","Squeeze"); return
        if parsed.path == "/api/squeeze-scanner/symbol": _sym17("nse_squeeze_scanner","Squeeze"); return
        if parsed.path == "/api/elder-scanner":        _scan17("nse_elder_scanner","run_elder_scanner","Elder"); return
        if parsed.path == "/api/elder-scanner/symbol": _sym17("nse_elder_scanner","Elder"); return
        if parsed.path == "/api/swing-scanner":        _scan17("nse_swing_scanner","run_swing_scanner","Swing"); return
        if parsed.path == "/api/swing-scanner/symbol": _sym17("nse_swing_scanner","Swing"); return
        if parsed.path == "/api/momrank-scanner":      _scan17("nse_momrank_scanner","run_momrank_scanner","MomRank"); return
        if parsed.path == "/api/momrank-scanner/symbol": _sym17("nse_momrank_scanner","MomRank"); return

        # ── RS / CPR / Stoch / WilliamsR / CCI / Ichimoku / Darvas / Confluence ──
        for _path, _mod, _run_fn, _scan_fn, _lbl in [
            ("/api/rs-scanner",         "nse_rs_scanner",          "run_rs_scanner",          "scan_stock",   "RS"),
            ("/api/cpr-scanner",        "nse_cpr_scanner",         "run_cpr_scanner",         "scan_stock",   "CPR"),
            ("/api/stoch-scanner",      "nse_stoch_scanner",       "run_stoch_scanner",       "scan_stock",   "Stochastic"),
            ("/api/williamsr-scanner",  "nse_williamsr_scanner",   "run_williamsr_scanner",   "scan_stock",   "Williams%R"),
            ("/api/cci-scanner",        "nse_cci_scanner",         "run_cci_scanner",         "scan_stock",   "CCI"),
            ("/api/ichimoku-scanner",   "nse_ichimoku_scanner",    "run_ichimoku_scanner",    "scan_stock",   "Ichimoku"),
            ("/api/darvas-scanner",     "nse_darvas_scanner",      "run_darvas_scanner",      "scan_stock",   "Darvas"),
            ("/api/confluence-scanner", "nse_confluence_scanner",  "run_confluence_scanner",  None,           "Confluence"),
        ]:
            if parsed.path == _path:
                source = qs.get("source",["niftyfno"])[0].lower()
                force  = qs.get("force", ["false"])[0].lower() == "true"
                try:
                    import importlib as _il; _m = _il.import_module(_mod)
                    self._send_json(getattr(_m, _run_fn)(source=source, force=force))
                except Exception as _e: self._send_json({"stocks":[],"error":str(_e),"count":0,"total":0})
                return
            if _scan_fn and parsed.path == _path + "/symbol":
                symbol = qs.get("symbol",[""])[0].upper().strip()
                if not symbol: self._send_json({"error":"symbol required"}); return
                try:
                    import importlib as _il; _m = _il.import_module(_mod)
                    if _mod == "nse_rs_scanner":
                        nr = _m._load_nifty_close(); r = _m.scan_stock(symbol, nr) if nr else None
                    else:
                        r = getattr(_m, _scan_fn)(symbol)
                    self._send_json(r if r else {"error":f"No {_lbl} data for {symbol}"})
                except Exception as _e: self._send_json({"error":str(_e),"symbol":symbol})
                return

        # ── Bollinger Band Scanner ────────────────────────────────────
        if parsed.path in ("/api/bb-scanner", "/api/bollinger-scanner"):
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            try:
                import nse_bb_scanner as _bb; self._send_json(_bb.run_bb_scanner(source=source,force=force))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/bb-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_bb_scanner as _bb; r = _bb.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No BB data for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── MACD Scanner ───────────────────────────────────────────────
        if parsed.path == "/api/macd-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            try:
                import nse_macd_scanner as _mc; self._send_json(_mc.run_macd_scanner(source=source,force=force))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/macd-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_macd_scanner as _mc; r = _mc.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No MACD data for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── ADX Scanner ───────────────────────────────────────────────
        if parsed.path == "/api/adx-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            try:
                import nse_adx_scanner as _ax; self._send_json(_ax.run_adx_scanner(source=source,force=force))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/adx-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_adx_scanner as _ax; r = _ax.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No ADX data for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── Breakout Scanner ──────────────────────────────────────────
        if parsed.path == "/api/breakout-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            try:
                import nse_breakout_scanner as _bk; self._send_json(_bk.run_breakout_scanner(source=source,force=force))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/breakout-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_breakout_scanner as _bk; r = _bk.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No breakout for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── S/R Cluster Scanner ───────────────────────────────────────
        if parsed.path == "/api/sr-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            try:
                import nse_sr_scanner as _sr; self._send_json(_sr.run_sr_scanner(source=source,force=force))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/sr-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_sr_scanner as _sr; r = _sr.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No S/R clusters for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── Price Pattern Scanner ─────────────────────────────────────
        if parsed.path == "/api/pattern-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            try:
                import nse_pattern_scanner as _pp; self._send_json(_pp.run_pattern_scanner(source=source,force=force))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/pattern-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_pattern_scanner as _pp; r = _pp.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No patterns detected for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── Correlation Scanner ───────────────────────────────────────
        if parsed.path == "/api/correlation-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            try:
                import nse_correlation_scanner as _cr; self._send_json(_cr.run_correlation_scanner(source=source,force=force))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/correlation-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_correlation_scanner as _cr
                import nse_correlation_scanner as _cr2
                nr = _cr2._load_nifty_returns()
                r  = _cr.scan_stock(symbol, nr) if nr else None
                self._send_json(r if r else {"error":"Nifty CSV not found or insufficient data"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── RSI Scanner ────────────────────────────────────────────────
        if parsed.path == "/api/rsi-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            ttl    = int(qs.get("ttl",["300"])[0])
            try:
                import nse_rsi_scanner as _rs  # noqa: PLC0415
                self._send_json(_rs.run_rsi_scanner(source=source,force=force,ttl=ttl))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/rsi-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_rsi_scanner as _rs  # noqa: PLC0415
                r = _rs.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No data for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── Gap Scanner ─────────────────────────────────────────────────
        if parsed.path == "/api/gap-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            ttl    = int(qs.get("ttl",["300"])[0])
            try:
                import nse_gap_scanner as _gs  # noqa: PLC0415
                self._send_json(_gs.run_gap_scanner(source=source,force=force,ttl=ttl))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/gap-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_gap_scanner as _gs  # noqa: PLC0415
                r = _gs.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No data for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── Momentum / ROC Scanner ──────────────────────────────────────
        if parsed.path == "/api/momentum-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            ttl    = int(qs.get("ttl",["300"])[0])
            try:
                import nse_momentum_scanner as _ms  # noqa: PLC0415
                self._send_json(_ms.run_momentum_scanner(source=source,force=force,ttl=ttl))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/momentum-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_momentum_scanner as _ms  # noqa: PLC0415
                r = _ms.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No data for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        # ── Candlestick Pattern Scanner ─────────────────────────────────
        if parsed.path == "/api/candle-scanner":
            source = qs.get("source",["niftyfno"])[0].lower()
            force  = qs.get("force", ["false"])[0].lower() == "true"
            ttl    = int(qs.get("ttl",["300"])[0])
            try:
                import nse_candle_scanner as _cs  # noqa: PLC0415
                self._send_json(_cs.run_candle_scanner(source=source,force=force,ttl=ttl))
            except Exception as e: self._send_json({"stocks":[],"error":str(e),"count":0,"total":0})
            return
        if parsed.path == "/api/candle-scanner/symbol":
            symbol = qs.get("symbol",[""])[0].upper().strip()
            if not symbol: self._send_json({"error":"symbol required"}); return
            try:
                import nse_candle_scanner as _cs  # noqa: PLC0415
                r = _cs.scan_stock(symbol)
                self._send_json(r if r else {"error":f"No pattern detected for {symbol}"})
            except Exception as e: self._send_json({"error":str(e),"symbol":symbol})
            return

        if parsed.path == "/api/volume-scanner":
            source = qs.get("source", ["niftyfno"])[0].lower()
            force  = qs.get("force",  ["false"])[0].lower() == "true"
            ttl    = int(qs.get("ttl", ["300"])[0])
            try:
                import nse_volume_scanner as _vs  # noqa: PLC0415
                self._send_json(_vs.run_volume_scanner(source=source, force=force, ttl=ttl))
            except Exception as e:  # noqa: BLE001
                self._send_json({"stocks": [], "error": str(e), "count": 0, "total": 0})
            return

        if parsed.path == "/api/volume-scanner/symbol":
            symbol = qs.get("symbol", [""])[0].upper().strip()
            if not symbol:
                self._send_json({"error": "symbol parameter required"}); return
            try:
                import nse_volume_scanner as _vs  # noqa: PLC0415
                r = _vs.scan_stock(symbol)
                self._send_json(r if r else {"error": f"No volume data for {symbol}"})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "symbol": symbol})
            return

        if parsed.path == "/api/52week-scanner":
            source = qs.get("source", ["niftyfno"])[0].lower()
            force  = qs.get("force",  ["false"])[0].lower() == "true"
            ttl    = int(qs.get("ttl", ["300"])[0])
            try:
                import nse_52week_scanner as _wk  # noqa: PLC0415
                self._send_json(_wk.run_52week_scanner(source=source, force=force, ttl=ttl))
            except Exception as e:  # noqa: BLE001
                self._send_json({"stocks": [], "error": str(e), "count": 0, "total": 0})
            return

        if parsed.path == "/api/52week-scanner/symbol":
            symbol = qs.get("symbol", [""])[0].upper().strip()
            if not symbol:
                self._send_json({"error": "symbol parameter required"}); return
            try:
                import nse_52week_scanner as _wk  # noqa: PLC0415
                r = _wk.scan_stock(symbol)
                self._send_json(r if r else {"error": f"Insufficient history for {symbol}"})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "symbol": symbol})
            return

        if parsed.path == "/api/trend-scanner/symbol":
            symbol = qs.get("symbol", [""])[0].upper().strip()
            if not symbol:
                self._send_json({"error": "symbol parameter required"})
                return
            try:
                import nse_trend_scanner as _ts  # noqa: PLC0415
                result = _ts.scan_stock(symbol)
                if result is None:
                    self._send_json({"error": f"No data for {symbol} — CSV missing or insufficient rows"})
                else:
                    self._send_json(result)
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "symbol": symbol})
            return

        if parsed.path == "/api/trend-scanner":
            source = qs.get("source", ["niftyfno"])[0].lower()
            force  = qs.get("force",  ["false"])[0].lower() == "true"
            ttl    = int(qs.get("ttl", ["300"])[0])
            try:
                import nse_trend_scanner as _ts  # noqa: PLC0415
                self._send_json(_ts.run_trend_scanner(source=source, force=force, ttl=ttl))
            except Exception as e:  # noqa: BLE001
                self._send_json({"stocks": [], "error": str(e), "count": 0, "total": 0})
            return

        if parsed.path == "/api/pivot-scanner":
            mode       = qs.get("mode",       ["daily"])[0].lower()
            pivot_type = qs.get("pivot_type", ["fibonacci"])[0].lower()
            source     = qs.get("source",     ["fno"])[0].lower()
            live       = qs.get("live",       ["false"])[0].lower() == "true"
            force      = qs.get("force",      ["false"])[0].lower() == "true"
            ttl        = int(qs.get("ttl",    ["300"])[0])
            try:
                import nse_pivot_scanner as _ps  # noqa: PLC0415
                from nse_options_strategy import API_HEADERS, NSE_OC_PAGE  # noqa: PLC0415
                ftch = (_shared_fetcher if (
                    _shared_fetcher and getattr(_shared_fetcher, "_warmed", False)
                    and (time.time() - _shared_fetcher_ts) < _SHARED_FETCHER_MAX_AGE
                ) else None)
                h = None
                if ftch:
                    h = dict(API_HEADERS); h["Referer"] = NSE_OC_PAGE
                result = _ps.run_scanner(mode=mode, pivot_type=pivot_type, source=source,
                                         live=live, fetcher=ftch, headers=h,
                                         force=force, ttl=ttl)
                self._send_json(result)
            except Exception as e:  # noqa: BLE001
                self._send_json({"stocks": [], "error": str(e), "count": 0, "total": 0})
            return

        if parsed.path == "/api/pivot-scanner/symbols":
            try:
                import nse_pivot_scanner as _ps  # noqa: PLC0415
                syms = _ps.load_all_csv_symbols()
                self._send_json({"symbols": syms, "count": len(syms)})
            except Exception as e:  # noqa: BLE001
                self._send_json({"symbols": [], "error": str(e)})
            return

        if parsed.path == "/api/pivot-scanner/symbol":
            symbol     = qs.get("symbol",     [""])[0].upper().strip()
            mode       = qs.get("mode",       ["daily"])[0].lower()
            pivot_type = qs.get("pivot_type", ["fibonacci"])[0].lower()
            if not symbol:
                self._send_json({"error": "symbol parameter required"})
                return
            try:
                import nse_pivot_scanner as _ps  # noqa: PLC0415
                self._send_json(_ps.lookup_symbol(symbol, mode=mode, pivot_type=pivot_type))
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "symbol": symbol})
            return

        if parsed.path in ("/api/pivot-scanner/debug", "/api/pivot-scanner-debug"):
            symbol = qs.get("symbol", [""])[0].upper().strip()
            try:
                import nse_pivot_scanner as _ps  # noqa: PLC0415
                if symbol:
                    self._send_json(_ps.debug_symbol(symbol))
                else:
                    # Return global state + first 3 symbols as sample
                    syms = _ps.load_fno_symbols()
                    sample = [_ps.debug_symbol(s) for s in syms[:3]]
                    self._send_json({
                        "data_dir":        str(_ps.DATA_DIR),
                        "fno_file":        str(_ps.FNO_FILE),
                        "data_dir_exists": _ps.DATA_DIR.exists(),
                        "fno_file_exists": _ps.FNO_FILE.exists(),
                        "total_symbols":   len(syms),
                        "first_3_symbols": syms[:3],
                        "sample_debug":    sample,
                    })
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e)})
            return

        if parsed.path == "/api/strength-rank":
            # F&O strength ranking.
            #
            # This was first built on /api/equity-stockIndices, which now 404s
            # for every index name - the endpoint appears to have been retired.
            # Rebuilt on quote-equity instead, which the dashboard already uses
            # successfully for the stock watchlist, so it works wherever that
            # works. The trade-off is one request per symbol, so results are
            # cached for 60s and the universe is capped per call; the scan runs
            # in a thread pool to keep it to a few seconds rather than a minute.
            #
            # Score is disclosed, not proprietary:
            #   60% today's % change
            #   25% position within today's own range (holding vs fading)
            #   15% range-normalised move (2% in a quiet name > 2% in a wild one)
            try:
                top = max(5, min(50, int(qs.get("top", ["15"])[0])))
            except Exception:
                top = 15
            try:
                universe_cap = max(20, min(220, int(qs.get("cap", ["120"])[0])))
            except Exception:
                universe_cap = 120
            live = _stream_equities()
            if live:                                  # the F&O stocks already streaming: no request at all
                rows = [r for r in (_strength_row(s, {"price": q["lastPrice"], "prevClose": q["previousClose"],
                                                      "high": q["dayHigh"], "low": q["dayLow"], "open": q["open"]})
                                    for s, q in live.items()) if r]
                rows.sort(key=lambda x: -x["score"])
                n = min(top, len(rows) // 2)          # never the same name on both lists
                self._send_json({"index": f"F&O stocks on the {BROKER_NAME} stream", "requested": "auto",
                                 "count": len(rows), "scanned": len(rows), "strong": rows[:n],
                                 "weak": rows[-n:][::-1] if n else [], "asOf": time.strftime("%H:%M:%S")})
                return
            ftch = _shared_fetcher if (_shared_fetcher and getattr(_shared_fetcher, "_warmed", False)) else None
            if ftch is None:
                self._send_json({"error": "no stock prices on the stream yet - open the Constituents panel or load a chain", "rows": []})
                return
            try:
                global _strength_cache
                try:
                    _strength_cache
                except NameError:
                    _strength_cache = {}
                ckey = f"rank|{universe_cap}"
                hit = _strength_cache.get(ckey)
                if hit and time.time() - hit[0] < 60:
                    self._send_json(hit[1])
                    return

                # ── universe: the F&O list, from whichever source has it ──
                syms, src = [], None
                try:
                    # module-level import - a local "import nse_lot_sizes" here
                    # made the name local to all of do_GET and broke
                    # /api/fno-symbols with UnboundLocalError
                    syms = [s.upper() for s in (nse_lot_sizes.get_fno_symbol_list() or [])]
                    if syms:
                        src = "nse_lot_sizes"
                except Exception:
                    pass
                if not syms:
                    # fall back to the lot-size table's own keys
                    try:
                        tbl = getattr(nse_lot_sizes, "LOT_SIZES", None) or getattr(nse_lot_sizes, "_LOTS", None)
                        if isinstance(tbl, dict):
                            syms = [k.upper() for k in tbl if k.upper() not in
                                    ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50")]
                            src = "lot-size table"
                    except Exception:
                        pass
                if not syms:
                    self._send_json({"error": "no F&O symbol list available - "
                                              "nse_lot_sizes.get_fno_symbol_list() returned nothing, "
                                              "so there is no universe to rank",
                                     "rows": []})
                    return
                syms = syms[:universe_cap]

                from nse_options_strategy import API_HEADERS, NSE_OC_PAGE
                h = dict(API_HEADERS)
                h["Referer"] = NSE_OC_PAGE

                def _one(sym):
                    try:
                        return _strength_row(sym, fetch_live_stock(sym, ftch, h) or {})
                    except Exception:
                        return None

                from concurrent.futures import ThreadPoolExecutor
                rows = []
                with ThreadPoolExecutor(max_workers=8) as pool:
                    for res in pool.map(_one, syms):
                        if res:
                            rows.append(res)
                if not rows:
                    self._send_json({"error": f"no quotes returned for any of {len(syms)} symbols - "
                                              "the warmed session may have expired; reload an option chain",
                                     "rows": []})
                    return
                rows.sort(key=lambda x: -x["score"])
                out = {"index": f"F&O universe ({src})", "requested": "fno",
                       "count": len(rows), "scanned": len(syms),
                       "strong": rows[:top], "weak": rows[-top:][::-1],
                       "asOf": time.strftime("%H:%M:%S")}
                _strength_cache[ckey] = (time.time(), out)
                self._send_json(out)
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "rows": []})
            return

        if parsed.path == "/api/watchlist-prices":
            # Batch live prices for the stock watchlist (TradingView-style rows).
            # ?symbols=RELIANCE,TCS,BALAMINES — live fetch per symbol via the
            # warmed session, NO caching. Capped to 20 symbols per request.
            raw_syms = qs.get("symbols", [""])[0]
            syms = [s.strip().upper() for s in raw_syms.split(",") if s.strip()][:20]
            if not syms:
                self._send_json({"error": "symbols parameter required"}, status=400)
                return
            ftch = (_shared_fetcher if (
                _shared_fetcher and getattr(_shared_fetcher, "_warmed", False)
                and (time.time() - _shared_fetcher_ts) < _SHARED_FETCHER_MAX_AGE
            ) else None)
            if ftch is None:
                self._send_json({"error": "NSE session not warmed — load an option chain first.",
                                 "quotes": {}})
                return
            h = None
            try:
                from nse_options_strategy import API_HEADERS, NSE_OC_PAGE  # noqa: PLC0415
                h = dict(API_HEADERS); h["Referer"] = NSE_OC_PAGE
            except Exception:
                h = None
            quotes = {}
            for s in syms:
                q = fetch_live_stock(s, ftch, h)
                if q:
                    quotes[s] = {"price": q["price"], "change": q.get("change", 0),
                                 "pChange": q.get("pChange", 0), "H": q["H"], "L": q["L"]}
            self._send_json({"quotes": quotes, "count": len(quotes),
                             "asOf": time.strftime("%H:%M:%S")})
            return

        if parsed.path == "/api/stock-search":
            q = qs.get("q", [""])[0].strip().upper()
            try:
                self._send_json(_stock_search(q))
            except Exception as e:  # noqa: BLE001
                self._send_json({"results": [], "error": str(e)})
            return

        if parsed.path == "/api/stock-pivot":
            sym        = qs.get("symbol", [""])[0].strip().upper()
            mode       = qs.get("mode",       ["daily"])[0].lower()
            pivot_type = qs.get("pivot_type", ["fibonacci"])[0].lower()
            if not sym:
                self._send_json({"error": "symbol required"}, status=400)
                return
            try:
                import nse_pivot_scanner as _ps  # noqa: PLC0415
                # Live-price fetcher (shared session if warmed).
                ftch = (_shared_fetcher if (
                    _shared_fetcher and getattr(_shared_fetcher, "_warmed", False)
                    and (time.time() - _shared_fetcher_ts) < _SHARED_FETCHER_MAX_AGE
                ) else None)
                h = None
                if ftch:
                    try:
                        from nse_options_strategy import API_HEADERS, NSE_OC_PAGE  # noqa: PLC0415
                        h = dict(API_HEADERS); h["Referer"] = NSE_OC_PAGE
                    except Exception:
                        h = None

                # PRIMARY: live NSE quote (no caching). Works for any equity —
                # index-constituent or not — via the warmed session.
                live = fetch_live_stock(sym, ftch, h) if ftch else None
                ohlc = None
                price = 0.0
                is_live = False
                data_src = ""
                if live:
                    ohlc = {"O": live["O"], "H": live["H"], "L": live["L"], "C": live["C"]}
                    price = live["price"]
                    is_live = True
                    data_src = live.get("source", "nse-live")
                else:
                    # FALLBACK: local CSV only if the user happens to have one.
                    ohlc_csv, ohlc_err = (_ps.get_weekly_ohlc(sym) if mode == "weekly" else _ps.get_daily_ohlc(sym))
                    if not ohlc_csv:
                        self._send_json({"error": (
                            f"No live data for {sym} (NSE session not warmed yet — "
                            f"load an option chain first to warm it), and no local CSV. "
                            f"Detail: {ohlc_err or 'n/a'}")})
                        return
                    ohlc = ohlc_csv
                    price = float(ohlc.get("C", 0))
                    data_src = "csv"

                pivots = _ps.compute_pivots(
                    H=float(ohlc.get("H", 0)), L=float(ohlc.get("L", 0)),
                    C=float(ohlc.get("C", 0)), O=float(ohlc.get("O") or ohlc.get("C", 0)),
                    pivot_type=pivot_type,
                )
                self._send_json({
                    "symbol": sym, "price": round(price, 2),
                    "live": is_live, "source": data_src, "pivots": pivots,
                    "ohlc": {k: round(float(v), 2) for k, v in ohlc.items() if k in ("H", "L", "C", "O")},
                    "prevClose": round(float(live["prevClose"]), 2) if live else None,
                    "mode": mode, "pivot_type": pivot_type,
                })
                return
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": str(e), "symbol": sym})
            return

        if parsed.path == "/api/nifty-constituents":
            symbol = (qs.get("symbol", ["NIFTY"])[0]).upper()
            try:
                self._send_json(_constituents_once(symbol))
            except Exception as e:  # noqa: BLE001
                self._send_json({"stocks": [], "error": str(e)})
            return

        if parsed.path == "/api/fno-movers":
            rows = _stream_equities()
            self._send_json(nse_fno_movers.movers_from_stocks(rows) if rows else nse_fno_movers.get_movers())
            return

        if parsed.path == "/api/straddle-history":
            try:
                symbol = (qs.get("symbol", ["NIFTY"])[0] or "NIFTY").upper()
                records = nse_history_store.read_history(symbol, days=1)
                straddle_pts = [{"t": r["t"], "v": r["straddle_premium"]}
                                 for r in records if r.get("straddle_premium")]
                straddle_pts = nse_history_store.downsample(straddle_pts, 300)
                self._send_json({"symbol": symbol, "points": straddle_pts})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Straddle history failed: {e}"}, status=500)
            return

        # ── static files: lets other computers load the dashboard itself from
        #    this server (http://<host>:<port>/nse_dashboard.html) instead of
        #    needing a copy of the HTML on every machine.
        if parsed.path in ("/", "/index.html", "/nse_dashboard.html"):
            fname = "nse_dashboard.html"
            fpath = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), fname)
            if _os.path.exists(fpath):
                try:
                    pg = _page_load(fpath)
                    if self.headers.get("If-None-Match") == pg["etag"]:
                        self.send_response(304)
                        self.send_header("ETag", pg["etag"])
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        return
                    zipped = "gzip" in (self.headers.get("Accept-Encoding") or "")
                    body = pg["gz"] if zipped else pg["raw"]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    if zipped:
                        self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                    self.send_header("ETag", pg["etag"])
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(body)
                except Exception as e:  # noqa: BLE001
                    self._send_json({"error": f"Could not read {fname}: {e}"}, status=500)
            else:
                self._send_json({"error": f"{fname} not found next to the server script"}, status=404)
            return

        self._send_json({"error": f"Unknown route: {parsed.path}"}, status=404)

    def do_POST(self):
        if not _acc.guard(self, getattr(self.server, "_tls", False)):
            return
        parsed = urlparse(self.path)
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body_raw = self.rfile.read(content_length) if content_length else b"{}"
            body = json.loads(body_raw) if body_raw else {}
        except Exception as e:  # noqa: BLE001
            self._send_json({"error": f"Invalid request body: {e}"}, status=400)
            return

        if parsed.path == "/api/backtest":
            symbol = (body.get("symbol") or "NIFTY").upper()
            try:
                self._send_json(run_backtest(symbol, body))
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Backtest failed: {e}"}, status=500)
            return

        if parsed.path.startswith("/api/trade/"):
            _trade_post(self, parsed.path[len("/api/trade/"):], body if isinstance(body, dict) else {})
            return

        if parsed.path.startswith("/api/palerts/"):
            try:
                _pa_post(self, parsed.path, body if isinstance(body, dict) else {})
            except Exception as e:  # noqa: BLE001
                self._send_json({"ok": False, "msg": f"{type(e).__name__}: {str(e)[:160]}"})
            return

        if parsed.path == "/api/log-alert":
            ok = log_alert_outcome(body)
            self._send_json({"logged": bool(ok)})
            return

        if parsed.path == "/api/notify":
            # Relay a dashboard alert to Telegram using existing alert_config.json.
            # Rate-limited to 1 message per 5s to avoid Telegram flood limits.
            msg = str(body.get("message", "")).strip()[:500]
            if not msg:
                self._send_json({"error": "Need message"}, status=400)
                return
            try:
                cfg = nse_alerts.load_config()
                chat = cfg.get("telegram_chat_id") or cfg.get("chat_id")      # the template's key (chat_id alone never matched it)
                if not (cfg.get("enabled") and cfg.get("telegram_token") and chat):
                    self._send_json({"sent": False, "reason": "Telegram disabled — edit alert_config.json (enabled, telegram_token, chat_id)"})
                    return
                now = time.time()
                if now - getattr(self.server, "_last_notify_ts", 0) < 5:
                    self._send_json({"sent": False, "reason": "rate-limited"})
                    return
                self.server._last_notify_ts = now
                ok = nse_alerts.send_telegram_message(cfg["telegram_token"], chat, f"📊 Dashboard: {msg}")
                self._send_json({"sent": bool(ok)})
            except Exception as e:  # noqa: BLE001
                self._send_json({"sent": False, "reason": str(e)})
            return

        if parsed.path == "/api/paper-trade/open":
            try:
                symbol = body.get("symbol", "").upper()
                name = body.get("name", "Custom Strategy")
                legs = body.get("legs", [])
                lot_size = body.get("lot_size")
                if not symbol or not legs or not lot_size:
                    self._send_json({"error": "Need symbol, legs, and lot_size"}, status=400)
                    return
                trade = nse_paper_trades.open_trade(symbol, name, legs, lot_size)
                self._send_json({"trade": trade})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Could not open paper trade: {e}"}, status=500)
            return

        if parsed.path == "/api/paper-trade/close":
            try:
                trade_id = body.get("id")
                if not trade_id:
                    self._send_json({"error": "Need trade id"}, status=400)
                    return
                # recompute live P&L server-side at close time rather than
                # trusting whatever the client last displayed (avoids a
                # stale-quote mismatch between what was shown and what gets recorded)
                trades = nse_paper_trades.get_trades("open")
                trade = next((t for t in trades if t["id"] == trade_id), None)
                if not trade:
                    self._send_json({"error": "Trade not found or already closed"}, status=404)
                    return
                marks = []
                live_pnl = _compute_open_trade_pnl(trade, marks)
                if live_pnl is None:
                    self._send_json({"error": "Could not price this trade right now (expiry may have passed) — try again or check manually"}, status=502)
                    return
                closed = nse_paper_trades.close_trade(trade_id, live_pnl, body.get("reason", "manual"))
                # charges of the entry, and of the exit at today's prices with the
                # sides reversed (a bought option pays STT when it is sold)
                entry_costs = _compute_brokerage_cost(trade["legs"], trade["lot_size"])
                exit_costs = _paper_exit_cost(trade["legs"], trade["lot_size"], marks)
                total_costs = entry_costs + exit_costs
                net_pnl = live_pnl - total_costs
                # re-close with the cost-adjusted P&L
                closed = nse_paper_trades.close_trade.__func__ if False else None
                # re-read and update in place since close_trade already wrote the file
                all_trades = nse_paper_trades.load_trades()
                for t in all_trades:
                    if t["id"] == trade_id:
                        t["exit_pnl"] = round(net_pnl, 2)
                        t["brokerage_deducted"] = round(total_costs, 2)
                        closed = t
                        break
                nse_paper_trades.save_trades(all_trades)
                self._send_json({"trade": closed, "costs": {"entry": entry_costs, "exit": exit_costs, "total": total_costs}})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Could not close paper trade: {e}"}, status=500)
            return

        if parsed.path == "/api/paper-trade/delete":
            try:
                trade_id = body.get("id")
                deleted = nse_paper_trades.delete_trade(trade_id) if trade_id else False
                self._send_json({"deleted": deleted})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Could not delete paper trade: {e}"}, status=500)
            return

        if parsed.path == "/api/draft/save":
            try:
                name = body.get("name", "Untitled")
                symbol = body.get("symbol", "").upper()
                legs = body.get("legs", [])
                if not legs:
                    self._send_json({"error": "No legs to save"}, status=400)
                    return
                draft = nse_drafts.save_draft(name, symbol, legs)
                self._send_json({"draft": draft})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Could not save draft: {e}"}, status=500)
            return

        if parsed.path == "/api/draft/delete":
            try:
                draft_id = body.get("id")
                deleted = nse_drafts.delete_draft(draft_id) if draft_id else False
                self._send_json({"deleted": deleted})
            except Exception as e:  # noqa: BLE001
                self._send_json({"error": f"Could not delete draft: {e}"}, status=500)
            return

        if parsed.path == "/api/ai-suggest":
            prompt = body.get("prompt", "").strip()
            if not prompt:
                self._send_json({"error": "No prompt provided"}, status=400)
                return
            try:
                import anthropic  # noqa: PLC0415
                client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
                msg = client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=1000,
                    messages=[{"role": "user", "content": prompt}],
                )
                self._send_json({"text": msg.content[0].text})
            except ImportError:
                self._send_json({"error": "anthropic not installed — run: pip install anthropic --break-system-packages"})
            except Exception as e:  # noqa: BLE001
                err = str(e)
                if any(x in err.lower() for x in ("api_key", "authentication", "auth_")):
                    err = "ANTHROPIC_API_KEY not set. Before starting the server: export ANTHROPIC_API_KEY=sk-ant-..."
                self._send_json({"error": err})
            return

        self._send_json({"error": f"Unknown route: {parsed.path}"}, status=404)


def _fii_category(row) -> str:
    """NSE calls the field `category` and marks it ("DII **", "FII/FPI *"); the page wants FII or DII."""
    c = str(row.get("category") or row.get("name") or "").upper()
    return "DII" if c.startswith("DII") else "FII" if c.startswith(("FII", "FPI")) else c


def _fetch_fii_dii() -> dict:
    """Fetch FII/DII provisional equity activity from NSE (5-minute cache)."""
    global _fii_dii_cache, _shared_fetcher
    now = time.time()
    if _fii_dii_cache["data"] and (now - _fii_dii_cache["ts"]) < _FII_DII_TTL:
        return _fii_dii_cache["data"]
    fetcher = _shared_fetcher
    if not fetcher:
        return {"error": "Session not warmed — fetch the chain first."}
    try:
        r = fetcher.session.get(
            "https://www.nseindia.com/api/fiidiiTradeReact",
            headers={"Accept": "application/json, */*", "Referer": "https://www.nseindia.com/"},
            timeout=12,
        )
        raw = r.json()
        # NSE returns a list of dicts: date, category, buyValue, sellValue, netValue (₹ crore)
        if not isinstance(raw, list) or not raw:
            return {"error": f"Unexpected response shape from NSE"}
        # Most-recent first; take last 5 trading days
        records = []
        for row in raw[:10]:
            records.append({
                "date":      row.get("date", ""),
                "category":  _fii_category(row),
                "buy":       row.get("buyValue", 0),
                "sell":      row.get("sellValue", 0),
                "net":       row.get("netValue", 0),
            })
        data = {"records": records, "as_of": time.strftime("%H:%M:%S")}
        _fii_dii_cache = {"data": data, "ts": now}
        return data
    except Exception as e:  # noqa: BLE001
        stale = _fii_dii_cache.get("data")
        return stale if stale else {"error": str(e)}


def _build_health_response() -> dict:
    """Return server + session health metrics."""
    age = time.time() - _shared_fetcher_ts if _shared_fetcher_ts else None
    return {
        "status": "ok",
        "session_warmed":       _shared_fetcher is not None and getattr(_shared_fetcher, "_warmed", False),
        "session_age_seconds":  round(age) if age is not None else None,
        "session_fresh":        (age is not None and age < 1500),  # <25 min
        "bhavcopy_cached":      len(list(_BHAVCOPY_DIR.glob("*.csv"))),
        "uptime_seconds":       round(time.time() - _SERVER_START_TIME),
    }


def _start_session_rewarm_thread() -> None:
    """Background thread that re-warms the NSE session every 25 minutes.
    NSE's cookies typically expire after ~30 minutes of inactivity — re-warming
    proactively prevents the silent degradation where all API calls start 403ing
    mid-session without any obvious error until the server is restarted.
    """
    def _loop() -> None:
        while True:
            time.sleep(25 * 60)
            global _shared_fetcher, _shared_fetcher_ts
            fetcher = _shared_fetcher
            if fetcher and getattr(fetcher, "_warmed", False):
                try:
                    fetcher._warm_up()
                    _shared_fetcher_ts = time.time()
                    print("[i] Background session re-warm: OK")
                except Exception as e:  # noqa: BLE001
                    print(f"[!] Background session re-warm failed (non-fatal): {e}")
    t = threading.Thread(target=_loop, daemon=True, name="nse-session-rewarm")
    t.start()


def main():
    _install_log_tee()          # keep recent errors for the Diagnostics tab
    ap = argparse.ArgumentParser(description="Local API server for the NSE options dashboard")
    env = _os.environ.get
    def _envbool(name, dflt):
        v = env(name)
        return dflt if v is None else v.strip().lower() in ("1", "true", "yes", "on")

    dflt_lan  = _envbool("NSE_LAN", RUN_LAN)
    dflt_host = "0.0.0.0" if dflt_lan else "127.0.0.1"
    ap.add_argument("--port", type=int, default=int(env("NSE_PORT", RUN_PORT)))
    ap.add_argument("--host", default=dflt_host,
                    help="0.0.0.0 to serve every machine on your LAN")
    ap.add_argument("--lan", action="store_true",
                    help="shorthand for --host 0.0.0.0 (multi-computer access)")
    ap.add_argument("--no-lan", action="store_true",
                    help="force this machine only, overriding RUN_LAN in the file")
    ap.add_argument("--poll", default=env("NSE_POLL", RUN_POLL),
                    help="comma-separated symbols to keep warm in the background, "
                         "e.g. --poll NIFTY,BANKNIFTY. Browsers then read the shared "
                         "cache and NSE sees one request per symbol per cycle.")
    ap.add_argument("--poll-interval", type=float,
                    default=float(env("NSE_POLL_INTERVAL", RUN_POLL_INTERVAL)),
                    help="seconds between background polls per symbol")
    ap.add_argument("--ttl", type=float, default=None,
                    help="seconds a cached chain counts as fresh")
    args = ap.parse_args()
    if args.lan:
        args.host = "0.0.0.0"
    if args.no_lan:
        args.host = "127.0.0.1"
    if args.ttl is not None:
        globals()["_CHAIN_TTL"] = args.ttl

    nse_alerts.ensure_config_file_exists()
    alert_cfg = nse_alerts.load_config()
    alert_status = "ENABLED" if alert_cfg.get("enabled") and alert_cfg.get("telegram_token") else "disabled (edit alert_config.json to set up Telegram alerts)"

    # Start movers background worker — fetches F&O top gainers/losers every 90s
    # using the shared warmed session from the option chain fetcher.
    nse_fno_movers.start_background_worker(
        get_shared_fetcher=lambda: _shared_fetcher,
        lot_size_fetcher=nse_lot_sizes,
    )
    print("[i] F&O movers background worker started (updates every 90s after first chain fetch)")

    # Start session re-warm thread — prevents silent cookie expiry mid-session
    _start_session_rewarm_thread()

    # Background poller: keeps hot symbols warm so every browser hits cache.
    if _is_broker():
        # Do this before anything else touches the broker: connecting with a
        # stale token just fails, and the fallback to NSE would be silent.
        # Wrapped: a startup convenience must never be able to stop the
        # server from starting.
        try:
            ok_tok = _ensure_broker_token()
        except Exception as e:  # noqa: BLE001
            print(f"[{RUN_DATA_SOURCE}] token check failed ({type(e).__name__}: {e}) - continuing")
            ok_tok = False
        if not ok_tok:
            print(f"[{RUN_DATA_SOURCE}] proceeding without a valid token - option-chain "
                  "requests will fall back to NSE scraping")

    if _adapter_streams() and _is_broker():
        _tag = f"[{RUN_DATA_SOURCE}]"
        _login = _BROKER_LOGIN[RUN_DATA_SOURCE][2]
        print(f"[i] DATA_SOURCE={RUN_DATA_SOURCE}: broker stream is the source - "
              f"NSE polling and cookie warm-up are DISABLED")
        try:
            _fy = _broker()
            tv = _fy.token_validity()
            if not tv.get("valid"):
                # Say this ONCE, clearly, at startup - a token lasts until
                # ~06:00 IST tomorrow, so this is a once-a-morning step.
                print(f"{_tag} TOKEN NOT USABLE: {tv.get('reason')}")
                print(f"{_tag} Run:  python3 {_login}")
                print(f"{_tag} Falling back to NSE scraping until then.")
            if _fy.is_configured() and tv.get("valid"):
                _fy.set_tick_sink(_sse_broadcast_ticks)
                _fy.connect()
                if RUN_DATA_SOURCE == "zerodha":
                    _pa_start()                     # phone price alerts check every tick from here on
                _prime = (_os.environ.get(f"{RUN_DATA_SOURCE.upper()}_SYMBOLS")
                          or _os.environ.get("BROKER_SYMBOLS")
                          or _os.environ.get("FYERS_SYMBOLS") or "NIFTY,BANKNIFTY")
                for sym in [s.strip().upper() for s in _prime.split(",") if s.strip()]:
                    try:
                        _fy.fetch_chain(sym, None, 12)     # prime + subscribe
                        print(f"{_tag} {sym} chain primed and subscribed")
                    except Exception as e:  # noqa: BLE001
                        print(f"{_tag} {sym} prime failed: {e}")
            elif not _fy.is_configured():
                _need = "FYERS_CLIENT_ID" if RUN_DATA_SOURCE == "fyers" else "ZERODHA_API_KEY and ZERODHA_API_SECRET"
                print(f"{_tag} not configured - set {_need} in your env file and run {_login}")
        except Exception as e:  # noqa: BLE001
            print(f"{_tag} startup failed: {e}")
    elif _adapter_streams():
        print(f"[i] DATA_SOURCE={RUN_DATA_SOURCE}: broker stream is the source - "
              f"NSE polling and cookie warm-up are DISABLED")
        try:
            import nse_adapter_arrow as _arrow
            if _arrow.is_configured():
                # ticks flow: broker WebSocket -> adapter -> SSE -> browsers.
                # _sse_broadcast already elects one speaker per machine for
                # alerts; price ticks go to every tab (no election needed).
                _arrow.set_tick_sink(_sse_broadcast_ticks)
                _arrow.connect()
                for sym in [s.strip().upper() for s in
                            _os.environ.get("ARROW_SYMBOLS", "NIFTY,BANKNIFTY").split(",") if s.strip()]:
                    try:
                        _arrow.fetch_chain(sym, None, 12)   # prime + subscribe
                        print(f"[arrow] {sym} chain primed and subscribed")
                    except Exception as e:  # noqa: BLE001
                        print(f"[arrow] {sym} prime failed: {e}")
            else:
                print("[arrow] not configured - fill ARROW_APP_ID and credentials in .env")
        except Exception as e:  # noqa: BLE001
            print(f"[arrow] startup failed: {e}")
    elif args.poll:
        _start_poller([s.strip() for s in args.poll.split(",")], args.poll_interval)

    if _envbool("NSE_KEEP_AWAKE", RUN_KEEP_AWAKE):
        print(f"[i] Keep-awake: {_keep_awake(True)}")
        print("[i] Note: this prevents IDLE sleep. If you close a laptop lid or "
              "choose Sleep from the menu, the machine still sleeps - "
              "connect power and set the display to sleep rather than the system.")
    if _envbool("NSE_REFRESH_WEIGHTS", RUN_REFRESH_WEIGHTS):
        print("[weights] NSE_REFRESH_WEIGHTS is on - fetching live constituent weights")
        try:
            # The refresh needs a live NSE session. Build one here rather than
            # assuming a helper exists: an undefined name in a startup path is
            # a crash, and a startup convenience must never stop the server.
            # (the session is opened inside the refresh now - this called a
            # warm_up() that does not exist, so the session was never warmed)
            _rep: dict = {}
            _refresh_all_weights(report=_rep)
            for _s, _r in _rep.items():
                print(f"[weights] {_s}: {_r}")
        except Exception as e:  # noqa: BLE001
            print(f"[weights] refresh failed ({type(e).__name__}: {e}) "
                  f"- using whatever is on disk")
    else:
        _load_index_weights()
    # today's file first, before anything can append to it; the rest of the
    # archive in the background
    try:
        _migrate_replay_units(only_today=True)
    except Exception as _ue:  # noqa: BLE001
        print(f"[units] migration skipped: {_ue}")
    threading.Thread(target=_migrate_replay_units, daemon=True).start()
    _start_janitor()
    _start_cleanup()
    if RUN_DATA_SOURCE == "zerodha":
        threading.Thread(target=_trend_loop, daemon=True, name="trend").start()
    if _envbool("NSE_RECONCILE", RUN_RECONCILE):
        _start_reconciler([s.strip() for s in (args.poll or "NIFTY").split(",")],
                          float(_os.environ.get("NSE_RECONCILE_INTERVAL", RUN_RECONCILE_INTERVAL)))
    server = _QuietThreadingHTTPServer((args.host, args.port), Handler)
    # ── HTTPS (NSE_HTTPS=1, or your own NSE_TLS_CERT / NSE_TLS_KEY) ──
    _scheme = "http"
    if _envbool("NSE_HTTPS", False) or (env("NSE_TLS_CERT") and env("NSE_TLS_KEY")):
        try:
            _cert, _key, _own = _acc.tls_files(_os.path.dirname(_os.path.abspath(__file__)))
            if _own:
                _dns, _ips = _acc.ensure_cert(_cert, _key)
                print(f"[tls] self-signed certificate {_cert} covers: {', '.join(_dns + _ips)}")
                if not (env("NSE_PUBLIC_IP") or env("NSE_PUBLIC_HOST")):
                    print("[tls] NSE_PUBLIC_IP is not set - the certificate does not name your static IP yet")
            _acc.wrap_listener(server, _acc.server_context(_cert, _key))
            server._tls = True
            _scheme = "https"
            if _own:        # own thread: the password prompt must not hold up the server
                threading.Thread(target=_acc.trust_cert, args=(_cert,), daemon=True).start()
            print(f"[tls] http://...:{args.port} redirects to https://...:{args.port}")
        except Exception as e:  # noqa: BLE001
            print(f"[tls] HTTPS could NOT be started ({type(e).__name__}: {e}) - exiting rather than serving plain http by mistake")
            raise SystemExit(1)
    if _acc.token_ok():
        print(f"[access] outside (non-LAN) clients must sign in with NSE_ACCESS_TOKEN"
              f"{'; the LAN too (NSE_AUTH_LAN)' if env('NSE_AUTH_LAN') else ''}")
    else:
        print("[access] outside (non-LAN) clients are REFUSED: set NSE_ACCESS_TOKEN (12+ characters) in env to allow them"
              + (f" - it is set but too short ({len(_acc.token())})" if _acc.token() else ""))
    # Build stamp: printed so you can confirm at a glance which version is
    # actually running. Several rounds of "still not working" turned out to be
    # an older file still in place, which no amount of code fixing can cure.
    _feat = []
    for name, present in (("yahoo-backfill", "_yahoo_intraday" in globals()),
                          ("candles-debug", True),
                          ("alert-stream", "_sse_broadcast" in globals()),
                          ("keep-awake", "_keep_awake" in globals())):
        _feat.append(f"{name}:{'yes' if present else 'NO'}")
    print(f"[i] Build 2026-08-21 · {' · '.join(_feat)}")
    print(f"[i] NSE chain server running at {_scheme}://{args.host}:{args.port}")
    if args.host == "0.0.0.0":
        try:
            import socket as _sock
            s = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80)); lan_ip = s.getsockname()[0]; s.close()
        except Exception:
            lan_ip = "<this-machine-ip>"
        print(f"[i] LAN mode: other computers open  {_scheme}://{lan_ip}:{args.port}/nse_dashboard.html")
        if env("NSE_PUBLIC_IP") or env("NSE_PUBLIC_HOST"):
            print(f"[i] From outside (router must forward TCP {args.port} to {lan_ip}):  "
                  f"{_scheme}://{env('NSE_PUBLIC_HOST') or env('NSE_PUBLIC_IP')}:{args.port}/")
        print(f"[i] They must set the same address in the dashboard's Server URL box.")
    print(f"[i] Shared chain cache: TTL {_CHAIN_TTL}s — simultaneous browsers are coalesced "
          f"into ONE NSE request; check /api/cache-stats")
    if len(sys.argv) == 1:
        print(f"[i] Started with no arguments (IDE Run) — using the RUN_* settings near the "
              f"top of this file: LAN={'on' if args.host == '0.0.0.0' else 'off'}, "
              f"port={args.port}, poll={args.poll or 'off'}. Edit those lines to change.")
    print(f"[i] Try it: {_scheme}://{args.host}:{args.port}/api/chain?symbol=NIFTY")
    print(f"[i] Telegram alerts: {alert_status}")
    print(f"[i] .jsonl history writes disabled — prev-day OHLC always fetched live from NSE")
    print(f"[i] Bhavcopy cache: {_BHAVCOPY_DIR}")
    print("[i] Now open nse_dashboard.html in your browser. Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[i] Stopped.")
    finally:
        # release the sleep inhibitor, otherwise the machine stays awake
        # after the server has gone
        _release_awake()
        try:
            _poller_stop.set()
        except Exception:
            pass


if __name__ == "__main__":
    main()
