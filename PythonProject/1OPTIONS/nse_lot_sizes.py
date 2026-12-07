#!/usr/bin/env python3
"""
nse_lot_sizes.py
==================

Fetches and caches NSE's official F&O lot-size list. Rather than hardcoding
lot sizes (which get revised periodically — see the index lot-size rebase
already baked into nse_strategy_engine.py), this pulls the live CSV NSE
itself publishes, so it's always current and covers every F&O stock, not
just the 4 indices.

Source: https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv (the old
archives.nseindia.com address has served a PDF since late 2026; kept as a fallback).
Notably it's on the archives subdomain, not `www.nseindia.com` — in practice this tends to sit behind
much lighter (or no) bot protection than the main site, so a plain request
often works without the curl_cffi TLS-impersonation dance the option chain
needs. We still try with curl_cffi first for consistency/safety, falling
back to plain `requests` if that's unavailable.
"""

from __future__ import annotations

import csv
import io
import json
import os
import time

try:
    from curl_cffi import requests as cffi_requests
    HAS_CURL_CFFI = True
except ImportError:
    cffi_requests = None
    HAS_CURL_CFFI = False

import requests

LOT_SIZE_CSV_URLS = ("https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv",   # current (Dec 2026)
                     "https://archives.nseindia.com/content/fo/fo_mktlots.csv")     # old: serves a PDF since late 2026
LOT_SIZE_CSV_URL = LOT_SIZE_CSV_URLS[0]
CACHE_TTL_SECONDS = 6 * 3600  # lot sizes change rarely — recheck a few times a day at most

RETRY_AFTER_FAIL_S = 30 * 60   # a failed download is not retried for this long
# The last good list, kept on disk (zerodha_cache/ is gitignored). Since late 2026 NSE serves a PDF at the CSV address,
# and a failure was never remembered: every /api/chain request (each tab, every 2-5 s) re-downloaded it from NSE,
# ~200-300 ms each, and the F&O check went quietly off.
_DISK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zerodha_cache", "nse_fo_lots.json")

_cache: dict = {"data": None, "fetched_at": 0.0, "failed_at": 0.0, "error": None}


def _disk_load() -> dict:
    try:
        with open(_DISK, encoding="utf-8") as f:
            d = json.load(f)
        return {str(k): int(v) for k, v in d.items()} if isinstance(d, dict) and "NIFTY" in d else {}
    except Exception:
        return {}


def _disk_save(d: dict) -> None:
    try:
        os.makedirs(os.path.dirname(_DISK), exist_ok=True)
        tmp = _DISK + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, _DISK)
    except Exception:
        pass


def _fetch_raw_csv() -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,text/plain,*/*",
    }
    err = None
    for url in LOT_SIZE_CSV_URLS:          # first address that serves the CSV (not a PDF / HTML page)
        try:
            if HAS_CURL_CFFI:
                resp = cffi_requests.Session(impersonate="chrome124").get(url, headers=headers, timeout=10)
            else:
                resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            _parse(resp.text, url)
            return resp.text
        except Exception as e:  # noqa: BLE001
            err = e
    raise err


def get_lot_sizes(force_refresh: bool = False) -> dict[str, int]:
    """Returns {SYMBOL: lot_size} for every NSE F&O instrument (indices +
    stocks). Cached in-process for CACHE_TTL_SECONDS."""
    now = time.time()
    if not force_refresh and _cache["data"] and (now - _cache["fetched_at"]) < CACHE_TTL_SECONDS:
        return _cache["data"]
    if not force_refresh and now - _cache["failed_at"] < RETRY_AFTER_FAIL_S:
        if _cache["data"]:
            return _cache["data"]
        raise RuntimeError(_cache["error"] or "lot sizes unavailable")
    try:
        result = _parse(_fetch_raw_csv())
    except Exception as e:  # noqa: BLE001
        _cache["failed_at"], _cache["error"] = now, f"{type(e).__name__}: {e}"
        _cache["data"] = _cache["data"] or _disk_load() or None
        if _cache["data"]:
            return _cache["data"]
        raise
    _cache["data"] = result
    _cache["fetched_at"] = now
    _cache["failed_at"], _cache["error"] = 0.0, None
    _disk_save(result)
    return result


def _parse(raw: str, url: str = LOT_SIZE_CSV_URL) -> dict[str, int]:
    if raw[:5] == "%PDF-" or raw.lstrip()[:1] == "<":
        raise RuntimeError(f"NSE served {'a PDF' if raw[:5] == '%PDF-' else 'HTML'} at {url}, not the lot-size CSV")
    result: dict[str, int] = {}
    reader = csv.reader(raw.splitlines())
    for row in reader:
        if len(row) < 3:
            continue
        symbol = row[1].strip().upper()
        lot_str = row[2].strip()
        if not symbol or symbol == "SYMBOL" or not lot_str.isdigit():
            continue
        result[symbol] = int(lot_str)

    if not result:
        raise RuntimeError("Lot size CSV fetched but parsed to zero entries — NSE may have changed the format")
    if "NIFTY" not in result:
        raise RuntimeError(
            f"Lot size CSV parsed {len(result)} entries but 'NIFTY' wasn't among them — "
            f"the column layout has likely changed. Sample parsed keys: {list(result.keys())[:10]}"
        )
    return result


def get_lot_size(symbol: str, fallback: int = 1) -> int:
    try:
        sizes = get_lot_sizes()
        return sizes.get(symbol.upper(), fallback)
    except Exception:
        return fallback


def get_fno_symbol_list() -> list[str]:
    """All symbols currently in the F&O list (indices + stocks), sorted."""
    try:
        return sorted(get_lot_sizes().keys())
    except Exception:
        return []


if __name__ == "__main__":
    sizes = get_lot_sizes()
    print(f"Loaded {len(sizes)} F&O symbols")
    for sym in ("NIFTY", "BANKNIFTY", "RELIANCE", "TCS"):
        print(f"  {sym}: {sizes.get(sym, 'NOT FOUND')}")
