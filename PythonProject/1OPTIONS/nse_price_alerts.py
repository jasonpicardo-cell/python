#!/usr/bin/env python3
"""
nse_price_alerts.py
===================
Phone price alerts on the index (NIFTY 50, NIFTY BANK) and any CE / PE strike of its listed expiries, checked by
the server on EVERY live tick (the Kite stream the dashboard already runs; no broker REST call once a contract is
streaming), so they fire with the page closed.

An alert fires once: the first tick at or through its level ("rises to" = last price >= level, "falls to" = <=,
"crosses" = the last tick on one side and this one at or past it; "auto" = rises to / falls to from the price when you set
it, crosses when the level is the price now). No check against the price now: a level already passed fires on the next
tick. A fired alert stays (list and chart) until you delete it, and can be re-armed. Delivery goes straight out on its own thread (no batching
wait) to every channel that is set up, in parallel:

  - ntfy (https://ntfy.sh): free push app for Android / iOS, no account. The page makes a random topic; you subscribe
    to it in the app. Sent at priority 5 (urgent: long vibration, can break through Do Not Disturb on Android).
    The topic name is the only secret: anyone who knows it can read the alerts, so it is random and kept in
    price_alerts.json (gitignored), never in git.
  - Telegram: alert_config.json's enabled / telegram_token / telegram_chat_id (or NSE_TELEGRAM_TOKEN / _CHAT_ID).

Each fired alert records how long each channel took (tick to the server's accept), shown on the page.
Alerts and the topic live in price_alerts.json next to this file and survive a restart. An option alert whose
contract has expired is marked expired.
"""
from __future__ import annotations

import html
import json
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

STORE = Path(__file__).parent / "price_alerts.json"
NTFY_SERVER = "https://ntfy.sh"
MAX_ALERTS = 200


def _ist(ts: float, fmt: str = "%H:%M:%S") -> str:
    return time.strftime(fmt, time.gmtime(ts + 19800))


def fmt_px(v: float) -> str:
    return f"{v:,.2f}" if abs(v) < 1000 else f"{v:,.1f}"


def alert_text(r: Dict[str, Any]) -> Dict[str, str]:
    """The phone message for a fired alert: title + body (plain text)."""
    arrow, verb = {">=": ("≥", "rose to"), "<=": ("≤", "fell to"), "x": ("⇅", "crossed")}.get(r["cond"], ("", "reached"))
    title = f"{r['label']} {arrow} {fmt_px(r['price'])}"
    body = f"{r['label']} at {fmt_px(r.get('fired_px') or 0)} ({verb} {fmt_px(r['price'])}) · {_ist(r.get('fired_at') or time.time())}"
    if r.get("note"):
        body += f"\n{r['note']}"
    return {"title": title, "body": body}


# ── delivery ─────────────────────────────────────────────────────────
class Channels:
    """Telegram and ntfy, each on its own kept-alive HTTPS session so an alert does not pay a fresh TLS handshake."""

    def __init__(self, cfg_fn: Callable[[], Dict[str, Any]], ntfy_fn: Callable[[], str]):
        self._cfg_fn, self._ntfy_fn = cfg_fn, ntfy_fn
        self._sess: Dict[str, Any] = {}
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="palert-send")

    def _s(self, name: str):
        import requests
        s = self._sess.get(name)
        if s is None:
            s = self._sess[name] = requests.Session()
        return s

    def status(self) -> Dict[str, Any]:
        cfg = self._cfg_fn()
        chat = cfg.get("telegram_chat_id") or cfg.get("chat_id")
        tg_on = bool(cfg.get("enabled") and cfg.get("telegram_token") and chat)
        tg_why = "" if tg_on else ("set enabled: true in alert_config.json" if cfg.get("telegram_token") and chat
                                   else "no bot token / chat id in alert_config.json")
        url = self._ntfy_fn()
        env = bool(os.environ.get("NSE_TELEGRAM_TOKEN") or os.environ.get("NSE_TELEGRAM_CHAT_ID"))
        return {"telegram": {"on": tg_on, "why": tg_why, "bot": str(cfg.get("telegram_bot") or ""), "env": env},
                "ntfy": {"on": bool(url), "url": url or ""}}

    def _post(self, name: str, url: str, **kw):
        """POST with one retry on a dropped kept-alive connection."""
        try:
            return self._s(name).post(url, timeout=8, **kw)
        except Exception:      # noqa: BLE001 - the pooled socket may have been closed by the far end
            self._sess.pop(name, None)
            return self._s(name).post(url, timeout=8, **kw)

    def _telegram(self, title: str, body: str, cfg: Dict[str, Any], ids: Optional[List[str]] = None):
        chat = cfg.get("telegram_chat_id") or cfg.get("chat_id")
        txt = f"🔔 <b>{html.escape(title, quote=False)}</b>\n{html.escape(body, quote=False)}"
        p = {"chat_id": chat, "text": txt, "parse_mode": "HTML"}
        if ids:                                   # one tap to arm it again or delete it (the server's bot answers: nse_tgbot.py)
            many = len(ids) > 1
            p["reply_markup"] = {"inline_keyboard": [[{"text": f"↻ Re-arm{f' {n}' if many else ''}", "callback_data": f"r:{i}"},
                                                      {"text": f"✕ Delete{f' {n}' if many else ''}", "callback_data": f"d:{i}"}]
                                                     for n, i in enumerate(ids[:8], 1)]}
        r = self._post("telegram", f"https://api.telegram.org/bot{cfg['telegram_token']}/sendMessage", json=p)
        return r.status_code == 200, "" if r.status_code == 200 else f"HTTP {r.status_code}"

    def _ntfy(self, title: str, body: str, url: str):
        base, _, topic = url.rstrip("/").rpartition("/")
        r = self._post("ntfy", base or NTFY_SERVER, json={"topic": topic, "title": title, "message": body,
                                                          "priority": 5, "tags": ["rotating_light"]})
        return r.status_code == 200, "" if r.status_code == 200 else f"HTTP {r.status_code}"

    def send(self, title: str, body: str, ids: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """Send to every channel that is set up, in parallel. {channel: {ok, ms, err}}; {} when none is set up."""
        st, cfg = self.status(), self._cfg_fn()
        jobs = {}
        t0 = time.time()

        def run(fn, *a):
            try:
                ok, err = fn(*a)
            except Exception as e:  # noqa: BLE001
                ok, err = False, f"{type(e).__name__}: {str(e)[:80]}"
            return {"ok": ok, "ms": round((time.time() - t0) * 1000), "err": err}
        if st["telegram"]["on"]:
            jobs["telegram"] = self._pool.submit(run, self._telegram, title, body, cfg, ids)
        if st["ntfy"]["on"]:
            jobs["ntfy"] = self._pool.submit(run, self._ntfy, title, body, st["ntfy"]["url"])
        return {k: f.result() for k, f in jobs.items()}

    def warm(self) -> None:
        """Keep the HTTPS connections open while alerts are armed (a cheap GET; no message)."""
        st, cfg = self.status(), self._cfg_fn()
        try:
            if st["ntfy"]["on"]:
                base = st["ntfy"]["url"].rstrip("/").rpartition("/")[0] or NTFY_SERVER
                self._s("ntfy").get(base + "/v1/health", timeout=5)
        except Exception:  # noqa: BLE001
            self._sess.pop("ntfy", None)
        try:
            if st["telegram"]["on"]:
                self._s("telegram").get(f"https://api.telegram.org/bot{cfg['telegram_token']}/getMe", timeout=5)
        except Exception:  # noqa: BLE001
            self._sess.pop("telegram", None)


# ── the alert book ───────────────────────────────────────────────────
class PriceAlerts:
    def __init__(self, path: Path = STORE, send: Optional[Callable[[str, str], Dict[str, Any]]] = None,
                 clock: Callable[[], float] = time.time, worker: bool = True):
        self.path, self._send, self._clock, self._use_worker = Path(path), send, clock, worker
        self._lock = threading.RLock()
        self.rows: List[Dict[str, Any]] = []
        self.ntfy_url = ""
        self._watch: Dict[str, List[Dict[str, Any]]] = {}
        self._q: List[Dict[str, Any]] = []
        self._ev = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._load()

    # storage
    def _load(self) -> None:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = {}
        self.rows = [r for r in (d.get("alerts") or []) if isinstance(r, dict) and r.get("key")]
        self.ntfy_url = str(d.get("ntfy_url") or "")
        for r in self.rows:
            if r.get("state") == "sending":          # the server stopped before it went out
                r["state"] = "fired"
        self._rewatch()

    def save(self) -> None:
        with self._lock:
            d = {"alerts": self.rows, "ntfy_url": self.ntfy_url}
            tmp = self.path.with_suffix(".tmp")
            try:
                tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError as e:
                print(f"[price-alerts] could not save: {e}")

    def _rewatch(self) -> None:
        w: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.rows:
            if r.get("state") == "armed":
                w.setdefault(r["key"], []).append(r)
        self._watch = w

    def armed_keys(self) -> List[str]:
        return list(self._watch)

    # edits
    def add(self, key: str, label: str, cond: str, price: float, ltp: Optional[float] = None, note: str = "",
            sym: str = "", typ: str = "IDX", expiry: str = "", strike: Optional[float] = None) -> Dict[str, Any]:
        try:
            price = float(price)
        except (TypeError, ValueError):
            return {"ok": False, "msg": "level must be a number"}
        if not price > 0:
            return {"ok": False, "msg": "level must be above zero"}
        if cond == "auto":                         # above the price now: rises to; below: falls to; at it (or no price yet): crosses
            cond = self.auto_cond(price, ltp)
        if cond not in (">=", "<=", "x"):
            return {"ok": False, "msg": "condition must be >=, <=, x (crosses) or auto"}
        # no check against the price now: a level already passed fires on the next tick, as you asked for it
        with self._lock:
            live = [r for r in self.rows if r.get("state") == "armed"]
            if len(live) >= MAX_ALERTS:
                return {"ok": False, "msg": f"{MAX_ALERTS} armed alerts is the limit"}
            r = {"id": secrets.token_hex(4), "key": key, "label": label, "sym": sym, "typ": typ, "expiry": expiry,
                 "strike": strike, "cond": cond, "price": price, "ref": ltp, "note": str(note or "")[:120],
                 "state": "armed", "t": self._clock(), "last": ltp}
            self.rows.append(r)
            self.rows = self.rows[-500:]
            self._rewatch()
        self.save()
        return {"ok": True, "alert": r}

    @staticmethod
    def auto_cond(price: float, ltp: Optional[float]) -> str:
        return ">=" if ltp and price > ltp else "<=" if ltp and price < ltp else "x"

    def rearm(self, aid: str, ltp: Optional[float] = None) -> Dict[str, Any]:
        """Set a fired alert again at the same level, its side taken from the price now. Its history stays in the row."""
        with self._lock:
            r = next((x for x in self.rows if x.get("id") == aid), None)
            if not r:
                return {"ok": False, "msg": "no such alert"}
            if r.get("state") == "expired":
                return {"ok": False, "msg": "its contract has expired"}
            if ltp:
                r["cond"] = self.auto_cond(r["price"], ltp)
            r.update(state="armed", ref=ltp, last=ltp, t=self._clock(), n_fired=int(r.get("n_fired") or 0) + (1 if r.get("fired_at") else 0))
            for k in ("fired_at", "fired_px", "sent", "sent_lag_ms"):
                r.pop(k, None)
            self._rewatch()
        self.save()
        return {"ok": True, "alert": dict(r)}

    def delete(self, aid: str) -> int:
        with self._lock:
            n = len(self.rows)
            if aid == "done":
                self.rows = [r for r in self.rows if r.get("state") in ("armed", "sending")]
            else:
                self.rows = [r for r in self.rows if r.get("id") != aid]
            self._rewatch()
            n -= len(self.rows)
        if n:
            self.save()
        return n

    def expire(self, today: str, now_min: int) -> int:
        """Option alerts on a contract past its expiry (or after 15:30 on expiry day) are dead."""
        n = 0
        with self._lock:
            for r in self.rows:
                e = r.get("expiry") or ""
                if r.get("state") == "armed" and e and (e < today or (e == today and now_min >= 15 * 60 + 30)):
                    r["state"], n = "expired", n + 1
            if n:
                self._rewatch()
        if n:
            self.save()
        return n

    # the hot path: every tick of every streamed instrument
    def on_tick(self, key: str, ltp: float, ts: Optional[float] = None) -> None:
        if key not in self._watch:
            return
        hit = []
        with self._lock:
            for r in list(self._watch.get(key) or ()):
                c, px = r["cond"], r["price"]
                if c == "x":                           # crosses: the last tick on one side, this one at or past the level
                    last, r["last"] = r.get("last"), ltp
                    if last is None or not ((last < px <= ltp) or (last > px >= ltp)):
                        continue
                elif not ((c == ">=" and ltp >= px) or (c == "<=" and ltp <= px)):
                    continue
                r.update(state="sending", fired_at=ts or self._clock(), fired_px=ltp)
                hit.append(r)
            if hit:
                self._rewatch()
                self._q.extend(hit)
        if hit:
            self._ev.set()
            self._start()

    # delivery
    def _start(self) -> None:
        if self._worker is None and self._send is not None and self._use_worker:
            self._worker = threading.Thread(target=self._loop, name="price-alerts", daemon=True)
            self._worker.start()

    def _loop(self) -> None:
        while True:
            self._ev.wait()
            self._ev.clear()
            try:
                self.flush()
            except Exception as e:  # noqa: BLE001
                print(f"[price-alerts] {type(e).__name__}: {e}")

    def flush(self) -> int:
        """Send what fired. Alerts that fired together go as one message (one per channel)."""
        with self._lock:
            batch, self._q = self._q, []
        if not batch:
            return 0
        texts = [alert_text(r) for r in batch]
        title = texts[0]["title"] if len(texts) == 1 else f"{len(texts)} price alerts"
        body = "\n".join(t["body"] for t in texts)
        try:
            res = self._send(title, body, [r["id"] for r in batch]) if self._send else {}
        except Exception as e:  # noqa: BLE001
            res = {"error": {"ok": False, "ms": 0, "err": f"{type(e).__name__}: {e}"}}
        with self._lock:
            for r in batch:
                r.update(state="fired", sent=res, sent_lag_ms=round(((time.time()) - (r.get("fired_at") or time.time())) * 1000))
        self.save()
        return len(batch)

    # ntfy topic
    def ntfy_new(self) -> str:
        with self._lock:
            self.ntfy_url = f"{NTFY_SERVER}/1opt-{secrets.token_urlsafe(18).replace('_', 'x').replace('-', 'y')}"
        self.save()
        return self.ntfy_url

    def ntfy_off(self) -> None:
        with self._lock:
            self.ntfy_url = ""
        self.save()

    def view(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.rows]
