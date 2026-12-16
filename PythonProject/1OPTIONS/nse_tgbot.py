#!/usr/bin/env python3
"""
nse_tgbot.py
============
Two-way Telegram bot for the phone: the server long-polls Telegram's getUpdates (no inbound port, nothing opened on the
Mac) and answers ONLY the chat id saved in alert_config.json, in a private chat. Anyone else who finds the bot and writes
to it is ignored without a reply.

Read and alert commands, plus ONE trading control: /kill <PIN> switches the kill switch ON (no new orders, waiting
orders dropped, live disarmed; positions keep their stops and are not closed). It needs the PIN in alert_config.json
(telegram_kill_pin, Jason's choice 2026-12-16), locks for an hour after 3 wrong PINs, and the bot deletes the message
that carried the PIN. Switching the kill switch OFF, orders and closing positions are not possible from the phone.

  /alert NIFTY 26100            index alert, side from the price now (rises to / falls to / crosses)
  /alert 26000CE 85 note        option alert, current expiry (NIFTY unless BN / BANKNIFTY comes first)
  /alert BN 59000 PE <120       > or >= rises to, < or <= falls to, x crosses
  /alerts                       armed and fired alerts, with Re-arm / Delete buttons
  /del 2  /rearm 2              by the number in the last /alerts (or the alert's id)
  /pnl  /pos  /status  /help
  /chart  /chart BN 5  /chart 26000CE   today's candles as a picture (NIFTY 50, 1 min by default)
  /kill 1234                    kill switch ON (PIN); off only on the page

Messages older than 2 minutes when they arrive (Telegram keeps undelivered updates for 24 h) are dropped, so a
command typed while the server was down never runs late.
"""
from __future__ import annotations

import html
import json
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

STALE_S = 120
SYMS = {"NIFTY": "NIFTY", "NF": "NIFTY", "N": "NIFTY", "BANKNIFTY": "BANKNIFTY", "BNF": "BANKNIFTY", "BN": "BANKNIFTY"}
CONDS = {">": ">=", ">=": ">=", "<": "<=", "<=": "<=", "X": "x", "⇅": "x"}
COMMANDS = [("chart", "Today's chart: /chart (NIFTY 50, 1 min) · /chart BN 5 · /chart 26000CE"), ("alert", "Set a price alert: /alert NIFTY 26100 or /alert 26000CE 85"), ("alerts", "List alerts (Re-arm / Delete)"),
            ("pnl", "Today's P&L"), ("pos", "Open positions"), ("status", "Feed, Kite token, alerts"),
            ("kill", "Kill switch ON: /kill PIN (off only on the page)"), ("help", "Commands")]
HELP = ("<b>1OPTIONS bot</b> (alerts and read-only; no orders, no kill switch)\n"
        "/alert NIFTY 26100 · /alert BN 59000 · /alert 26000CE 85 · /alert BN 59000 PE &lt;120 note\n"
        "  level alone = rises to if above the price now, falls to if below, crosses if at it; &gt; rises to, &lt; falls to, x crosses\n"
        "  options: current expiry; NIFTY unless BN / BANKNIFTY comes first\n"
        "/alerts · /del 2 · /rearm 2\n/pnl · /pos · /status\n"
        "/chart · /chart BN · /chart 26000CE · /chart NIFTY 5 (minutes: 1, 3, 5, 15; NIFTY 50, 1 min by default)\n"
        "/kill PIN: kill switch ON (no new orders; open positions keep their stops). Off only on the page.")


def e(s: Any) -> str:
    return html.escape(str(s), quote=False)


def _num(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def parse_alert(args: str) -> Dict[str, Any]:
    """'/alert' arguments -> {sym, typ, strike, cond, price, note} or {error}."""
    t = (args or "").split()
    i, sym, typ, strike = 0, None, "IDX", None
    if i < len(t) and t[i].upper() in SYMS:
        sym, i = SYMS[t[i].upper()], i + 1
    if i < len(t):
        m = re.match(r"^(\d{3,6})(CE|PE)$", t[i].upper())
        if m:
            strike, typ, i = float(m.group(1)), m.group(2), i + 1
        elif re.match(r"^\d{3,6}$", t[i]) and i + 1 < len(t) and t[i + 1].upper() in ("CE", "PE"):
            strike, typ, i = float(t[i]), t[i + 1].upper(), i + 2
    cond = "auto"
    if i < len(t) and t[i].upper() in CONDS and i + 1 < len(t):
        cond, i = CONDS[t[i].upper()], i + 1
    if i >= len(t):
        return {"error": "Which level? e.g. /alert NIFTY 26100 or /alert 26000CE 85"}
    m = re.match(r"^(>=|<=|>|<|x|X|⇅)?([\d][\d,]*(?:\.\d+)?)$", t[i])
    if not m:
        return {"error": f"Not a level: {t[i]}. e.g. /alert NIFTY 26100"}
    if m.group(1):
        cond = CONDS[m.group(1).upper()]
    price = _num(m.group(2))
    if not price or price <= 0:
        return {"error": "The level must be above zero"}
    return {"sym": sym or "NIFTY", "typ": typ, "strike": strike, "cond": cond, "price": price, "note": " ".join(t[i + 1:])[:120]}


def parse_chart(args: str) -> Dict[str, Any]:
    """'/chart' arguments -> {sym, typ, strike, tf} (NIFTY 50, 1 minute by default) or {error}."""
    t = (args or "").split()
    sym, typ, strike, tf, i = "NIFTY", "IDX", None, 1, 0
    while i < len(t):
        u = t[i].upper()
        m = re.match(r"^(\d{3,6})(CE|PE)$", u)
        if u in SYMS:
            sym = SYMS[u]
        elif m:
            strike, typ = float(m.group(1)), m.group(2)
        elif re.match(r"^\d{3,6}$", u) and i + 1 < len(t) and t[i + 1].upper() in ("CE", "PE"):
            strike, typ, i = float(u), t[i + 1].upper(), i + 1
        elif re.match(r"^\d{1,2}(M|MIN)?$", u) and int(re.sub(r"\D", "", u)) in (1, 3, 5, 15):
            tf = int(re.sub(r"\D", "", u))
        else:
            return {"error": f"Not understood: {t[i]}. e.g. /chart, /chart BN 5, /chart 26000CE"}
        i += 1
    return {"sym": sym, "typ": typ, "strike": strike, "tf": tf}


def cond_txt(c: str, short: bool = False) -> str:
    return {">=": ("≥", "rises to ≥"), "<=": ("≤", "falls to ≤"), "x": ("⇅", "crosses ⇅")}.get(c, ("", ""))[0 if short else 1]


def px(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "–"
    return f"{v:,.2f}" if abs(v) < 1000 else f"{v:,.1f}"


def ist(ts: Optional[float], fmt: str = "%H:%M") -> str:
    return time.strftime(fmt, time.gmtime(float(ts) + 19800)) if ts else "–"


def alert_buttons(r: Dict[str, Any], n: Optional[int] = None) -> List[Dict[str, str]]:
    tag = f" {n}" if n is not None else ""
    out = [{"text": f"↻ Re-arm{tag}", "callback_data": f"r:{r['id']}"}] if r.get("state") == "fired" else []
    return out + [{"text": f"✕ Delete{tag}", "callback_data": f"d:{r['id']}"}]


def fmt_alerts(rows: List[Dict[str, Any]], limit: int = 15) -> Tuple[str, Optional[Dict[str, Any]], List[str]]:
    live = [r for r in rows if r.get("state") in ("armed", "fired", "sending")]
    live = [r for r in live if r.get("state") == "armed"] + [r for r in reversed(live) if r.get("state") != "armed"]
    live = live[:limit]
    if not live:
        return "No alerts. /alert NIFTY 26100 sets one.", None, []
    lines, kb = [], []
    for n, r in enumerate(live, 1):
        st = "armed" if r["state"] == "armed" else f"fired {ist(r.get('fired_at'))} at {px(r.get('fired_px'))}"
        lines.append(f"{n}. {e(r['label'])} {cond_txt(r['cond'])} <b>{px(r['price'])}</b> · {st}" + (f" · {e(r['note'])}" if r.get("note") else ""))
        kb.append(alert_buttons(r, n))
    return "\n".join(lines), {"inline_keyboard": kb}, [r["id"] for r in live]


def fmt_pnl(st: Optional[Dict[str, Any]]) -> str:
    if not st:
        return "The Scalping engine is not running (needs DATA_SOURCE=zerodha)."
    p = st.get("pnl") or {}
    rs = lambda v: f"₹{float(v or 0):+,.0f}"      # noqa: E731
    return (f"<b>{'LIVE' if st.get('mode') == 'live' else 'Paper'}</b> · day net <b>{rs(p.get('net'))}</b>\n"
            f"realised {rs(p.get('realized'))} · open {rs(p.get('unrealized'))} · fees ₹{float(p.get('fees') or 0):,.0f}\n"
            f"{p.get('trades', 0)} trades · {p.get('wins', 0)}W {p.get('losses', 0)}L"
            + (f"\n⛔ kill switch on" if st.get("kill") else "") + (f"\n🛑 halted: {e(st.get('halt'))}" if st.get("halt") else ""))


def fmt_pos(st: Optional[Dict[str, Any]]) -> str:
    if not st:
        return "The Scalping engine is not running (needs DATA_SOURCE=zerodha)."
    P = st.get("positions") or []
    if not P:
        return f"No open positions ({'LIVE' if st.get('mode') == 'live' else 'paper'})."
    out = []
    for r in P:
        x = r.get("exits") or {}
        k = float(r.get("strike") or 0)
        name = f"{r.get('under') or ''} {int(k) if k == int(k) else k} {r.get('typ') or ''}".strip() if k else str(r.get("inst"))
        ex = " · ".join(s for s in ((f"stop {px(r.get('eff_sl'))}" if r.get("eff_sl") else ""), (f"target {px(x.get('tp'))}" if x.get("tp") else "")) if s)
        out.append(f"{'short' if r.get('side') == 'short' else 'long'} {r.get('qty')} {e(name)} @ {px(r.get('avg'))} → {px(r.get('mark'))} · "
                   f"<b>₹{float(r.get('pnl') or 0):+,.0f}</b>" + (f" · {ex}" if ex else "") + (" · ⚠️ no live price" if r.get("stale") else ""))
    return f"<b>{'LIVE' if st.get('mode') == 'live' else 'Paper'}</b>\n" + "\n".join(out)


def fmt_status(d: Dict[str, Any]) -> str:
    lines = [f"Feed: {'streaming' if d.get('streaming') else 'NOT streaming'}" + (f" · NIFTY tick {d['tick_age']:.0f} s ago" if d.get("tick_age") is not None else ""),
             f"Kite token: {e(d.get('token') or '–')}", f"Mode: {e(d.get('mode') or '–')}",
             f"Alerts: {d.get('armed', 0)} armed · {d.get('fired_today', 0)} fired today", f"Phone: {e(d.get('channels') or '–')}"]
    return "\n".join(lines)


class TgBot:
    """The poll loop and the command dispatch. `h` holds the server's callbacks:
    alert_add(spec) -> {ok, alert | msg}; alerts() -> rows; delete(id) -> n; rearm(id) -> {ok, alert | msg};
    state() -> engine state or None; status() -> dict for fmt_status."""

    def __init__(self, cfg_fn: Callable[[], Dict[str, Any]], h: Dict[str, Callable], http=None, clock: Callable[[], float] = time.time):
        self.cfg_fn, self.h, self.clock = cfg_fn, h, clock
        self._http = http
        self._lists: Dict[str, List[str]] = {}
        self.last_private: Optional[Dict[str, Any]] = None       # for Connect, when this loop has already read your 'hi'
        self.ignored = 0
        self._thread: Optional[threading.Thread] = None
        self._bad_pin: List[float] = []                          # wrong /kill PINs in the last hour

    # pure dispatch (tested without the network)
    def handle_text(self, chat: str, text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        cmd, _, args = (text or "").strip().partition(" ")
        cmd = cmd.split("@")[0].lower()
        if cmd in ("/start", "/help"):
            return HELP, None
        if cmd == "/alert":
            sp = parse_alert(args)
            if sp.get("error"):
                return e(sp["error"]), None
            r = self.h["alert_add"](sp)
            if not r.get("ok"):
                return f"Not set: {e(r.get('msg') or 'failed')}", None
            a = r["alert"]
            return (f"🔔 Armed: {e(a['label'])} {cond_txt(a['cond'])} <b>{px(a['price'])}</b>" + (f" (now {px(a.get('ref'))})" if a.get("ref") else "")
                    + (f" · {e(a['note'])}" if a.get("note") else "")), {"inline_keyboard": [alert_buttons(a)]}
        if cmd == "/alerts":
            txt, kb, ids = fmt_alerts(self.h["alerts"]())
            self._lists[chat] = ids
            return txt, kb
        if cmd in ("/del", "/rearm"):
            aid = self._resolve(chat, args.strip())
            if not aid:
                return "Which one? /alerts lists them with numbers, then /del 2 or /rearm 2.", None
            return self._act("d" if cmd == "/del" else "r", aid)[1], None
        if cmd == "/pnl":
            return fmt_pnl(self.h["state"]()), None
        if cmd == "/pos":
            return fmt_pos(self.h["state"]()), None
        if cmd == "/status":
            return fmt_status(self.h["status"]()), None
        if cmd == "/kill":
            return self._kill(args.strip()), None
        if cmd == "/chart":
            sp = parse_chart(args)
            if sp.get("error"):
                return e(sp["error"]), None
            r = self.h["chart"](sp) or {}
            if r.get("png"):
                return {"photo": r["png"], "caption": r.get("caption") or ""}, None
            return f"No chart: {e(r.get('msg') or 'failed')}", None
        return "Unknown command. /help lists them.", None

    def _kill(self, pin: str) -> str:
        import hmac
        want = str(self.cfg_fn().get("telegram_kill_pin") or "")
        if not want:
            return "/kill is off: no telegram_kill_pin in alert_config.json."
        now = self.clock()
        self._bad_pin = [t for t in self._bad_pin if now - t < 3600]
        if len(self._bad_pin) >= 3:
            return "/kill is locked for an hour after 3 wrong PINs. Use the page."
        if not pin:
            return "Send /kill and your PIN, e.g. /kill 1234 (the message is deleted after)."
        if not hmac.compare_digest(pin.encode(), want.encode()):
            self._bad_pin.append(now)
            return f"Wrong PIN ({3 - len(self._bad_pin)} tries left this hour)."
        r = self.h["kill"]()
        if not r or not r.get("ok"):
            return f"Kill switch NOT set: {e((r or {}).get('msg') or 'the Scalping engine is not running')}"
        return "⛔ Kill switch ON: no new orders, waiting orders dropped, live disarmed. Open positions keep their stops (not closed). Turn it off on the page."

    def handle_callback(self, data: str) -> Tuple[str, str]:
        """An inline button: (short toast for the button, message to send)."""
        kind, _, aid = (data or "").partition(":")
        if kind not in ("r", "d") or not re.match(r"^[0-9a-f]{4,16}$", aid):
            return "?", ""
        return self._act(kind, aid)

    def _resolve(self, chat: str, arg: str) -> Optional[str]:
        if re.match(r"^\d{1,3}$", arg):
            ids = self._lists.get(chat) or []
            n = int(arg)
            return ids[n - 1] if 1 <= n <= len(ids) else None
        return arg if re.match(r"^[0-9a-f]{4,16}$", arg) and any(r.get("id") == arg for r in self.h["alerts"]()) else None

    def _act(self, kind: str, aid: str) -> Tuple[str, str]:
        row = next((r for r in self.h["alerts"]() if r.get("id") == aid), None)
        if not row:
            return "gone", "That alert no longer exists."
        name = f"{e(row['label'])} {cond_txt(row['cond'], True)} {px(row['price'])}"
        if kind == "d":
            self.h["delete"](aid)
            return "deleted", f"✕ Deleted: {name}"
        r = self.h["rearm"](aid)
        if not r.get("ok"):
            return "not re-armed", f"Not re-armed: {e(r.get('msg') or 'failed')}"
        a = r["alert"]
        return "re-armed", f"↻ Re-armed: {e(a['label'])} {cond_txt(a['cond'])} <b>{px(a['price'])}</b>"

    # network
    def _s(self):
        if self._http is None:
            import requests
            self._http = requests.Session()
        return self._http

    def _api(self, tok: str, method: str, **payload) -> Dict[str, Any]:
        r = self._s().post(f"https://api.telegram.org/bot{tok}/{method}", json=payload, timeout=65)
        try:
            return r.json()
        except ValueError:
            return {"ok": False, "description": f"HTTP {getattr(r, 'status_code', '?')}"}

    def send(self, tok: str, chat: str, text: str, markup: Optional[Dict[str, Any]] = None) -> None:
        p = {"chat_id": chat, "text": text[:4000], "parse_mode": "HTML", "disable_web_page_preview": True}
        if markup:
            p["reply_markup"] = markup
        self._api(tok, "sendMessage", **p)

    def dispatch(self, u: Dict[str, Any], tok: str, mine: str) -> None:
        """One update. Only your chat id, in a private chat; anything else is dropped without a reply."""
        if u.get("callback_query"):
            cq = u["callback_query"]
            chat = str(((cq.get("message") or {}).get("chat") or {}).get("id"))
            if chat != mine or str((cq.get("from") or {}).get("id")) != mine:
                self.ignored += 1
                return
            toast, msg = self.handle_callback(cq.get("data") or "")
            self._api(tok, "answerCallbackQuery", callback_query_id=cq.get("id"), text=toast)
            if msg:
                self.send(tok, chat, msg)
            return
        m = u.get("message") or {}
        c = m.get("chat") or {}
        if c.get("type") == "private":
            self.last_private = {"tok": tok, "id": str(c.get("id")), "name": " ".join(x for x in (c.get("first_name"), c.get("last_name")) if x), "t": self.clock()}
        if str(c.get("id")) != mine or c.get("type") != "private" or not m.get("text"):
            self.ignored += 1
            return
        if self.clock() - float(m.get("date") or 0) > STALE_S:
            return
        if m["text"].strip().lower().startswith("/chart"):
            self._api(tok, "sendChatAction", chat_id=mine, action="upload_photo")
        txt, kb = self.handle_text(mine, m["text"])
        if m["text"].strip().lower().startswith("/kill"):          # do not leave the PIN in the chat
            try:
                self._api(tok, "deleteMessage", chat_id=mine, message_id=m.get("message_id"))
            except Exception:  # noqa: BLE001
                pass
        if isinstance(txt, dict) and txt.get("photo"):
            self._photo(tok, mine, txt["photo"], txt.get("caption") or "")
        else:
            self.send(tok, mine, txt, kb)

    def _photo(self, tok: str, chat: str, png: bytes, caption: str) -> None:
        self._s().post(f"https://api.telegram.org/bot{tok}/sendPhoto", data={"chat_id": chat, "caption": caption[:1000]},
                       files={"photo": ("chart.png", png, "image/png")}, timeout=60)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="telegram-bot", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        offset, tok_set = None, None
        while True:
            try:
                cfg = self.cfg_fn()
                tok, mine = cfg.get("telegram_token") or "", str(cfg.get("telegram_chat_id") or cfg.get("chat_id") or "")
                if not (cfg.get("enabled") and tok and mine and cfg.get("telegram_commands", True)):
                    time.sleep(10)
                    continue
                if tok != tok_set:
                    tok_set, offset = tok, None
                    self._api(tok, "setMyCommands", commands=[{"command": c, "description": d} for c, d in COMMANDS])
                q = {"timeout": 50, "allowed_updates": ["message", "callback_query"]}
                if offset is not None:
                    q["offset"] = offset
                r = self._api(tok, "getUpdates", **q)
                if not r.get("ok"):
                    time.sleep(30 if r.get("error_code") == 409 else 10)      # 409: another program polls this bot
                    continue
                for u in r.get("result") or []:
                    offset = int(u.get("update_id", 0)) + 1
                    try:
                        self.dispatch(u, tok, mine)
                    except Exception as ex:  # noqa: BLE001
                        print(f"[tg-bot] {type(ex).__name__}: {ex}")
            except Exception as ex:  # noqa: BLE001
                print(f"[tg-bot] {type(ex).__name__}: {ex}")
                time.sleep(5)
