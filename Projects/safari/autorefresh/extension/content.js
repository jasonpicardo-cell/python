// Runs in every page. Schedules a reload when this tab is enabled.
// Before reloading it checks that (1) the site is reachable, so a dropped connection doesn't
// leave the tab on Safari's error page where this script can't run and reloading would stop
// for good, and (2) the user isn't typing, so a reload doesn't throw their text away.
// (3) The scroll position is saved before our reload and restored after it.
(() => {
  if (window.__autoReloadTabs) return; // already injected
  window.__autoReloadTabs = true;

  const api = globalThis.browser ?? globalThis.chrome;
  const SCROLL_KEY = "__autoReloadTabs.scroll";
  const TYPING_GRACE_MS = 30000; // keep waiting this long after the last keystroke
  const TYPING_RECHECK_MS = 3000;

  let timer = null;
  let nextAt = null;
  let waiting = null; // null, "offline" or "typing": why the last reload was put off
  let attempting = false;
  let gotState = false; // settings received from the background page
  let current = { enabled: false, seconds: 5, paused: false };

  // Retry soon when offline, but no sooner than 5s and no later than 30s.
  const retryMs = () => Math.min(Math.max(current.seconds, 5), 30) * 1000;

  function schedule(ms) {
    clearTimeout(timer);
    nextAt = Date.now() + ms;
    timer = setTimeout(attempt, ms);
    if (baseTitle != null || current.enabled) updateTitle();
    if (document.visibilityState === "visible") updateBadge();
  }

  // Pausing freezes the countdown and resuming carries on from where it stopped, unless the
  // interval was changed in between (then it starts over at the new interval).
  let pausedLeft = null; // ms that were left when the tab was paused
  let applySeq = 0; // counts applies, so an answer that was asked for before one is dropped
  function apply(state) {
    applySeq++;
    const prev = current;
    // The same settings again (e.g. another page of the same site, or a re-sync): keep the
    // countdown that is already running.
    if (state && prev.enabled && state.enabled && state.seconds === prev.seconds &&
        !!state.paused === !!prev.paused && (nextAt || prev.paused)) {
      current = state;
      return runTitle();
    }
    const left = prev.enabled && !prev.paused && nextAt ? Math.max(0, nextAt - Date.now()) : null;
    clearTimeout(timer);
    timer = null;
    nextAt = null;
    waiting = null;
    current = state || { enabled: false, seconds: 5, paused: false };
    if (!current.enabled) {
      pausedLeft = null;
    } else if (current.paused) {
      if (left != null) pausedLeft = left;
    } else {
      const resume = prev.paused && pausedLeft != null && prev.seconds === current.seconds;
      schedule(resume ? pausedLeft : Math.max(1, current.seconds) * 1000);
      pausedLeft = null;
    }
    runTitle();
  }

  // ---- live countdown in the tab's title ----
  // "⟳12 Page title": seen on the tab even while another tab is shown. Paused "⏸", waiting
  // for the connection "⚠", waiting for you to stop typing "✎". The page may change its own
  // title at any time (SPAs, unread counts), so each update takes the page's current title
  // as the base unless it is the one we set last.
  const TAG_RE = /^(?:⟳[\d:]+h?|⏸|⚠|✎) /;
  let titleTimer = null;
  let baseTitle = null;
  let lastSetTitle = null;
  function tagText() {
    if (!current.enabled) return "";
    if (current.paused) return "⏸";
    if (waiting === "offline") return "⚠";
    if (waiting === "typing") return "✎";
    if (!nextAt) return "";
    const secs = Math.max(0, Math.ceil((nextAt - Date.now()) / 1000));
    if (secs < 100) return `⟳${secs}`;
    if (secs < 3600) return `⟳${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;
    return `⟳${Math.round(secs / 3600)}h`;
  }
  function updateTitle() {
    const now = document.title;
    if (baseTitle == null || now !== lastSetTitle) baseTitle = now.replace(TAG_RE, "");
    const tag = tagText();
    const want = tag ? `${tag} ${baseTitle}` : baseTitle;
    if (want !== now) document.title = want;
    lastSetTitle = want;
  }
  // ---- the same countdown on the toolbar icon ----
  // For the tab you are on (Safari may not show the current tab's title). The badge belongs
  // to this tab, so only a visible page needs to keep it current.
  let badgeTimer = null;
  let lastBadge = null;
  function updateBadge() {
    const tag = tagText();
    const text = tag === "⏸" ? "II" : tag === "⚠" ? "!" : tag === "✎" ? "…" : tag.replace("⟳", "");
    if (text === lastBadge) return;
    lastBadge = text;
    const seq = applySeq;
    api.runtime.sendMessage({ type: "badge", text, warn: current.paused || !!waiting, url: location.href })
      .then((state) => { if (seq === applySeq) adopt(state); }, () => {});
  }
  function runBadge() {
    clearInterval(badgeTimer);
    badgeTimer = null;
    if (document.visibilityState !== "visible") return;
    updateBadge();
    if (current.enabled && !current.paused) badgeTimer = setInterval(updateBadge, 250);
  }

  // Hidden tabs keep counting too: that is the point of showing it in the title. Safari may
  // slow the timer there, but the value is computed from the reload time, so it stays right.
  function runTitle() {
    runBadge();
    clearInterval(titleTimer);
    titleTimer = null;
    if (baseTitle == null && !current.enabled) return; // never touched this page's title
    updateTitle();
    if (current.enabled && !current.paused) titleTimer = setInterval(updateTitle, 500);
  }

  // ---- (2) typing guard ----
  let typedEl = null;
  let lastTyped = 0;
  const isEditable = (el) => !!el && (el.isContentEditable || el.tagName === "TEXTAREA" ||
    el.tagName === "SELECT" ||
    (el.tagName === "INPUT" && !/^(button|submit|reset|checkbox|radio|range|color|file|image|hidden)$/i.test(el.type)));
  // Only real user input counts, so a search box the page focuses by itself doesn't block reloads.
  document.addEventListener("input", (e) => {
    if (!e.isTrusted) return;
    const el = e.composedPath?.()[0] ?? e.target;
    if (isEditable(el)) {
      typedEl = el;
      lastTyped = Date.now();
    }
  }, true);
  function userIsTyping() {
    if (!typedEl) return false;
    if (Date.now() - lastTyped < TYPING_GRACE_MS) return true;
    const active = document.activeElement;
    return active === typedEl || (typedEl.isConnected && active?.shadowRoot?.activeElement === typedEl);
  }

  // ---- (1) reachability check ----
  // Any HTTP response, even an error status, counts as reachable; only a network failure or
  // no answer within 10s doesn't. The page asks first, like its own requests (with its
  // cookies, so sites with bot protection answer normally); the background page is a second
  // opinion. Either one getting through is enough.
  let probeError = null;   // why the last check failed, shown in the tab list
  let probeFailures = 0;
  const MAX_PROBE_FAILURES = 3; // then reload anyway, so a wrong check can't stop reloading
  const timeoutSignal = (ms) => {
    if (AbortSignal.timeout) return AbortSignal.timeout(ms);
    const c = new AbortController();
    setTimeout(() => c.abort(), ms);
    return c.signal;
  };
  async function siteReachable() {
    if (!navigator.onLine) {
      probeError = "Safari reports no network connection";
      return false;
    }
    if (!/^https?:$/.test(location.protocol)) return true;
    let pageError;
    try {
      await fetch(location.href, { method: "HEAD", cache: "no-store", credentials: "include", signal: timeoutSignal(10000) });
      return true;
    } catch (e) {
      pageError = String(e?.message || e);
    }
    try {
      const res = await api.runtime.sendMessage({ type: "probe", url: location.href });
      if (res?.reachable !== false) return true;
      probeError = `page: ${pageError}; extension: ${res.error || "failed"}`;
    } catch (_) {
      return true; // can't ask: don't let that stop reloading
    }
    if (++probeFailures >= MAX_PROBE_FAILURES) {
      probeError += ` (reloading anyway after ${probeFailures} tries)`;
      return true;
    }
    return false;
  }

  // ---- (3) scroll position ----
  function saveScroll() {
    try {
      sessionStorage.setItem(SCROLL_KEY, JSON.stringify({
        url: location.href, x: scrollX, y: scrollY, at: Date.now(),
      }));
    } catch (_) { /* storage blocked */ }
  }
  function restoreScroll() {
    let saved;
    try {
      saved = JSON.parse(sessionStorage.getItem(SCROLL_KEY) || "null");
      sessionStorage.removeItem(SCROLL_KEY);
    } catch (_) {
      return;
    }
    if (!saved || saved.url !== location.href || Date.now() - saved.at > 120000) return;
    if (saved.x === 0 && saved.y === 0) return;
    // Pages that build their content after loading may not be tall enough yet: keep trying
    // for a few seconds, and stop as soon as the user scrolls themselves.
    let stop = false;
    const stopper = () => { stop = true; };
    const opts = { capture: true, passive: true, once: true };
    for (const ev of ["wheel", "touchstart", "keydown", "mousedown"]) addEventListener(ev, stopper, opts);
    const started = Date.now();
    (function tryScroll() {
      if (stop) return;
      if (Math.abs(scrollY - saved.y) > 2 || Math.abs(scrollX - saved.x) > 2) scrollTo(saved.x, saved.y);
      const there = Math.abs(scrollY - saved.y) <= 2 && Math.abs(scrollX - saved.x) <= 2;
      if (!there && Date.now() - started < 5000) setTimeout(tryScroll, 200);
    })();
  }

  async function attempt() {
    if (attempting || !current.enabled || current.paused) return;
    attempting = true;
    try {
      if (userIsTyping()) {
        waiting = "typing";
        schedule(TYPING_RECHECK_MS);
        return;
      }
      if (!(await siteReachable())) {
        waiting = "offline";
        schedule(retryMs());
        return;
      }
      if (!current.enabled || current.paused) return; // turned off while we were checking
      clearTimeout(timer);
      nextAt = null;
      saveScroll();
      location.reload();
    } finally {
      attempting = false;
    }
  }

  api.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "apply") {
      gotState = true;
      apply(msg.state);
      sendResponse({ ok: true });
    } else if (msg?.type === "status") {
      sendResponse({ enabled: current.enabled, seconds: current.seconds, paused: !!current.paused, pausedLeft, nextAt, waiting, probeError });
    }
  });

  // Safari doesn't always deliver the background page's "apply" to the tab (the icon click
  // paused the tab and set "II", but the page kept counting and wrote its countdown over it).
  // So the page also checks for itself: the background answers every badge update with what
  // this tab should run, and a change to the stored settings or pauses makes the page ask again.
  const differs = (a, b) => a.enabled !== b.enabled || a.seconds !== b.seconds || !!a.paused !== !!b.paused;
  function adopt(state) {
    if (!state || typeof state !== "object" || !("enabled" in state)) return;
    gotState = true;
    if (differs(state, current)) apply(state);
  }
  async function refreshState() {
    const seq = applySeq;
    try {
      const state = await api.runtime.sendMessage({ type: "getState", url: location.href, quiet: true });
      if (seq === applySeq) adopt(state);
    } catch (_) { /* background not ready: the next change or badge update asks again */ }
  }
  api.storage?.onChanged?.addListener((changes, area) => {
    if (area === "local" && ("paused" in changes || "urls" in changes || "sites" in changes)) refreshState();
  });

  // Safari slows timers in hidden pages (minimized window, background tab, App Nap), so a
  // reload can be overdue by the time the page is shown again. Catch up immediately then.
  // A manual reload resets the countdown by itself: every page load starts a fresh timer.
  const overdue = () => current.enabled && !current.paused && nextAt && Date.now() >= nextAt;
  function catchUp() {
    if (document.visibilityState === "visible" && overdue()) {
      attempt();
      return true;
    }
    return false;
  }
  // Page shown again (window restored from minimize, tab switched back to, back/forward):
  // reload if overdue, otherwise carry on counting down to the same reload time. The timer
  // is set again because Safari may have slowed it while the page was hidden.
  function onShown() {
    if (document.visibilityState !== "visible") {
      clearInterval(badgeTimer);
      badgeTimer = null;
      return;
    }
    lastBadge = null; // the icon may show another tab's badge state: resend
    if (!gotState) loadState();
    checkAddress();
    if (!current.enabled || current.paused || waiting) return runTitle();
    if (!catchUp()) {
      if (nextAt) schedule(Math.max(0, nextAt - Date.now()));
      else apply(current);
    }
    runTitle();
  }
  document.addEventListener("visibilitychange", onShown);
  window.addEventListener("pageshow", (e) => { if (e.persisted) onShown(); });
  // Coming back from another app with the window still visible: only catch up, no reset.
  window.addEventListener("focus", catchUp);
  // Connection back: retry a reload that was put off for being offline right away.
  window.addEventListener("online", () => { if (waiting === "offline") attempt(); });

  // Ask the background page for this URL's settings. Right after Safari starts the extension
  // may not be ready to answer yet, so retry for a while instead of giving up silently.
  // A newer call (the address changed) supersedes an older one still retrying.
  let loadGen = 0;
  async function loadState() {
    const gen = ++loadGen;
    const url = location.href;
    for (const delay of [0, 500, 1000, 2000, 4000, 8000, 15000, 30000]) {
      if (delay) await new Promise((r) => setTimeout(r, delay));
      if (gen !== loadGen || gotState) return;
      try {
        // Safari can drop the reply (e.g. right after it starts): don't wait forever for it.
        const state = await Promise.race([
          api.runtime.sendMessage({ type: "getState", url }),
          new Promise((_, reject) => setTimeout(() => reject(new Error("timeout")), 3000)),
        ]);
        if (gen !== loadGen) return;
        if (state && typeof state === "object" && "enabled" in state) {
          gotState = true;
          apply(state);
          return;
        }
      } catch (_) { /* background not ready yet */ }
    }
  }

  // Sites that change pages without a full load (clicking a link swaps the content and
  // the address with history.pushState) never run this script again, so watch the address
  // and fetch the new page's settings when it changes. The #fragment doesn't count, like
  // in the stored keys. The page's own pushState can't be hooked from here, hence the poll.
  const pageKey = () => location.href.split("#")[0];
  let lastKey = pageKey();
  function checkAddress() {
    if (pageKey() === lastKey) return;
    lastKey = pageKey();
    gotState = false;
    loadState();
  }
  window.addEventListener("popstate", checkAddress);
  setInterval(checkAddress, 1000);

  restoreScroll();
  loadState();
})();
