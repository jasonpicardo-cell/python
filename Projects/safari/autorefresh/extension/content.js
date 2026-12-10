// Runs in every page. Schedules location.reload() when this tab is enabled.
(() => {
  if (window.__autoReloadTabs) return; // already injected
  window.__autoReloadTabs = true;

  const api = globalThis.browser ?? globalThis.chrome;
  let timer = null;
  let nextAt = null;
  let current = { enabled: false, seconds: 5 };

  function apply(state) {
    clearTimeout(timer);
    timer = null;
    nextAt = null;
    current = state || { enabled: false, seconds: 5 };
    if (current.enabled) {
      const ms = Math.max(1, current.seconds) * 1000;
      nextAt = Date.now() + ms;
      timer = setTimeout(() => location.reload(), ms);
    }
  }

  api.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "apply") {
      apply(msg.state);
      sendResponse({ ok: true });
    } else if (msg?.type === "status") {
      sendResponse({ enabled: current.enabled, seconds: current.seconds, nextAt });
    }
  });

  // Safari slows timers in hidden pages (minimized window, background tab, App Nap), so a
  // reload can be overdue by the time the page is shown again. Catch up immediately then.
  // A manual reload resets the countdown by itself: every page load starts a fresh timer.
  function reloadIfOverdue() {
    if (document.visibilityState === "visible" && current.enabled && nextAt && Date.now() >= nextAt) {
      clearTimeout(timer);
      nextAt = null;
      location.reload();
      return true;
    }
    return false;
  }
  // Page shown again (window restored from minimize, tab switched back to, back/forward):
  // reload if overdue, otherwise restart the countdown at the full interval.
  function onShown() {
    if (document.visibilityState !== "visible" || !current.enabled) return;
    if (!reloadIfOverdue()) apply(current);
  }
  document.addEventListener("visibilitychange", onShown);
  window.addEventListener("pageshow", (e) => { if (e.persisted) onShown(); });
  // Coming back from another app with the window still visible: only catch up, no reset.
  window.addEventListener("focus", reloadIfOverdue);

  api.runtime.sendMessage({ type: "getState", url: location.href }).then(apply).catch(() => {});
})();
