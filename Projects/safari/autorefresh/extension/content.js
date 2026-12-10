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

  api.runtime.sendMessage({ type: "getState", url: location.href }).then(apply).catch(() => {});
})();
