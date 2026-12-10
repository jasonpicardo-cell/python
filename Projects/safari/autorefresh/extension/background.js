// Holds per-tab reload settings in storage.local as { [tabId]: { enabled, seconds } }.
// The reload timer itself runs in each tab's content script, so it survives this
// non-persistent background page being unloaded.
const api = globalThis.browser ?? globalThis.chrome;
const KEY = "tabs";
const DEFAULT_SECONDS = 5;

async function loadAll() {
  const data = await api.storage.local.get(KEY);
  return data[KEY] || {};
}

async function saveAll(all) {
  await api.storage.local.set({ [KEY]: all });
}

function normalize(s) {
  const seconds = Math.max(1, Math.round(Number(s?.seconds) || DEFAULT_SECONDS));
  return { enabled: !!s?.enabled, seconds };
}

async function setBadge(tabId, state) {
  try {
    await api.action.setBadgeText({ tabId, text: state.enabled ? `${state.seconds}s` : "" });
    await api.action.setBadgeBackgroundColor?.({ tabId, color: "#1a7f37" });
  } catch (_) { /* tab may be gone */ }
}

async function pushToTab(tabId, state) {
  try {
    await api.tabs.sendMessage(tabId, { type: "apply", state });
    return true;
  } catch (_) {
    // No content script yet (tab opened before the extension was enabled): inject it.
    // It fetches its state on load.
    try {
      await api.scripting.executeScript({ target: { tabId }, files: ["content.js"] });
      return true;
    } catch (_) {
      return false; // e.g. a Safari internal page or the site isn't allowed
    }
  }
}

api.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  (async () => {
    if (msg?.type === "getState") {
      // From a content script on page load.
      const tabId = sender.tab?.id;
      if (tabId == null) return null;
      const state = normalize((await loadAll())[tabId]);
      setBadge(tabId, state);
      return state;
    }
    if (msg?.type === "getAll") {
      return loadAll();
    }
    if (msg?.type === "setState") {
      // From the popup.
      const all = await loadAll();
      const state = normalize(msg.state);
      all[msg.tabId] = state;
      await saveAll(all);
      setBadge(msg.tabId, state);
      const reachable = await pushToTab(msg.tabId, state);
      return { ok: true, reachable };
    }
    return null;
  })().then(sendResponse, (e) => sendResponse({ ok: false, error: String(e) }));
  return true; // async response
});

api.tabs.onRemoved.addListener(async (tabId) => {
  const all = await loadAll();
  if (all[tabId]) {
    delete all[tabId];
    await saveAll(all);
  }
});

// Tab ids are not stable across browser launches, so start fresh.
api.runtime.onStartup.addListener(() => saveAll({}));
