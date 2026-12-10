// Remembers reload settings per URL in storage.local as { [url]: { enabled, seconds } }.
// The URL key ignores the #fragment. A URL with default settings (off, 5s) is not stored,
// so "remembered" means the URL has an entry here. The reload timer itself runs in each
// tab's content script, so it survives this non-persistent background page being unloaded.
const api = globalThis.browser ?? globalThis.chrome;
const KEY = "urls";
const DEFAULT_SECONDS = 5;

function urlKey(url) {
  try {
    const u = new URL(url);
    u.hash = "";
    return u.href;
  } catch (_) {
    return null;
  }
}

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

const isDefault = (s) => !s.enabled && s.seconds === DEFAULT_SECONDS;

async function setBadge(tabId, state) {
  try {
    await api.action.setBadgeText({ tabId, text: state.enabled ? `${state.seconds}s` : "" });
    await api.action.setBadgeBackgroundColor?.({ tabId, color: "#1a7f37" });
  } catch (_) { /* tab may be gone */ }
}

async function pushToTab(tabId, state) {
  setBadge(tabId, state);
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

// Apply a URL's settings to every open tab showing that URL.
async function pushToUrl(key, state) {
  const tabs = (await api.tabs.query({})).filter((t) => urlKey(t.url) === key);
  const reachable = {};
  await Promise.all(tabs.map(async (t) => { reachable[t.id] = await pushToTab(t.id, state); }));
  return reachable;
}

api.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  (async () => {
    if (msg?.type === "getState") {
      // From a content script on page load.
      const key = urlKey(msg.url ?? sender.tab?.url);
      const state = normalize(key ? (await loadAll())[key] : null);
      if (sender.tab?.id != null) setBadge(sender.tab.id, state);
      return state;
    }
    if (msg?.type === "getAll") {
      return loadAll();
    }
    if (msg?.type === "setState" || msg?.type === "forget") {
      // From the popup.
      const key = urlKey(msg.url);
      if (!key) return { ok: false, error: "bad url" };
      const all = await loadAll();
      const state = msg.type === "forget" ? normalize(null) : normalize(msg.state);
      if (isDefault(state)) delete all[key];
      else all[key] = state;
      await saveAll(all);
      const reachable = await pushToUrl(key, state);
      return { ok: true, key, state, remembered: key in all, reachable };
    }
    return null;
  })().then(sendResponse, (e) => sendResponse({ ok: false, error: String(e) }));
  return true; // async response
});

// v1.0 stored settings per tab id; drop them.
api.runtime.onInstalled.addListener(() => api.storage.local.remove("tabs"));
