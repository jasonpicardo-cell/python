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

// Accepts an export file ({ urls: {...} }) or a bare { url: { enabled, seconds } } map.
// Drops entries with an unusable URL or interval, and default entries (nothing to remember).
function sanitize(data) {
  const src = data && typeof data.urls === "object" && data.urls ? data.urls : data;
  const clean = {};
  let skipped = 0;
  if (!src || typeof src !== "object" || Array.isArray(src)) return { clean, skipped };
  for (const [url, s] of Object.entries(src)) {
    const key = urlKey(url);
    const seconds = Number(s?.seconds);
    if (!key || !/^(https?|file):/.test(key) || !s || typeof s !== "object" ||
        !Number.isFinite(seconds) || seconds < 1) {
      skipped++;
      continue;
    }
    const state = normalize({ enabled: s.enabled === true, seconds });
    if (isDefault(state)) skipped++;
    else clean[key] = state;
  }
  return { clean, skipped };
}

// After a bulk change, update the open tabs whose URL's settings changed.
async function syncChanged(before, after) {
  const same = (a, b) => (a?.enabled ?? false) === (b?.enabled ?? false) &&
    (a?.seconds ?? DEFAULT_SECONDS) === (b?.seconds ?? DEFAULT_SECONDS);
  const tabs = await api.tabs.query({});
  await Promise.all(tabs.map((t) => {
    const key = urlKey(t.url);
    if (!key || same(before[key], after[key])) return null;
    return pushToTab(t.id, normalize(after[key]));
  }));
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
    if (msg?.type === "import") {
      // From the settings page. mode: "merge" (default) or "replace".
      const { clean, skipped } = sanitize(msg.data);
      const before = await loadAll();
      if (!Object.keys(clean).length) {
        // Nothing usable: never let a bad file wipe settings in replace mode.
        return { ok: true, added: 0, updated: 0, removed: 0, skipped, total: Object.keys(before).length };
      }
      const all = msg.mode === "replace" ? {} : { ...before };
      let added = 0, updated = 0;
      for (const [key, s] of Object.entries(clean)) {
        if (key in before) updated++;
        else added++;
        all[key] = s;
      }
      await saveAll(all);
      await syncChanged(before, all);
      const removed = msg.mode === "replace"
        ? Object.keys(before).filter((k) => !(k in clean)).length
        : 0;
      return { ok: true, added, updated, removed, skipped, total: Object.keys(all).length };
    }
    return null;
  })().then(sendResponse, (e) => sendResponse({ ok: false, error: String(e) }));
  return true; // async response
});

// v1.0 stored settings per tab id; drop them.
api.runtime.onInstalled.addListener(() => api.storage.local.remove("tabs"));
