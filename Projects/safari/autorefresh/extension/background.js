// Remembers reload settings in storage.local:
//   urls:  { [url]: { enabled, seconds } }   per page; the key ignores the #fragment
//   sites: { [host]: { enabled, seconds } }  per website (host incl. port, e.g. www.example.com)
// A site rule covers every page on that host, open now or later, and takes precedence over
// the host's URL entries; those stay stored and apply again when the site rule is removed.
// A URL with default settings (off, 5s) is not stored; a site rule is kept even when off,
// because "every page here is off" is itself a setting. The reload timer itself runs in each
// tab's content script, so it survives this non-persistent background page being unloaded.
//   paused: { [tabId]: true }  tabs paused from the toolbar icon, the shortcut or the menu.
// A pause is temporary: it belongs to the tab, not the URL, and is cleared when Safari starts.
const api = globalThis.browser ?? globalThis.chrome;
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

// Site rules apply to web pages only.
function siteKey(url) {
  try {
    const u = new URL(url);
    return /^https?:$/.test(u.protocol) && u.host ? u.host : null;
  } catch (_) {
    return null;
  }
}

async function loadAll() {
  const data = await api.storage.local.get(["urls", "sites", "paused"]);
  return { urls: data.urls || {}, sites: data.sites || {}, paused: data.paused || {} };
}

async function saveAll(all) {
  await api.storage.local.set({ urls: all.urls, sites: all.sites });  // not paused: see setPaused
}

function normalize(s) {
  const seconds = Math.max(1, Math.round(Number(s?.seconds) || DEFAULT_SECONDS));
  return { enabled: !!s?.enabled, seconds };
}

const isDefault = (s) => !s.enabled && s.seconds === DEFAULT_SECONDS;

// The settings a page actually runs with: its site rule, else its URL entry, else default.
function effective(all, url) {
  const site = siteKey(url);
  if (site && all.sites[site]) return normalize(all.sites[site]);
  const key = urlKey(url);
  return normalize(key ? all.urls[key] : null);
}

// What a tab runs with: its page's settings plus whether this tab is paused.
const stateFor = (all, tab) => ({ ...effective(all, tab.url), paused: !!all.paused[tab.id] });

const GREEN = "#1a7f37", ORANGE = "#b25000";

// The live countdown (in the tab's title and on the icon) comes from the page itself, see
// content.js; this sets the starting badge and the icon's tooltip, which says what a click does.
async function setBadge(tabId, state) {
  const text = !state.enabled ? "" : state.paused ? "II" : String(state.seconds);
  const title = !state.enabled
    ? "Auto Reload Tabs: off for this page. Click to open the tab list."
    : state.paused
      ? "Auto reload paused. Click to resume."
      : `Auto reload every ${state.seconds}s. Click to pause.`;
  try {
    await api.action.setBadgeText({ tabId, text });
    await api.action.setBadgeBackgroundColor?.({ tabId, color: state.paused ? ORANGE : GREEN });
    await api.action.setTitle?.({ tabId, title });
  } catch (_) { /* tab may be gone */ }
}

// Safari can leave a call to a tab unanswered (e.g. a tab restored at startup that hasn't
// loaded yet); give up after a few seconds so a reply to the popup or settings page isn't held up.
const withTimeout = (p, ms = 3000) =>
  Promise.race([p, new Promise((_, reject) => setTimeout(() => reject(new Error("timeout")), ms))]);

async function pushToTab(tabId, state) {
  setBadge(tabId, state);
  try {
    await withTimeout(api.tabs.sendMessage(tabId, { type: "apply", state }));
    return true;
  } catch (_) {
    // No content script yet (tab opened before the extension was enabled): inject it.
    // It fetches its state on load.
    try {
      await withTimeout(api.scripting.executeScript({ target: { tabId }, files: ["content.js"] }));
      return true;
    } catch (_) {
      return false; // e.g. a Safari internal page or the site isn't allowed
    }
  }
}

// Push new settings to the open tabs whose effective settings differ between two snapshots.
const sameState = (a, b) => a.enabled === b.enabled && a.seconds === b.seconds;
const syncTabs = (before, all) => pushToTabs(all, (u) => !sameState(effective(before, u), effective(all, u)));

// Push each matching open tab its effective settings. Returns { tabId: reachable }.
// unpause: editing a page's settings also resumes its paused tabs, so a change takes effect.
async function pushToTabs(all, match, unpause = false) {
  const tabs = (await api.tabs.query({})).filter((t) => match(t.url));
  if (unpause && tabs.some((t) => all.paused[t.id])) {
    for (const t of tabs) delete all.paused[t.id];
    await api.storage.local.set({ paused: all.paused });
  }
  const reachable = {};
  await Promise.all(tabs.map(async (t) => { reachable[t.id] = await pushToTab(t.id, stateFor(all, t)); }));
  return reachable;
}

// Accepts an export file ({ urls: {...}, sites: {...} }) or a bare { url: { enabled, seconds } }
// map. Drops entries with an unusable key or interval, and default URL entries.
function sanitize(data) {
  const clean = { urls: {}, sites: {} };
  let skipped = 0;
  if (!data || typeof data !== "object" || Array.isArray(data)) return { clean, skipped };
  const isExport = typeof data.urls === "object" || typeof data.sites === "object";
  const srcUrls = isExport ? data.urls : data;
  const srcSites = isExport ? data.sites : null;
  const valid = (s) => s && typeof s === "object" && Number.isFinite(Number(s.seconds)) && Number(s.seconds) >= 1;
  if (srcUrls && typeof srcUrls === "object" && !Array.isArray(srcUrls)) {
    for (const [url, s] of Object.entries(srcUrls)) {
      const key = urlKey(url);
      if (!key || !/^(https?|file):/.test(key) || !valid(s)) { skipped++; continue; }
      const state = normalize({ enabled: s.enabled === true, seconds: s.seconds });
      if (isDefault(state)) skipped++;
      else clean.urls[key] = state;
    }
  }
  if (srcSites && typeof srcSites === "object" && !Array.isArray(srcSites)) {
    for (const [host, s] of Object.entries(srcSites)) {
      const key = typeof host === "string" ? siteKey(`https://${host}/`) : null;
      if (!key || key !== host.toLowerCase() || !valid(s)) { skipped++; continue; }
      clean.sites[key] = normalize({ enabled: s.enabled === true, seconds: s.seconds });
    }
  }
  return { clean, skipped };
}

api.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  (async () => {
    if (msg?.type === "getState") {
      // From a content script on page load.
      const url = msg.url ?? sender.tab?.url;
      const all = await loadAll();
      const state = { ...effective(all, url), paused: !!all.paused[sender.tab?.id] };
      // quiet: a re-check by a running page, whose own countdown is on the icon already.
      if (sender.tab?.id != null && !msg.quiet) setBadge(sender.tab.id, state);
      return state;
    }
    if (msg?.type === "badge") {
      // From the visible page about once a second: the countdown for the icon. The answer is
      // what the tab should run, so a page that missed an "apply" (Safari) corrects itself;
      // until it does, a paused tab keeps "II" instead of the page's stale countdown.
      const tabId = sender.tab?.id;
      if (tabId == null) return null;
      const state = stateFor(await loadAll(), { id: tabId, url: msg.url ?? sender.tab.url });
      const paused = state.enabled && state.paused;
      try {
        await api.action.setBadgeText({ tabId, text: paused ? "II" : msg.text });
        await api.action.setBadgeBackgroundColor?.({ tabId, color: paused || msg.warn ? ORANGE : GREEN });
      } catch (_) { /* tab gone */ }
      return state;
    }
    if (msg?.type === "pause") {
      // From the tab list: pause or resume one tab (tabId) or every tab (all: true).
      return { ok: true, ...(await setPaused(msg.all ? null : msg.tabId, msg.paused)) };
    }
    if (msg?.type === "sync") {
      // From the settings page, after it changed storage itself: msg.before is the old
      // { urls, sites }. Brings the open tabs in line with what is stored now.
      const before = { urls: msg.before?.urls || {}, sites: msg.before?.sites || {}, paused: {} };
      await syncTabs(before, await loadAll());
      return { ok: true };
    }
    if (msg?.type === "probe") {
      // From a content script before it reloads: is the server reachable at all?
      // Any HTTP response, even an error status, means yes; only a network failure or
      // no answer within 10s means no (reloading then would land on Safari's error page).
      try {
        const c = new AbortController();
        const t = setTimeout(() => c.abort(), 10000);
        try {
          await fetch(msg.url, { method: "HEAD", cache: "no-store", signal: c.signal });
        } finally {
          clearTimeout(t);
        }
        return { reachable: true };
      } catch (e) {
        return { reachable: false, error: String(e?.message || e) };
      }
    }
    if (msg?.type === "getAll") {
      return loadAll();
    }
    if (msg?.type === "setState" || msg?.type === "forget") {
      // From the popup or settings page. setState edits whatever governs the page: its
      // site rule if there is one, else its URL entry. forget removes the URL entry only.
      const key = urlKey(msg.url);
      if (!key) return { ok: false, error: "bad url" };
      const all = await loadAll();
      const site = siteKey(msg.url);
      let match;
      if (msg.type === "setState" && site && all.sites[site]) {
        all.sites[site] = normalize(msg.state);
        match = (u) => siteKey(u) === site;
      } else {
        const state = msg.type === "forget" ? normalize(null) : normalize(msg.state);
        if (isDefault(state)) delete all.urls[key];
        else all.urls[key] = state;
        match = (u) => urlKey(u) === key;
      }
      await saveAll(all);
      const reachable = await pushToTabs(all, match, msg.type === "setState");
      return { ok: true, ...all, reachable };
    }
    if (msg?.type === "setSite" || msg?.type === "forgetSite") {
      // setSite: make msg.state the rule for every page on the site of msg.url (or msg.site).
      // forgetSite: remove the rule; the site's pages go back to their own URL entries.
      const site = msg.site ?? siteKey(msg.url);
      if (!site) return { ok: false, error: "not a website" };
      const all = await loadAll();
      if (msg.type === "setSite") all.sites[site] = normalize(msg.state);
      else delete all.sites[site];
      await saveAll(all);
      const reachable = await pushToTabs(all, (u) => siteKey(u) === site, msg.type === "setSite");
      return { ok: true, ...all, reachable };
    }
    if (msg?.type === "import") {
      // From the settings page. mode: "merge" (default) or "replace".
      const { clean, skipped } = sanitize(msg.data);
      const before = await loadAll();
      const totals = (a) => ({ totalUrls: Object.keys(a.urls).length, totalSites: Object.keys(a.sites).length });
      if (!Object.keys(clean.urls).length && !Object.keys(clean.sites).length) {
        // Nothing usable: never let a bad file wipe settings in replace mode.
        return { ok: true, added: 0, updated: 0, removed: 0, skipped, ...totals(before) };
      }
      const all = msg.mode === "replace"
        ? { urls: {}, sites: {} }
        : { urls: { ...before.urls }, sites: { ...before.sites } };
      let added = 0, updated = 0, removed = 0;
      for (const kind of ["urls", "sites"]) {
        for (const [key, s] of Object.entries(clean[kind])) {
          if (key in before[kind]) updated++;
          else added++;
          all[kind][key] = s;
        }
        if (msg.mode === "replace") removed += Object.keys(before[kind]).filter((k) => !(k in clean[kind])).length;
      }
      await saveAll(all);
      await syncTabs(before, all); // update the open tabs whose settings changed
      return { ok: true, added, updated, removed, skipped, ...totals(all) };
    }
    return null;
  })().then(sendResponse, (e) => sendResponse({ ok: false, error: String(e) }));
  return true; // async response
});

// ---- Pause / resume ----

// Pause (paused = true), resume (false) or toggle (undefined) one tab, or every tab when
// tabId is null. Only tabs that auto reload are paused. Returns the stored data.
async function setPaused(tabId, paused) {
  const all = await loadAll();
  const tabs = await api.tabs.query({});
  const targets = tabId == null ? tabs : tabs.filter((t) => t.id === tabId);
  for (const t of targets) {
    const on = paused ?? !all.paused[t.id];
    if (on && effective(all, t.url).enabled) all.paused[t.id] = true;
    else delete all.paused[t.id];
  }
  await api.storage.local.set({ paused: all.paused });
  const ids = new Set(targets.map((t) => t.id));
  const reachable = {};
  await Promise.all(tabs.filter((t) => ids.has(t.id)).map(async (t) => {
    reachable[t.id] = await pushToTab(t.id, stateFor(all, t));
  }));
  return { ...all, reachable };
}

// The tab list (popup.html) opens in a tab of its own, next to the tab it was opened from.
// An already open list is reused.
async function openList(fromTab) {
  const base = api.runtime.getURL("popup.html");
  const url = `${base}?tab=${fromTab?.id ?? ""}`;
  const [existing] = (await api.tabs.query({})).filter((t) => t.url?.startsWith(base));
  if (existing) {
    await api.tabs.update(existing.id, { url, active: true });
    if (existing.windowId != null) await api.windows.update(existing.windowId, { focused: true });
  } else {
    await api.tabs.create({ url, ...(fromTab ? { index: fromTab.index + 1, windowId: fromTab.windowId } : {}) });
  }
}

// Icon click, shortcut or menu: pause/resume this tab if it auto reloads, else show the list.
// A second toggle of the same tab within 600ms is dropped, so one click that arrives twice
// (icon and shortcut, or a double event) can't pause and at once resume the tab.
const lastToggle = new Map();
async function toggleOrOpen(tab) {
  if (!tab?.url || tab.url.startsWith(api.runtime.getURL(""))) return openList(null);
  const now = Date.now();
  if (now - (lastToggle.get(tab.id) ?? 0) < 600) return;
  lastToggle.set(tab.id, now);
  const all = await loadAll();
  if (effective(all, tab.url).enabled) await setPaused(tab.id);
  else await openList(tab);
}

// Close a tab from the browser side: needs nothing from the page, so it works on a hung tab.
async function forceQuit(tab) {
  if (tab?.id == null) return;
  try { await api.tabs.remove(tab.id); } catch (e) { console.warn("force quit failed", e); }
}

const activeTab = async () => (await api.tabs.query({ active: true, currentWindow: true }))[0];

api.action.onClicked.addListener((tab) => toggleOrOpen(tab));

api.commands?.onCommand.addListener(async (command, tab) => {
  tab = tab ?? await activeTab();
  if (command === "toggle-pause") toggleOrOpen(tab);
  else if (command === "open-list") openList(tab);
  else if (command === "force-quit") forceQuit(tab);
});

const menus = api.contextMenus ?? api.menus;
function createMenus() {
  if (!menus) return;
  const ignore = () => void api.runtime.lastError;
  menus.removeAll(() => {
    ignore();
    menus.create({ id: "toggle-pause", title: "Pause / Resume Auto Reload", contexts: ["all"] }, ignore);
    menus.create({ id: "open-list", title: "Auto Reload Tab List…", contexts: ["all"] }, ignore);
    menus.create({ id: "force-quit", title: "Force Quit This Tab", contexts: ["all"] }, ignore);
    // The icon's own right-click menu, where Safari supports it.
    try {
      menus.create({ id: "open-list-action", title: "Tab List…", contexts: ["action"] }, ignore);
      menus.create({ id: "force-quit-action", title: "Force Quit", contexts: ["action"] }, ignore);
    } catch (_) { /* unsupported */ }
  });
}
menus?.onClicked.addListener(async (info, tab) => {
  tab = tab?.id != null ? tab : await activeTab();
  if (info.menuItemId === "toggle-pause") toggleOrOpen(tab);
  else if (String(info.menuItemId).startsWith("force-quit")) forceQuit(tab);
  else openList(tab);
});

api.tabs.onRemoved.addListener(async (tabId) => {
  const { paused } = await loadAll();
  if (paused[tabId]) {
    delete paused[tabId];
    await api.storage.local.set({ paused });
  }
});

api.runtime.onStartup?.addListener(() => {
  api.storage.local.remove("paused"); // pauses don't outlive the session
  createMenus();
});

// v1.0 stored settings per tab id; drop them.
api.runtime.onInstalled.addListener(() => {
  api.storage.local.remove("tabs");
  createMenus();
});
