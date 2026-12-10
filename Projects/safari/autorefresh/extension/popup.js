const api = globalThis.browser ?? globalThis.chrome;
const DEFAULT_SECONDS = 5;
const list = document.getElementById("list");
const summary = document.getElementById("summary");

// This page opens in a tab of its own (toolbar icon on a page that doesn't auto reload,
// ⌥⇧R, or the right-click menu). ?tab= names the tab it was opened from.
const SELF = api.runtime.getURL("");
const fromTabId = Number(new URLSearchParams(location.search).get("tab")) || null;

// tabId -> { key, site, checkbox, seconds, next, pin, siteBtn, unreachable, remembered }
const rows = new Map();
// Latest stored settings: { urls, sites, paused }.
let data = { urls: {}, sites: {}, paused: {} };

// Same keys as background.js: the URL without its #fragment, and the web page's host.
function urlKey(url) {
  try {
    const u = new URL(url);
    u.hash = "";
    return u.href;
  } catch (_) {
    return null;
  }
}

function siteKey(url) {
  try {
    const u = new URL(url);
    return /^https?:$/.test(u.protocol) && u.host ? u.host : null;
  } catch (_) {
    return null;
  }
}

// Pages that auto reload show their countdown in front of the title ("⟳12 ", "⏸ ", …);
// the list has its own column for that.
const untagged = (title) => (title || "").replace(/^(?:⟳[\d:]+h?|⏸|⚠|✎) /, "");

function hostOf(url) {
  try {
    const u = new URL(url);
    return u.host || u.protocol.replace(":", "");
  } catch (_) {
    return url || "";
  }
}

function readSeconds(input) {
  const n = Math.round(Number(input.value));
  return Number.isFinite(n) && n >= 1 ? n : null;
}

// Show a row as its stored settings say: site rule first, else URL entry, else default.
function showRow(r) {
  const siteRule = r.site ? data.sites[r.site] : null;
  const urlRule = r.key ? data.urls[r.key] : null;
  const state = siteRule ?? urlRule;
  r.checkbox.checked = !!state?.enabled;
  if (document.activeElement !== r.seconds) r.seconds.value = String(state?.seconds ?? DEFAULT_SECONDS);

  r.remembered = !!(siteRule || urlRule);
  r.pin.classList.toggle("on", !!urlRule);
  r.pin.disabled = !urlRule;
  r.pin.title = !urlRule
    ? "Not remembered. Change the checkbox or seconds to remember this URL."
    : siteRule
      ? "Remembered for this URL, but the site rule is in effect. Click to forget the URL setting."
      : "Remembered for this URL. Click to forget (turns reload off and resets to 5s).";

  r.siteBtn.classList.toggle("on", !!siteRule);
  r.siteBtn.disabled = !r.site;
  r.siteBtn.title = !r.site
    ? "Not a website"
    : siteRule
      ? `Every page on ${r.site} uses these settings. Click to go back to per-page settings.`
      : `Auto reload every page on ${r.site}, including ones opened later, every ${readSeconds(r.seconds) ?? DEFAULT_SECONDS}s.`;
  r.checkbox.title = siteRule ? `Auto reload every page on ${r.site}` : "Auto reload this URL";
}

// Refresh every row from a background response ({ ok, urls, sites, reachable }).
function applyResult(res) {
  data = { urls: res.urls, sites: res.sites, paused: res.paused || {} };
  for (const [tabId, r] of rows) {
    showRow(r);
    if (res.reachable && tabId in res.reachable) {
      r.unreachable = r.checkbox.checked && res.reachable[tabId] === false;
    }
  }
  updateSummary();
  tick();
}

async function send(msg) {
  const res = await api.runtime.sendMessage(msg);
  if (res?.ok) applyResult(res);
}

function save(tabId) {
  const r = rows.get(tabId);
  const seconds = readSeconds(r.seconds);
  if (seconds == null) return; // invalid; :invalid styling shows it
  return send({ type: "setState", url: r.url, state: { enabled: r.checkbox.checked, seconds } });
}

function toggleSite(tabId) {
  const r = rows.get(tabId);
  if (!r.site) return;
  if (data.sites[r.site]) return send({ type: "forgetSite", site: r.site });
  // Turning the site rule on means "reload every page on this site", even if this row was
  // off: an "off" site rule would silently stop the site's remembered pages from reloading.
  const seconds = readSeconds(r.seconds) ?? DEFAULT_SECONDS;
  return send({ type: "setSite", site: r.site, state: { enabled: true, seconds } });
}

function updateSummary() {
  const all = [...rows.values()];
  const on = all.filter((r) => r.checkbox.checked).length;
  const paused = [...rows.keys()].filter((id) => data.paused[id] && rows.get(id).checkbox.checked).length;
  const kept = all.filter((r) => r.remembered).length;
  summary.textContent = `${rows.size} tabs · ${on - paused} reloading` +
    (paused ? ` · ${paused} paused` : "") + ` · ${kept} remembered`;
  pauseAll.hidden = on === paused;
  resumeAll.hidden = paused === 0;
}

const pauseAll = document.getElementById("pause-all");
const resumeAll = document.getElementById("resume-all");
pauseAll.addEventListener("click", () => send({ type: "pause", all: true, paused: true }));
resumeAll.addEventListener("click", () => send({ type: "pause", all: true, paused: false }));

function el(tag, props) {
  return Object.assign(document.createElement(tag), props);
}

function buildRow(tab, isCurrent) {
  const key = urlKey(tab.url);
  const row = el("div", { className: "row" + (isCurrent ? " current" : "") });

  const pin = el("button", { className: "pin", type: "button", textContent: "📌" });
  const siteBtn = el("button", { className: "site", type: "button", textContent: "🌐" });

  const title = untagged(tab.title);
  const info = el("div", { className: "tab", title: `${title}\n${tab.url || ""}` });
  if (tab.favIconUrl) {
    const img = el("img", { src: tab.favIconUrl, alt: "" });
    img.onerror = () => img.replaceWith(el("span", { className: "noicon" }));
    info.append(img);
  } else {
    info.append(el("span", { className: "noicon" }));
  }
  const text = el("div", { className: "text" });
  text.append(
    el("div", { className: "title", textContent: title || tab.url || "Untitled" }),
    el("div", { className: "host", textContent: hostOf(tab.url) })
  );
  info.append(text);
  info.addEventListener("click", async () => {
    await api.tabs.update(tab.id, { active: true });
    if (tab.windowId != null) await api.windows.update(tab.windowId, { focused: true });
  });

  const checkbox = el("input", { type: "checkbox" });
  const seconds = el("input", {
    type: "number", min: "1", step: "1", required: true, title: "Reload interval in seconds",
  });
  // Countdown; click it to pause or resume this tab.
  const next = el("button", { className: "next", type: "button" });

  if (!key) {
    checkbox.disabled = seconds.disabled = true;
    row.classList.add("disabled");
  }

  row.append(pin, siteBtn, info, checkbox, seconds, next);
  const r = { url: tab.url, key, site: siteKey(tab.url), checkbox, seconds, next, pin, siteBtn, unreachable: false, remembered: false };
  rows.set(tab.id, r);
  showRow(r);

  pin.addEventListener("click", () => send({ type: "forget", url: tab.url }));
  siteBtn.addEventListener("click", () => toggleSite(tab.id));
  next.addEventListener("click", () => {
    if (checkbox.checked) send({ type: "pause", tabId: tab.id, paused: !data.paused[tab.id] });
  });
  checkbox.addEventListener("change", () => save(tab.id));
  seconds.addEventListener("change", () => save(tab.id));
  seconds.addEventListener("keydown", (e) => { if (e.key === "Enter") seconds.blur(); });

  return row;
}

async function render() {
  const [allTabs, all] = await Promise.all([
    api.tabs.query({}),
    api.runtime.sendMessage({ type: "getAll" }),
  ]);
  const tabs = allTabs.filter((t) => !t.url?.startsWith(SELF)); // not this list or the settings page
  data = { urls: all?.urls || {}, sites: all?.sites || {}, paused: all?.paused || {} };

  list.textContent = "";
  rows.clear();
  if (!tabs.length) {
    list.append(el("div", { className: "empty", textContent: "No open tabs." }));
    return;
  }

  const byWindow = new Map();
  for (const t of tabs) {
    if (!byWindow.has(t.windowId)) byWindow.set(t.windowId, []);
    byWindow.get(t.windowId).push(t);
  }
  let n = 1;
  for (const [, wTabs] of byWindow) {
    if (byWindow.size > 1) list.append(el("div", { className: "window-label", textContent: `Window ${n++}` }));
    wTabs.sort((a, b) => a.index - b.index);
    for (const t of wTabs) list.append(buildRow(t, t.id === fromTabId));
  }
  updateSummary();
  tick();
}

// Countdown: ask each enabled tab's content script when it will reload next.
async function tick() {
  const now = Date.now();
  await Promise.all([...rows].map(async ([tabId, r]) => {
    if (!r.checkbox.checked) {
      r.next.textContent = "";
      r.next.disabled = true;
      r.next.title = "";
      return;
    }
    r.next.disabled = false;
    let status = null;
    try {
      status = await api.tabs.sendMessage(tabId, { type: "status" });
    } catch (_) { /* page loading, or no access */ }
    if (data.paused[tabId]) {
      const left = status?.pausedLeft != null ? ` ${Math.ceil(status.pausedLeft / 1000)}s` : "";
      r.next.classList.add("warn");
      r.next.textContent = `paused${left}`;
      r.next.title = "Paused for this tab until you resume or restart Safari. Click to resume" +
        (left ? `; the countdown carries on from${left}.` : ".");
      return;
    }
    if (status?.nextAt) {
      const secs = `${Math.max(0, Math.ceil((status.nextAt - now) / 1000))}s`;
      r.next.classList.toggle("warn", !!status.waiting);
      if (status.waiting === "offline") {
        r.next.textContent = `offline ${secs}`;
        r.next.title = "The site didn't answer, so the reload was put off. Trying again in " + secs +
          (status.probeError ? `\n${status.probeError}` : "");
      } else if (status.waiting === "typing") {
        r.next.textContent = "typing";
        r.next.title = "Waiting until you stop typing on this page, so your text isn't lost";
      } else {
        r.next.textContent = secs;
        r.next.title = "Seconds until next reload. Click to pause this tab.";
      }
    } else {
      r.next.classList.toggle("warn", !!r.unreachable);
      r.next.textContent = r.unreachable ? "no access" : "…";
      r.next.title = r.unreachable
        ? "Safari has not allowed the extension on this page. Open the tab and grant access from the toolbar button."
        : "Waiting for the page to load";
    }
  }));
}

async function openSettings(section) {
  location.href = api.runtime.getURL(`settings.html#${section}`);
}
document.getElementById("export").addEventListener("click", () => openSettings("export"));
document.getElementById("import").addEventListener("click", () => openSettings("import"));

// This page can stay open: keep the list current as tabs open, close and navigate.
let renderTimer = null;
function renderSoon() {
  clearTimeout(renderTimer);
  renderTimer = setTimeout(() => { if (!document.activeElement?.matches?.("input")) render(); }, 300);
}
api.tabs.onCreated.addListener(renderSoon);
api.tabs.onRemoved.addListener(renderSoon);
// Not on title changes: countdowns change titles every second.
api.tabs.onUpdated.addListener((_id, change) => { if (change.url || change.status === "complete") renderSoon(); });
api.storage.onChanged.addListener((changes, area) => {
  if (area !== "local" || !(changes.urls || changes.sites || changes.paused)) return;
  data = {
    urls: changes.urls ? changes.urls.newValue || {} : data.urls,
    sites: changes.sites ? changes.sites.newValue || {} : data.sites,
    paused: changes.paused ? changes.paused.newValue || {} : data.paused,
  };
  rows.forEach(showRow);
  updateSummary();
});
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") render(); });

render();
setInterval(tick, 500);
