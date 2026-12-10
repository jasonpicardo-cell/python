const api = globalThis.browser ?? globalThis.chrome;
const DEFAULT_SECONDS = 5;
const list = document.getElementById("list");
const summary = document.getElementById("summary");

// tabId -> { key, checkbox, seconds, next, pin, unreachable }
const rows = new Map();

// Same key as background.js: the URL without its #fragment.
function urlKey(url) {
  try {
    const u = new URL(url);
    u.hash = "";
    return u.href;
  } catch (_) {
    return null;
  }
}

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

function setRemembered(r, remembered) {
  r.remembered = remembered;
  r.pin.classList.toggle("on", remembered);
  r.pin.disabled = !remembered;
  r.pin.title = remembered
    ? "Remembered for this URL. Click to forget (turns reload off and resets to 5s)."
    : "Not remembered. Change the checkbox or seconds to remember this URL.";
}

// Update every row showing the same URL after a save.
function applyResult(res) {
  for (const [tabId, r] of rows) {
    if (r.key !== res.key) continue;
    r.checkbox.checked = res.state.enabled;
    if (document.activeElement !== r.seconds) r.seconds.value = String(res.state.seconds);
    setRemembered(r, res.remembered);
    r.unreachable = res.state.enabled && res.reachable?.[tabId] === false;
  }
  updateSummary();
  tick();
}

async function save(tabId) {
  const r = rows.get(tabId);
  const seconds = readSeconds(r.seconds);
  if (seconds == null) return; // invalid; :invalid styling shows it
  const res = await api.runtime.sendMessage({
    type: "setState",
    url: r.key,
    state: { enabled: r.checkbox.checked, seconds },
  });
  if (res?.ok) applyResult(res);
}

async function forget(tabId) {
  const r = rows.get(tabId);
  const res = await api.runtime.sendMessage({ type: "forget", url: r.key });
  if (res?.ok) {
    rows.forEach((x) => { if (x.key === res.key) x.seconds.value = String(res.state.seconds); });
    applyResult(res);
  }
}

function updateSummary() {
  const all = [...rows.values()];
  const on = all.filter((r) => r.checkbox.checked).length;
  const kept = all.filter((r) => r.remembered).length;
  summary.textContent = `${rows.size} tabs · ${on} reloading · ${kept} remembered`;
}

function el(tag, props) {
  return Object.assign(document.createElement(tag), props);
}

function buildRow(tab, state, isCurrent) {
  const key = urlKey(tab.url);
  const row = el("div", { className: "row" + (isCurrent ? " current" : "") });

  const pin = el("button", { className: "pin", type: "button", textContent: "📌" });

  const info = el("div", { className: "tab", title: `${tab.title || ""}\n${tab.url || ""}` });
  if (tab.favIconUrl) {
    const img = el("img", { src: tab.favIconUrl, alt: "" });
    img.onerror = () => img.replaceWith(el("span", { className: "noicon" }));
    info.append(img);
  } else {
    info.append(el("span", { className: "noicon" }));
  }
  const text = el("div", { className: "text" });
  text.append(
    el("div", { className: "title", textContent: tab.title || tab.url || "Untitled" }),
    el("div", { className: "host", textContent: hostOf(tab.url) })
  );
  info.append(text);
  info.addEventListener("click", async () => {
    await api.tabs.update(tab.id, { active: true });
    if (tab.windowId != null) await api.windows.update(tab.windowId, { focused: true });
  });

  const checkbox = el("input", { type: "checkbox", checked: !!state?.enabled, title: "Auto reload this URL" });
  const seconds = el("input", {
    type: "number", min: "1", step: "1", required: true,
    value: String(state?.seconds ?? DEFAULT_SECONDS), title: "Reload interval in seconds",
  });
  const next = el("span", { className: "next" });

  if (!key) {
    checkbox.disabled = seconds.disabled = true;
    row.classList.add("disabled");
  }

  row.append(pin, info, checkbox, seconds, next);
  const r = { key, checkbox, seconds, next, pin, unreachable: false, remembered: false };
  rows.set(tab.id, r);
  setRemembered(r, !!state);

  pin.addEventListener("click", () => forget(tab.id));
  checkbox.addEventListener("change", () => save(tab.id));
  seconds.addEventListener("change", () => save(tab.id));
  seconds.addEventListener("keydown", (e) => { if (e.key === "Enter") seconds.blur(); });

  return row;
}

async function render() {
  const [tabs, all, [currentTab]] = await Promise.all([
    api.tabs.query({}),
    api.runtime.sendMessage({ type: "getAll" }),
    api.tabs.query({ active: true, currentWindow: true }),
  ]);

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
    for (const t of wTabs) {
      const key = urlKey(t.url);
      list.append(buildRow(t, key ? all?.[key] : null, t.id === currentTab?.id));
    }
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
      return;
    }
    let status = null;
    try {
      status = await api.tabs.sendMessage(tabId, { type: "status" });
    } catch (_) { /* page loading, or no access */ }
    if (status?.nextAt) {
      r.next.classList.remove("warn");
      r.next.textContent = `${Math.max(0, Math.ceil((status.nextAt - now) / 1000))}s`;
      r.next.title = "Seconds until next reload";
    } else {
      r.next.classList.toggle("warn", !!r.unreachable);
      r.next.textContent = r.unreachable ? "no access" : "…";
      r.next.title = r.unreachable
        ? "Safari has not allowed the extension on this page. Open the tab and grant access from the toolbar button."
        : "Waiting for the page to load";
    }
  }));
}

// File pickers and downloads don't work reliably inside the popup (it closes when it
// loses focus), so export/import happen on the extension's settings page.
async function openSettings(section) {
  await api.tabs.create({ url: api.runtime.getURL(`settings.html#${section}`) });
  window.close();
}
document.getElementById("export").addEventListener("click", () => openSettings("export"));
document.getElementById("import").addEventListener("click", () => openSettings("import"));

render();
setInterval(tick, 500);
