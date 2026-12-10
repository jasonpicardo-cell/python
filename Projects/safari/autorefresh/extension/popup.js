const api = globalThis.browser ?? globalThis.chrome;
const DEFAULT_SECONDS = 5;
const list = document.getElementById("list");
const summary = document.getElementById("summary");

// tabId -> { checkbox, seconds, next }
const rows = new Map();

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

async function save(tabId) {
  const r = rows.get(tabId);
  const seconds = readSeconds(r.seconds);
  if (seconds == null) return; // invalid; :invalid styling shows it
  const res = await api.runtime.sendMessage({
    type: "setState",
    tabId,
    state: { enabled: r.checkbox.checked, seconds },
  });
  r.unreachable = r.checkbox.checked && res && res.reachable === false;
  updateSummary();
  tick();
}

function updateSummary() {
  const on = [...rows.values()].filter((r) => r.checkbox.checked).length;
  summary.textContent = `${rows.size} tabs · ${on} reloading`;
}

function buildRow(tab, state, isCurrent) {
  const row = document.createElement("div");
  row.className = "row" + (isCurrent ? " current" : "");

  const info = document.createElement("div");
  info.className = "tab";
  info.title = `${tab.title || ""}\n${tab.url || ""}`;
  if (tab.favIconUrl) {
    const img = document.createElement("img");
    img.src = tab.favIconUrl;
    img.alt = "";
    img.onerror = () => img.replaceWith(Object.assign(document.createElement("span"), { className: "noicon" }));
    info.append(img);
  } else {
    info.append(Object.assign(document.createElement("span"), { className: "noicon" }));
  }
  const text = document.createElement("div");
  text.className = "text";
  text.append(
    Object.assign(document.createElement("div"), { className: "title", textContent: tab.title || tab.url || "Untitled" }),
    Object.assign(document.createElement("div"), { className: "host", textContent: hostOf(tab.url) })
  );
  info.append(text);
  info.addEventListener("click", async () => {
    await api.tabs.update(tab.id, { active: true });
    if (tab.windowId != null) await api.windows.update(tab.windowId, { focused: true });
  });

  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.checked = !!state?.enabled;
  checkbox.title = "Auto reload this tab";

  const seconds = document.createElement("input");
  seconds.type = "number";
  seconds.min = "1";
  seconds.step = "1";
  seconds.required = true;
  seconds.value = String(state?.seconds ?? DEFAULT_SECONDS);
  seconds.title = "Reload interval in seconds";

  const next = document.createElement("span");
  next.className = "next";

  row.append(info, checkbox, seconds, next);
  rows.set(tab.id, { checkbox, seconds, next, unreachable: false });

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
    list.append(Object.assign(document.createElement("div"), { className: "empty", textContent: "No open tabs." }));
    return;
  }

  const byWindow = new Map();
  for (const t of tabs) {
    if (!byWindow.has(t.windowId)) byWindow.set(t.windowId, []);
    byWindow.get(t.windowId).push(t);
  }
  let n = 1;
  for (const [, wTabs] of byWindow) {
    if (byWindow.size > 1) {
      list.append(Object.assign(document.createElement("div"), { className: "window-label", textContent: `Window ${n++}` }));
    }
    wTabs.sort((a, b) => a.index - b.index);
    for (const t of wTabs) list.append(buildRow(t, all?.[t.id], t.id === currentTab?.id));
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

render();
setInterval(tick, 500);
