const api = globalThis.browser ?? globalThis.chrome;
const $ = (id) => document.getElementById(id);

function status(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

// This page reads and forgets straight from storage, so it doesn't depend on the background
// page answering (Safari doesn't always deliver that answer to this page).
async function loadAll() {
  const all = await api.storage.local.get(["urls", "sites"]);
  return { urls: all?.urls || {}, sites: all?.sites || {} };
}

// kind: "urls" or "sites". Removes the entry, then asks the background page to update the
// open tabs it affects; the stored change doesn't wait for that.
async function forgetEntry(kind, key) {
  let before;
  try {
    before = await loadAll();
    const remaining = { ...before[kind] };
    delete remaining[key];
    await api.storage.local.set({ [kind]: remaining });
  } catch (e) {
    status(`Couldn't forget ${key}: ${e?.message || e}`, true);
    return;
  }
  status(`Forgot ${key}.`);
  api.runtime.sendMessage({ type: "sync", before }).catch(() => {});
}

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const describe = ({ urls, sites }) => [
  plural(Object.keys(urls).length, "URL"),
  ...(Object.keys(sites).length ? [plural(Object.keys(sites).length, "site")] : []),
].join(" and ");

async function exportText() {
  const { urls, sites } = await loadAll();
  const text = JSON.stringify(
    { app: "auto-reload-tabs", version: 2, exported: new Date().toISOString(), urls, sites },
    null, 2
  );
  return { text, what: describe({ urls, sites }) };
}

$("download").addEventListener("click", async () => {
  const { text, what } = await exportText();
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const a = Object.assign(document.createElement("a"), {
    href: url,
    download: `auto-reload-tabs-${new Date().toISOString().slice(0, 10)}.json`,
  });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  status(`Exported ${what} to Downloads.`);
});

$("copy").addEventListener("click", async () => {
  const { text, what } = await exportText();
  try {
    await navigator.clipboard.writeText(text);
    status(`Copied ${what} to the clipboard.`);
  } catch (e) {
    $("paste").value = text;
    $("paste").select();
    status("Couldn't use the clipboard; the export is in the text box below, selected. Press ⌘C.", true);
  }
});

async function importText(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch (_) {
    status("That isn't valid JSON. Nothing was imported.", true);
    return;
  }
  const mode = document.querySelector('input[name="mode"]:checked').value;
  if (mode === "replace" &&
      !confirm("Replace will forget every URL and site you have remembered now and keep only the imported ones. Continue?")) {
    return;
  }
  const res = await api.runtime.sendMessage({ type: "import", data, mode });
  if (!res?.ok) {
    status(`Import failed: ${res?.error || "unknown error"}`, true);
    return;
  }
  if (res.added + res.updated === 0) {
    status(`No usable URLs or sites found${res.skipped ? ` (${res.skipped} skipped)` : ""}. Nothing changed.`, true);
    return;
  }
  const parts = [`${res.added} added`, `${res.updated} updated`];
  if (res.removed) parts.push(`${res.removed} forgotten`);
  if (res.skipped) parts.push(`${res.skipped} skipped`);
  const now = [plural(res.totalUrls, "URL"), ...(res.totalSites ? [plural(res.totalSites, "site")] : [])].join(" and ");
  status(`Imported: ${parts.join(", ")}. ${now} remembered now.`);
  render();
}

$("choose").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", async () => {
  const file = $("file").files[0];
  $("file").value = ""; // allow choosing the same file again
  if (file) await importText(await file.text());
});
$("import-paste").addEventListener("click", () => {
  const text = $("paste").value.trim();
  if (text) importText(text);
  else status("Paste an export into the text box first.", true);
});

function fillTable(table, entries, onForget) {
  const tbody = table.tBodies[0];
  tbody.textContent = "";
  for (const [key, s] of entries) {
    const tr = document.createElement("tr");
    const forget = Object.assign(document.createElement("button"), { textContent: "Forget" });
    forget.addEventListener("click", async () => {
      await onForget(key);
      render();
    });
    tr.append(
      Object.assign(document.createElement("td"), { className: "url", textContent: key }),
      Object.assign(document.createElement("td"), { className: "on", textContent: s.enabled ? "On" : "Off" }),
      Object.assign(document.createElement("td"), { className: "num", textContent: `${s.seconds}s` }),
      Object.assign(document.createElement("td"), {})
    );
    tr.lastChild.append(forget);
    tbody.append(tr);
  }
  table.hidden = entries.length === 0;
}

async function render() {
  const { urls, sites } = await loadAll();
  const sorted = (o) => Object.entries(o).sort(([a], [b]) => a.localeCompare(b));
  const siteEntries = sorted(sites);
  const urlEntries = sorted(urls);
  fillTable($("site-table"), siteEntries, (site) => forgetEntry("sites", site));
  fillTable($("url-table"), urlEntries, (url) => forgetEntry("urls", url));
  $("site-count").textContent = `(${siteEntries.length})`;
  $("count").textContent = `(${urlEntries.length})`;
  $("site-empty").hidden = siteEntries.length > 0;
  $("empty").hidden = urlEntries.length > 0;
}

// Keep the list current if settings change in the popup while this page is open.
api.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && (changes.urls || changes.sites)) render();
});

render();
