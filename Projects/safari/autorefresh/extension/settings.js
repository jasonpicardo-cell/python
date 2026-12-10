const api = globalThis.browser ?? globalThis.chrome;
const $ = (id) => document.getElementById(id);

function status(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

async function loadAll() {
  return (await api.runtime.sendMessage({ type: "getAll" })) || {};
}

async function exportText() {
  const urls = await loadAll();
  const text = JSON.stringify(
    { app: "auto-reload-tabs", version: 1, exported: new Date().toISOString(), urls },
    null, 2
  );
  return { text, count: Object.keys(urls).length };
}

$("download").addEventListener("click", async () => {
  const { text, count } = await exportText();
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const a = Object.assign(document.createElement("a"), {
    href: url,
    download: `auto-reload-tabs-${new Date().toISOString().slice(0, 10)}.json`,
  });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  status(`Exported ${count} URL${count === 1 ? "" : "s"} to Downloads.`);
});

$("copy").addEventListener("click", async () => {
  const { text, count } = await exportText();
  try {
    await navigator.clipboard.writeText(text);
    status(`Copied ${count} URL${count === 1 ? "" : "s"} to the clipboard.`);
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
      !confirm("Replace will forget every URL you have remembered now and keep only the imported ones. Continue?")) {
    return;
  }
  const res = await api.runtime.sendMessage({ type: "import", data, mode });
  if (!res?.ok) {
    status(`Import failed: ${res?.error || "unknown error"}`, true);
    return;
  }
  if (res.added + res.updated === 0) {
    status(`No usable URLs found${res.skipped ? ` (${res.skipped} skipped)` : ""}. Nothing changed.`, true);
    return;
  }
  const parts = [`${res.added} added`, `${res.updated} updated`];
  if (res.removed) parts.push(`${res.removed} forgotten`);
  if (res.skipped) parts.push(`${res.skipped} skipped`);
  status(`Imported: ${parts.join(", ")}. ${res.total} URLs remembered now.`);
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

async function render() {
  const all = await loadAll();
  const entries = Object.entries(all).sort(([a], [b]) => a.localeCompare(b));
  const tbody = $("rows");
  tbody.textContent = "";
  for (const [url, s] of entries) {
    const tr = document.createElement("tr");
    const forget = Object.assign(document.createElement("button"), { textContent: "Forget" });
    forget.addEventListener("click", async () => {
      await api.runtime.sendMessage({ type: "forget", url });
      render();
    });
    tr.append(
      Object.assign(document.createElement("td"), { className: "url", textContent: url }),
      Object.assign(document.createElement("td"), { className: "on", textContent: s.enabled ? "On" : "Off" }),
      Object.assign(document.createElement("td"), { className: "num", textContent: `${s.seconds}s` }),
      Object.assign(document.createElement("td"), {})
    );
    tr.lastChild.append(forget);
    tbody.append(tr);
  }
  $("count").textContent = `(${entries.length})`;
  $("empty").hidden = entries.length > 0;
  document.querySelector("table").hidden = entries.length === 0;
}

// Keep the list current if settings change in the popup while this page is open.
api.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && changes.urls) render();
});

render();
