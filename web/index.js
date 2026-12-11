// Panel of the "ComfyUI Pack Converter" node.
export const replaceFields = true;
const API = "/api/spaghui-comfy-converter";

function el(tag, text, style) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (style) node.style.cssText = style;
  return node;
}

function button(text, onclick) {
  const item = el("button", text, "flex:1 1 auto;min-width:0;padding:4px 8px");
  item.type = "button";
  item.addEventListener("click", onclick);
  return item;
}

async function enable(folder) {
  const response = await fetch("/api/manager/configure", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: folder, enabled: true }),
  });
  if (!response.ok) throw new Error("The pack was installed but could not be enabled; enable it in the Manager.");
}

// ZIP archives above SpaghUI's 160 MiB request limit are sent in slices.
const SLICE = 48 * 1024 * 1024;

async function uploadArchive(file, query) {
  if (file.size <= 150 * 1024 * 1024) {
    return fetch(`${API}/convert?${query}`, { method: "POST", headers: { "Content-Type": "application/zip" }, body: file });
  }
  const id = crypto.randomUUID().replaceAll("-", "");
  for (let offset = 0; offset < file.size; offset += SLICE) {
    const response = await fetch(`${API}/convert_chunk?id=${id}&offset=${offset}`, {
      method: "POST", headers: { "Content-Type": "application/octet-stream" },
      body: file.slice(offset, Math.min(file.size, offset + SLICE)),
    });
    if (!response.ok) return response;
  }
  query.set("upload", id);
  return fetch(`${API}/convert?${query}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
}

function packCard(pack, refresh) {
  const card = el("div", undefined, "display:grid;gap:3px;padding:6px;border:1px solid rgba(128,128,128,.35);border-radius:6px");
  if (pack.error) {
    card.append(el("div", `${pack.folder}: ${pack.error}`, "color:#f08a8a"));
    return card;
  }
  const state = pack.loaded ? `loaded, ${pack.nodes} node(s)` : pack.enabled === false ? "disabled" : "not loaded (restart SpaghUI)";
  card.append(el("div", `${pack.name} ${pack.version} — ${state}`, "font-weight:600"));
  card.append(el("div", `data/custom_nodes/${pack.folder} · converter ${pack.converter || "?"}`, "color:var(--muted,#a6b3c4)"));
  if (pack.pending) card.append(el("div", "Update staged: applied at the next SpaghUI restart.", "color:#edbd82"));
  for (const failure of pack.failures || []) {
    card.append(el("div", `✖ ${failure.class}: ${failure.error}`, "color:#f08a8a;white-space:pre-wrap"));
  }
  if (pack.missingHostModules?.length) {
    card.append(el("div", `Optional host modules not provided: ${pack.missingHostModules.join(", ")}`, "color:#edbd82"));
  }
  for (const item of pack.dependencyStatus || []) {
    card.append(el("div", `${item.status === "satisfied" ? "✔" : "✖"} ${item.requirement}: ${item.status}${item.installed ? ` (${item.installed})` : ""}`,
      item.status === "satisfied" ? "" : "color:#edbd82"));
  }
  if ((pack.dependencyStatus || []).some(item => item.status !== "satisfied" && item.status !== "invalid")) {
    const install = button("Install missing dependencies", async () => {
      install.disabled = true;
      install.textContent = "Installing… (can take a few minutes)";
      try {
        const response = await fetch(`${API}/dependencies`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder: pack.folder, install: true }),
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
        if (result.dependencies !== "installed") alert(`Dependencies: ${result.dependencies}`);
      } catch (error) {
        alert(`Dependencies: ${error.message}`);
      }
      refresh();
    });
    card.append(install);
  }
  return card;
}

function report(target, result) {
  target.replaceChildren();
  const missing = Object.entries(result.missing || {});
  const lines = [
    `✔ ${result.name} ${result.version} → data/custom_nodes/${result.folder}`,
    `${result.classes} candidate class(es) found (not the loaded node count), ${result.webScripts} frontend script(s), ${result.apisUsed} ComfyUI API reference(s).`,
    result.pending
      ? "The pack is loaded: the update is staged and applied at the next SpaghUI restart."
      : "Enabled in the Manager. Restart SpaghUI to load it.",
  ];
  for (const line of lines) target.append(el("div", line));
  target.append(el("div", "The pack's ComfyUI API names are checked against the bridge itself; a name that exists can still behave differently."));
  if (result.apiStatus) {
    const counts = {};
    for (const info of Object.values(result.apiStatus)) counts[info.status] = (counts[info.status] || 0) + 1;
    target.append(el("div", Object.entries(counts).map(([k,v]) => `${k}: ${v}`).join(" · ")));
  }
  if (result.cachePreserved) target.append(el("div", "Existing user data preserved."));
  if (result.dependencies === "installed") target.append(el("div", "Python dependencies installed (requirements.txt)."));
  else if (result.dependencies && !["none", "skipped"].includes(result.dependencies))
    target.append(el("div", `Python dependencies: ${result.dependencies}`, "margin-top:6px;color:#edbd82;white-space:pre-wrap"));
  if (result.dependencyStatus?.length) {
    const deps = el('div', undefined, 'display:grid;gap:3px;margin-top:6px');
    const renderStatus = value => {
      deps.replaceChildren();
      for (const item of value.dependencyStatus || []) {
        deps.append(el('div', `${item.requirement}: ${item.status}${item.installed ? ' (' + item.installed + ')' : ''}`, item.status === 'satisfied' ? '' : 'color:#edbd82'));
      }
      if ((value.dependencyStatus || []).some(item => item.status !== 'satisfied')) {
        const retry = button('Retry missing dependencies', async () => {
          retry.disabled = true;
          try {
            const response = await fetch(`${API}/dependencies`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({folder:result.folder,install:true})});
            const next = await response.json();
            if (!response.ok) throw new Error(next.error || `HTTP ${response.status}`);
            renderStatus(next);
            deps.append(el('div', next.dependencies, 'white-space:pre-wrap'));
          } catch (error) { deps.append(el('div', String(error.message))); retry.disabled=false; }
        });
        deps.append(retry);
      }
    };
    renderStatus(result);
    target.append(deps);
  }
  if (result.requirements?.length && result.dependencies !== "installed") {
    target.append(el("div", "Python requirements of the original pack (install if needed):", "margin-top:6px;color:#edbd82"));
    for (const item of result.requirements) target.append(el("div", `• ${item}`, "color:#edbd82"));
  }
  if (missing.length) {
    target.append(el("div", "ComfyUI APIs without a SpaghUI equivalent yet (not blocking):", "margin-top:6px;color:#edbd82"));
    for (const [api, places] of missing) target.append(el("div", `• ${api} — ${places[0] ?? ""}`, "color:#edbd82"));
  }
  const optional = Object.entries(result.optionalMissing || {});
  if (optional.length) {
    target.append(el("div", "Imported inside try/except, not provided (the pack may still need them):", "margin-top:6px;color:#edbd82"));
    for (const [api, places] of optional) target.append(el("div", `• ${api} — ${places[0] ?? ""}`, "color:#edbd82"));
  }
  const deferred = Object.entries(result.deferred || {});
  if (deferred.length) {
    target.append(el("div", "Set aside on purpose (not missing):", "margin-top:6px;color:var(--muted,#a6b3c4)"));
    for (const [api, info] of deferred) target.append(el("div", `• ${api} — ${info.reason}`, "color:var(--muted,#a6b3c4)"));
  }
  for (const item of result.unresolvedWeb || []) target.append(el("div", `• Frontend import not provided: ${item}`, "color:#edbd82"));
}

export function render(panel) {
  const root = el("div", undefined, "display:grid;gap:7px;font-size:12px;min-width:0");
  root.addEventListener("pointerdown", event => event.stopPropagation());
  const info = el("div", "Automatic conversion: static analysis reports compatibility; a single pack-local runtime runs the original source.",
    "color:var(--muted,#a6b3c4)");
  const id = el("input", undefined, "width:100%;box-sizing:border-box");
  id.type = "text";
  id.placeholder = "Pack name (optional, e.g. minimax_h3_extender)";
  const replaceRow = el("label", undefined, "display:flex;gap:6px;align-items:center");
  const replace = el("input");
  replace.type = "checkbox";
  replaceRow.append(replace, el("span", "Replace an existing converted pack"));
  const depsRow = el("label", undefined, "display:flex;gap:6px;align-items:center");
  const deps = el("input");
  deps.type = "checkbox";
  deps.checked = true;
  depsRow.append(deps, el("span", "Install the pack's Python dependencies (requirements.txt)"));
  const file = el("input");
  file.type = "file";
  file.accept = ".zip";
  file.hidden = true;
  const url = el("input", undefined, "width:100%;box-sizing:border-box");
  url.type = "text";
  url.placeholder = "https://github.com/owner/repository";
  const status = el("div", "Choose a ZIP or a GitHub repository.", "overflow-wrap:anywhere");
  const details = el("div", undefined, "display:grid;gap:2px;overflow-wrap:anywhere;max-height:260px;overflow:auto");
  const actions = el("div", undefined, "display:flex;gap:6px;flex-wrap:wrap");
  let busy = false;

  async function run(label, request) {
    if (busy) return;
    busy = true;
    status.textContent = deps.checked ? `${label} (dependency installation can take a few minutes)` : label;
    details.replaceChildren();
    try {
      const response = await request();
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
      await enable(result.folder);
      status.textContent = "Conversion complete.";
      report(details, result);
    } catch (error) {
      status.textContent = `Error: ${error.message}`;
    } finally {
      busy = false;
    }
  }

  file.addEventListener("change", () => {
    const chosen = file.files?.[0];
    if (!chosen) return;
    const query = new URLSearchParams();
    if (id.value.trim()) query.set("id", id.value.trim());
    if (replace.checked) query.set("force", "1");
    if (deps.checked) query.set("deps", "1");
    run(`Converting ${chosen.name}…`, () => uploadArchive(chosen, query));
  });
  actions.append(
    button("Convert ZIP…", () => { file.value = ""; file.click(); }),
    button("Convert GitHub", () => run("Downloading and converting…", () => fetch(`${API}/github`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: url.value.trim(), id: id.value.trim(), force: replace.checked, deps: deps.checked }),
    }))),
  );
  const packs = el("div", undefined, "display:grid;gap:6px;max-height:320px;overflow:auto");
  async function refreshPacks() {
    packs.replaceChildren(el("div", "Checking converted packs…", "color:var(--muted,#a6b3c4)"));
    try {
      const response = await fetch(`${API}/packs`, { cache: "no-store" });
      const result = await response.json();
      packs.replaceChildren(...(result.packs?.length ? result.packs.map(pack => packCard(pack, refreshPacks))
        : [el("div", "No converted pack installed yet.", "color:var(--muted,#a6b3c4)")]));
    } catch (error) {
      packs.replaceChildren(el("div", `Error: ${error.message}`, "color:#f08a8a"));
    }
  }
  const check = button("Check installed packs (dependencies, errors)", refreshPacks);
  root.append(info, id, replaceRow, depsRow, url, actions, file, status, details, check, packs);
  panel.append(root);
}
