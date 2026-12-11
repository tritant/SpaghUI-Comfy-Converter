// ComfyUI `utils.js` subset.
export function addStylesheet(url) {
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = url.endsWith(".js") ? url.slice(0, -3) + ".css" : url;
  document.head.append(link);
}

export function clone(value) {
  return structuredClone(value);
}

export function applyTextReplacements(app, value) {
  return value;
}
