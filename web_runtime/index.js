// SpaghUI web module of a node converted from ComfyUI (generated; identical for every node of the pack).
// All nodes share one ComfyUI-compatible runtime loaded from the pack's bridge URL.
const BRIDGE = "/comfy-bridge/__PACK_ID__";
const WEB = `${BRIDGE}/__web/`;
const kind = decodeURIComponent(new URL(import.meta.url).pathname.split("/")[2]);
const runtime = await import(`${WEB}scripts/app.js`);
// SpaghUI imports this module once per node type (one URL each): the pack's description and
// scripts are fetched and started once, shared by every node type of the pack.
const boots = (globalThis.__spaghuiComfyBridgeBoot ??= new Map());
if (!boots.has(BRIDGE)) {
  boots.set(BRIDGE, (async () => {
    const [info, manifest] = await Promise.all([
      fetch(`${BRIDGE}/__bridge/object_info`, { cache: "no-store" }).then(response => response.json()),
      fetch(`${WEB}_rt/bridge.json`, { cache: "no-store" }).then(response => response.json()),
    ]);
    await runtime.start(info, manifest.scripts.map(script => WEB + script));
    return info;
  })());
}
const objectInfo = await boots.get(BRIDGE);
const info = Object.values(objectInfo).find(item => item.spaghui_kind === kind);

export const hiddenFields = runtime.hiddenFieldsFor(kind);

export function render(panel, ctx) {
  if (!info) throw new Error(`Unknown converted ComfyUI node: ${kind}`);
  runtime.render(panel, ctx, info);
}
