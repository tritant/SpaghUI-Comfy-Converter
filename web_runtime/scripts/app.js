// ComfyUI `app` / LiteGraph facade for one converted pack.
//
// Original extension files run unmodified. Each SpaghUI node of this pack gets a
// persistent LiteGraph-like node object: native fields are its widgets, native
// ports are its sockets, DOM widgets live in the node's extension panel. The node
// object survives SpaghUI redraws; its DOM is moved into each new panel.
import { api } from "./api.js";

const ROOT = new URL("../../", import.meta.url).pathname.replace(/\/$/, "");
export const STATE_FIELD = "__comfy_state";

// ------------------------------------------------------------------ LiteGraph


// A plain constructor function, like LiteGraph's: extensions wrap it and call
// `existingContextMenu.apply(this, arguments)` (rgthree), which a class would refuse.
function ContextMenu(values, options = {}) {
  {
    const owner = app.graph;
    const menu = document.createElement("div");
    menu.className = "comfy-bridge-context-menu";
    Object.assign(menu.style, {
      position: "fixed", zIndex: 10000, background: "#1f2733", border: "1px solid #4a5a70",
      borderRadius: "6px", padding: "4px", minWidth: "140px", boxShadow: "0 6px 20px #0008",
      maxHeight: "60vh", overflowY: "auto", font: "12px sans-serif", color: "#dde",
    });
    const event = options.event;
    menu.style.left = `${Math.max(4, Math.min(innerWidth - 220, event?.clientX ?? 100))}px`;
    menu.style.top = `${Math.max(4, Math.min(innerHeight - 40, event?.clientY ?? 100))}px`;
    if (options.title) {
      const title = document.createElement("div");
      title.textContent = options.title;
      title.style.cssText = "padding:4px 8px;color:#9ab;font-weight:600";
      menu.append(title);
    }
    const close = () => {
      menu.remove();
      document.removeEventListener("pointerdown", outside, true);
      document.removeEventListener("keydown", escape, true);
    };
    const outside = e => { if (!menu.contains(e.target)) close(); };
    const escape = e => { if (e.key === "Escape") close(); };
    for (const value of values || []) {
      if (value === null) {
        const hr = document.createElement("hr");
        hr.style.cssText = "border:0;border-top:1px solid #445;margin:3px 0";
        menu.append(hr);
        continue;
      }
      const item = document.createElement("button");
      item.type = "button";
      const label = typeof value === "object" ? (value.content ?? value.title ?? String(value.value ?? "")) : String(value);
      item.textContent = label;
      item.disabled = Boolean(value?.disabled);
      item.style.cssText = "display:block;width:100%;text-align:left;padding:4px 8px;background:none;border:0;color:inherit;cursor:pointer";
      item.onmouseenter = () => { item.style.background = "#2f3d52"; };
      item.onmouseleave = () => { item.style.background = "none"; };
      item.onclick = e => {
        close();
        if (owner && graphs.get(owner.cacheId) !== owner) return;
        withGraph(owner, () => {
          if (typeof value?.callback === "function") value.callback.call(item, value, options, e, this);
          if (typeof options.callback === "function") options.callback.call(item, value, options, e, this);
        });
      };
      menu.append(item);
    }
    document.body.append(menu);
    setTimeout(() => {
      document.addEventListener("pointerdown", outside, true);
      document.addEventListener("keydown", escape, true);
    });
    this.root = menu;
    this.close = close;
  }
}

export const LiteGraph = {
  __spaghuiBridge: true,
  INPUT: 1, OUTPUT: 2, EVENT: -1, ACTION: -1,
  NODE_TITLE_HEIGHT: 30, NODE_WIDGET_HEIGHT: 20, NODE_SLOT_HEIGHT: 20, NODE_MIN_WIDTH: 50,
  NODE_DEFAULT_COLOR: "#333", NODE_DEFAULT_BGCOLOR: "#353535", WIDGET_BGCOLOR: "#222",
  WIDGET_OUTLINE_COLOR: "#666", WIDGET_TEXT_COLOR: "#DDD", WIDGET_SECONDARY_TEXT_COLOR: "#999",
  ALWAYS: 0, ON_EVENT: 1, NEVER: 2, ON_TRIGGER: 3,
  UP: 1, DOWN: 2, LEFT: 3, RIGHT: 4, CENTER: 5,
  BOX_SHAPE: 1, ROUND_SHAPE: 2, CIRCLE_SHAPE: 3, CARD_SHAPE: 4, ARROW_SHAPE: 5, GRID_SHAPE: 6,
  NO_TITLE: 1, TRANSPARENT_TITLE: 2, AUTOHIDE_TITLE: 3,
  NODE_SUBTEXT_SIZE: 12, NODE_COLLAPSED_WIDTH: 80, NODE_TEXT_SIZE: 14, DEFAULT_GROUP_FONT: 24,
  slot_types_default_in: {}, slot_types_default_out: {},
  isValidConnection(a, b) { return !a || !b || a === "*" || b === "*" || String(a) === String(b); },
  isInsideRectangle(x, y, left, top, width, height) { return left < x && left + width > x && top < y && top + height > y; },
  getTime() { return performance.now(); },
  // SpaghUI lays nodes out in the DOM, like ComfyUI's Nodes 2.0 (Vue) renderer.
  vueNodesMode: true,
  ContextMenu,
  registered_node_types: {},
  registerNodeType(type, base) { this.registered_node_types[type] = base; },
  createNode(type) {
    const cls = this.registered_node_types[type];
    if (!cls) return null;
    const node = new cls();
    node.type = type;
    node.comfyClass = type;
    return node;
  },
  closeAllContextMenus() { document.querySelectorAll(".comfy-bridge-context-menu").forEach(menu => menu.remove()); },
};
// Minimal legacy global facade for renderer constants; per-pack registry is
// deliberately not exposed globally. Explicit global registry access cannot be
// isolated and must not silently resolve to another pack's class.
if (typeof window !== "undefined" && !window.LiteGraph) {
  const { registered_node_types, registerNodeType, ...constants } = LiteGraph;
  window.LiteGraph = Object.freeze({ ...constants, registered_node_types: Object.freeze({}),
    registerNodeType() { throw new Error("Use the pack-local LiteGraph import to register node types."); } });
}

// Canvas-level LiteGraph classes. SpaghUI draws its own canvas, so extensions may read
// and patch these (prototype overrides, colour tables) without effect on the editor.
class LGraphCanvas {
  static node_colors = {
    red: { color: "#322", bgcolor: "#533", groupcolor: "#A88" }, brown: { color: "#332922", bgcolor: "#593930", groupcolor: "#b06634" },
    green: { color: "#232", bgcolor: "#353", groupcolor: "#8A8" }, blue: { color: "#223", bgcolor: "#335", groupcolor: "#88A" },
    pale_blue: { color: "#2a363b", bgcolor: "#3f5159", groupcolor: "#3f789e" }, cyan: { color: "#233", bgcolor: "#355", groupcolor: "#8AA" },
    purple: { color: "#323", bgcolor: "#535", groupcolor: "#a1309b" }, yellow: { color: "#432", bgcolor: "#653", groupcolor: "#b58b2a" },
    black: { color: "#222", bgcolor: "#000", groupcolor: "#444" },
  };
  static link_type_colors = {};
  static active_canvas = null;
  static onGroupAdd() {}
  static onShowPropertyEditor() {}
  static onMenuAdd() {}
  static onMenuNodeMode() {}
  static getBoundaryNodes() { return null; }
}
for (const name of ["draw", "drawFrontCanvas", "drawBackCanvas", "drawNode", "drawGroups", "drawConnections",
  "processMouseDown", "processMouseUp", "processMouseMove", "processKey", "adjustMouseEvent", "copyToClipboard",
  "pasteFromClipboard", "setDirty", "selectNode", "selectNodes", "deselectAllNodes", "centerOnNode",
  "showConnectionMenu", "showSearchBox", "showShowNodePanel", "closePanels", "setZoom", "resize"]) {
  LGraphCanvas.prototype[name] = function () {};
}
LGraphCanvas.prototype.getCanvasMenuOptions = function () { return []; };
LGraphCanvas.prototype.getNodeMenuOptions = function () { return []; };
LGraphCanvas.prototype.getGroupMenuOptions = function () { return []; };

class LGraphGroup {
  constructor(title = "Group") { this.title = title; this._bounding = [0, 0, 140, 80]; this._nodes = []; }
  get pos() { return this._bounding.slice(0, 2); }
  get size() { return this._bounding.slice(2, 4); }
  recomputeInsideNodes() {}
}

class LLink {
  constructor(id, type, originId, originSlot, targetId, targetSlot) {
    Object.assign(this, { id, type, origin_id: originId, origin_slot: originSlot, target_id: targetId, target_slot: targetSlot });
  }
}
LiteGraph.LGraphCanvas = LGraphCanvas;
LiteGraph.LGraphGroup = LGraphGroup;
LiteGraph.LLink = LLink;

// ------------------------------------------------------------------ graph

const LINK_BASE = 1_000_000;

function linkMap(graph) {
  const map = new Map();
  return new Proxy(map, {
    get(target, property) {
      if (property === "get") return id => target.get(Number(id));
      if (property === "has") return id => target.has(Number(id));
      if (property === "set") return (id, value) => target.set(Number(id), value);
      if (property === "delete") return id => target.delete(Number(id));
      if (property === "values" || property === "keys" || property === "entries" || property === "forEach"
          || property === Symbol.iterator || property === "clear") {
        const value = target[property];
        return typeof value === "function" ? value.bind(target) : value;
      }
      if (property === "size") return target.size;
      if (typeof property === "string" && /^\d+$/.test(property)) return target.get(Number(property));
      return Reflect.get(target, property);
    },
    ownKeys(target) { return [...target.keys()].map(String); },
    getOwnPropertyDescriptor(target, key) {
      return target.has(Number(key)) ? { enumerable: true, configurable: true, value: target.get(Number(key)) } : undefined;
    },
  });
}

class ComfyGraph {
  constructor(cacheId) {
    this.cacheId = cacheId;
    this.nodes = new Map();       // id -> facade node
    this.stubs = new Map();       // id -> foreign node view
    this.links = linkMap(this);
    this._links = this.links;
    this.linkIds = new Map();
    this.nextLinkId = LINK_BASE;
    this.extra = {};
    this.config = {};
    this.nodeOutputs = Object.create(null);
    this.runningNodeId = null;
    this.list_of_graphcanvas = [];
    this.nativeContext = null;
    this.nativeRevision = null;
  }

  edit(operation) {
    // Use a live native editor on the active canvas, not private DOM state.
    for (const node of [...this.nodes.values()].reverse()) {
      const ctx = node.__bridge.ctx;
      if (typeof ctx?.editGraph !== "function" || node.__bridge.detached) continue;
      const value = ctx.editGraph(operation);
      if (value) { this.nativeRevision = null; this.refreshObserved(); return value; }
    }
    return false;
  }

  snapshotNative() {
    const candidates = [...this.nodes.values()].map(n => n.__bridge.ctx).filter(c => typeof c?.getGraphSnapshot === "function");
    for (const ctx of candidates) {
      const snapshot = safe(() => ctx.getGraphSnapshot());
      if (snapshot?.cacheId === this.cacheId && Array.isArray(snapshot.nodes)) return snapshot;
    }
    return null;
  }

  refreshNative(snapshot) {
    const ids = new Set(snapshot.nodes.map(n => String(n.id)));
    for (const node of [...this.nodes.values()]) if (!ids.has(String(node.id))) retireObserved(node);
    for (const id of this.stubs.keys()) if (!ids.has(id)) this.stubs.delete(id);
    for (const data of snapshot.nodes) {
      if (this.nodes.has(String(data.id))) continue;
      const stub = stubNode(this, {...data, port: data.outputs?.[0]?.key});
      stub.title = data.title || stub.title;
      stub.pos = [data.x || 0, data.y || 0];
      stub.size = [data.width || 236, data.height || 80];
      stub.outputs = (data.outputs || []).map((p,i) => ({name:p.label || p.key, __key:p.key, type:app.kindToClass.get(data.type)?.output?.[i] || p.type, links:[]}));
      stub.inputs = (data.ports || []).map(p => ({name:p.key, type:p.type, link:null}));
      stub.findInputSlot = name => stub.inputs.findIndex(i => i.name === name);
      stub.findOutputSlot = name => stub.outputs.findIndex(o => o.name === name || o.__key === name);
      stub.getInputLink = slot => this.links.get(stub.inputs[slot]?.link) || null;
      stub.getInputNode = slot => this.getNodeById(stub.getInputLink(slot)?.origin_id);
      stub.getOutputNodes = slot => [...new Set((stub.outputs[slot]?.links || []).map(id => this.getNodeById(this.links.get(id)?.target_id)).filter(Boolean))];
      stub.serialize = () => ({id:stub.id, type:stub.type, pos:stub.pos, size:stub.size,
        inputs:stub.inputs.map(p => ({...p})), outputs:stub.outputs.map(p => ({...p})), widgets_values:stub.widgets.map(w=>w.value)});
      stub.isInputConnected = slot => !!stub.getInputLink(slot);
      stub.isOutputConnected = slot => !!stub.outputs[slot]?.links?.length;
      stub.disconnectInput = slot => this.edit({action:'disconnect', target:stub.id, input:stub.inputs[slot]?.name});
      stub.disconnectOutput = (slot,target) => disconnectOutput(stub,slot,target);
      stub.connect = (slot,target,targetSlot) => connectNodes(stub,slot,target,targetSlot);
    }
    this.links.clear();
    for (const data of snapshot.nodes) {
      const node = this.getNodeById(data.id);
      if (!node) continue;
      // Some widgets only have a LiteGraph socket while connected.
      for (const [name, source] of Object.entries(data.inputs || {})) {
        if (!node.inputs.some(p => p.name === name)) node.inputs.push({name, type:'*', link:null, widget:{name}});
      }
      for (const [slot, input] of (node.inputs || []).entries()) {
        const source = data.inputs?.[input.name];
        input.link = source ? this.idFor(data.id, input.name) : null;
        if (!source) continue;
        const origin = this.getNodeById(source.node);
        this.links.set(input.link, {id:input.link, origin_id:source.node, origin_port:source.port,
          origin_slot:(origin?.outputs || []).findIndex(p => p.__key === source.port || p.name === source.port),
          target_id:data.id, target_slot:slot, type:input.type});
      }
    }
    this.rebuildOutputs();
    this.nativeRevision = snapshot.revision;
  }

  idFor(target, port) {
    const key = JSON.stringify([String(target), String(port)]);
    if (!this.linkIds.has(key)) this.linkIds.set(key, this.nextLinkId++);
    return this.linkIds.get(key);
  }

  rebuildOutputs() {
    for (const node of this._nodes) {
      for (const output of node.outputs || []) output.links = [];
    }
    for (const link of this.links.values()) {
      if (link.origin_id == null) continue;
      const origin = this.getNodeById(link.origin_id);
      if (!origin) continue;
      const slot = (origin.outputs || []).findIndex(output => output.__key === link.origin_port || output.name === link.origin_port);
      if (slot < 0) continue;
      link.origin_slot = slot;
      origin.outputs[slot].links.push(link.id);
    }
  }

  // Only previously observed native nodes can be refreshed. No attempt to
  // reach into the host graph or synthesize missing native connections.
  refreshObserved() {
    if (this.refreshing) return;
    this.refreshing = true;
    try {
      const snapshot = this.snapshotNative();
      if (snapshot) { this.refreshNative(snapshot); return; }
      for (const node of [...this.nodes.values()]) {
        if (node.__bridge.detached && !observedAlive(node)) retireObserved(node);
      }
      for (const node of this.nodes.values()) node.__bridgeSyncLinks();
      const origins = new Set([...this.links.values()].map(link => String(link.origin_id)));
      for (const id of this.stubs.keys()) if (!origins.has(id)) this.stubs.delete(id);
      this.rebuildOutputs();
    } finally { this.refreshing = false; }
  }

  get _nodes() {
    return [...this.nodes.values(), ...this.stubs.values()];
  }

  get nodes_list() {
    return this._nodes;
  }

  getNodeById(id) {
    const key = String(id);
    if (!this.refreshing && !this.nodes.has(key) && !this.stubs.has(key) && [...this.nodes.values()].some(n => n.__bridge.ctx?.getGraphSnapshot)) this.refreshObserved();
    return this.nodes.get(key) || this.stubs.get(key) || null;
  }

  findNodesByType(type) {
    if (!this.refreshing && [...this.nodes.values()].some(n => n.__bridge.ctx?.getGraphSnapshot)) this.refreshObserved();
    return this._nodes.filter(node => node.type === type || node.comfyClass === type);
  }

  findNodesByClass(type) {
    return this.findNodesByType(type);
  }

  setDirtyCanvas() {
    for (const node of this.nodes.values()) safe(() => node.__bridgeRefreshSoon?.());
  }
  change() {}
  afterChange() {}
  beforeChange() {}
  updateExecutionOrder() {}
  runStep() {}
  serialize() { return app.serializeGraph(this); }

  removeLink(id) {
    const link = this.links.get(id);
    const target = this.getNodeById(link?.target_id);
    if (!target || !target.inputs[link.target_slot]) return false;
    return this.edit({action:'disconnect', target:target.id, input:target.inputs[link.target_slot].name});
  }

  remove(node) {
    return node?.graph === this && this.edit({action:'remove', target:node.id});
  }

  add(node) {
    if (!node || node.graph || !classes.has(node.comfyClass ?? node.type)) return false;
    const info = classes.get(node.comfyClass ?? node.type).nodeData;
    const id = this.edit({action:'add', type:info.spaghui_kind, x:node.pos?.[0] ?? 0, y:node.pos?.[1] ?? 0});
    if (!id) return false;
    return this.getNodeById(id) || false;
  }
}

// ------------------------------------------------------------------ node facade

// V3 combos come as ["COMBO", { options: [...] }]: the same as the V1 [[...], options] form.
function comboSpec(spec) {
  return spec?.[0] === "COMBO" && Array.isArray(spec?.[1]?.options) ? [spec[1].options, spec[1]] : spec;
}

function widgetType(spec) {
  let [type, options] = comboSpec(spec);
  if (typeof type === "string" && type.includes(",") && options && "default" in options) type = type.split(",")[0].trim();
  if (options?.socketless && !["INT", "FLOAT", "BOOLEAN", "STRING"].includes(type) && !Array.isArray(type)) return typeof options.default === "string" ? "text" : "customtext";
  if (Array.isArray(type)) return "combo";
  if (type === "INT" || type === "FLOAT") return "number";
  if (type === "BOOLEAN") return "toggle";
  if (type === "STRING") return options?.multiline ? "customtext" : "text";
  return null;
}

class ComfyNodeBase {
  constructor(title) {
    this.title = title || this.constructor.title || this.constructor.comfyClass;
    this.type = this.constructor.comfyClass;
    this.comfyClass = this.constructor.comfyClass;
    this.properties = {};
    this.properties_info = [];
    this.widgets = [];
    this.inputs = [];
    this.outputs = [];
    this.flags = {};
    this.mode = 0;
    this.pos = [0, 0];
    this.size = [236, 80];
    this.color = undefined;
    this.bgcolor = undefined;
    this.serialize_widgets = true;
    this.isVirtualNode = false;
    this.__bridge = { pending: {}, extra: {}, domWidgets: [], container: null, ctx: null, connected: {} };
  }

  get graph() {
    return this.__bridge.graph;
  }

  set graph(value) {
    this.__bridge.graph = value;
  }

  // --- widgets
  addWidget(type, name, value, callback, options = {}) {
    if (typeof options === "string") options = { property: options };
    const widget = makeWidget(this, { type, name, value, callback, options: options || {} });
    this.widgets.push(widget);
    if (type === "button") attachButton(this, widget);
    watchLoose(this);
    return widget;
  }

  addCustomWidget(widget) {
    widget.options = widget.options || {};
    const value = widget.value;
    const custom = makeWidget(this, { ...widget, type: widget.type || "custom", custom: true });
    Object.setPrototypeOf(custom, widget);
    // The widget's own pointer handling and size (class methods, rgthree's widgets) must not be
    // hidden by the generic stubs.
    for (const name of ["mouse", "computeSize"]) {
      if (typeof widget[name] === "function") delete custom[name];
    }
    if (value !== undefined) custom.value = value;
    this.widgets.push(custom);
    watchLoose(this);
    return custom;
  }

  addDOMWidget(name, type, element, options = {}) {
    const node = this;
    const widget = makeWidget(this, { type, name, value: undefined, options, dom: true });
    widget.element = element;
    widget.inputEl = element;
    widget.draw = () => {};
    widget.onRemove = () => element.remove();
    if (options.getValue) Object.defineProperty(widget, "value", {
      get: () => options.getValue(), set: v => { options.setValue?.(v); node.__bridgeSaveSoon(); },
      configurable: true, enumerable: true,
    });
    this.widgets.push(widget);
    this.__bridge.domWidgets.push(widget);
    const container = this.__bridgeContainer();
    const wrapper = document.createElement("div");
    wrapper.className = "comfy-bridge-dom-widget lg-node-widget col-span-full";
    wrapper.dataset.widget = name;
    wrapper.style.cssText = "position:relative;min-width:0;min-height:0;display:flex;flex-direction:column";
    wrapper.append(element);
    container.append(wrapper);
    widget.__wrapper = wrapper;
    watchDomWidgetFit(widget);
    return widget;
  }

  removeWidget(widget) {
    if (typeof widget === "number") widget = this.widgets[widget];
    if (!widget) return;
    const index = this.widgets.indexOf(widget);
    if (index >= 0) this.widgets.splice(index, 1);
    // A removed script widget no longer sends a value (Power Lora Loader rows).
    if (widget.name && !this.__bridge.fields.has(widget.name)) delete this.__bridge.extra[widget.name];
    const domIndex = this.__bridge.domWidgets.indexOf(widget);
    if (domIndex >= 0) this.__bridge.domWidgets.splice(domIndex, 1);
    widget.__wrapper?.remove();
    widget.onRemove?.();
  }

  // --- sockets
  addInput(name, type, extra = {}) {
    const input = { name, type, link: null, label: extra.label ?? name, ...extra };
    this.inputs.push(input);
    this.__bridgeSyncLinks();
    return input;
  }

  removeInput(slot) {
    const removed = this.inputs.splice(slot, 1)[0];
    this.onInputRemoved?.(slot, removed);
    return removed;
  }

  addOutput(name, type, extra = {}) {
    const output = { name, type, links: [], label: extra.label ?? name, ...extra };
    this.outputs.push(output);
    this.__bridgeRefreshSoon();
    return output;
  }

  removeOutput(slot) {
    this.__bridgeRefreshSoon();
    return this.outputs.splice(slot, 1)[0];
  }

  findInputSlot(name) {
    return this.inputs.findIndex(input => input.name === name);
  }

  findOutputSlot(name) {
    return this.outputs.findIndex(output => output.name === name);
  }

  getInputLink(slot) {
    const id = this.inputs[slot]?.link;
    return id == null ? null : this.graph?.links.get(id) ?? null;
  }

  getInputNode(slot) {
    const link = this.getInputLink(slot);
    return link ? this.graph?.getNodeById(link.origin_id) ?? null : null;
  }

  getInputData(slot) {
    return undefined;
  }

  getOutputNodes(slot) {
    this.graph?.refreshObserved();
    const ids = this.outputs[slot]?.links || [];
    const nodes = ids.map(id => this.graph?.links.get(id)).filter(Boolean)
      .map(link => this.graph?.getNodeById(link.target_id)).filter(Boolean);
    return [...new Set(nodes)];
  }

  isInputConnected(slot) {
    return this.inputs[slot]?.link != null;
  }

  isOutputConnected(slot) {
    this.graph?.refreshObserved();
    return Boolean(this.outputs[slot]?.links?.length);
  }

  disconnectInput(slot) {
    if (typeof slot === 'string') slot = this.findInputSlot(slot);
    const input = this.inputs[slot];
    if (!input) return false;
    return this.graph?.edit({action:'disconnect', target:this.id, input:input.name}) || false;
  }

  disconnectOutput(slot, target) {
    return disconnectOutput(this, slot, target);
  }

  connect(slot, target, targetSlot) {
    return connectNodes(this, slot, target, targetSlot);
  }

  // --- geometry and canvas
  computeSize() {
    const container = this.__bridge.container;
    const width = Math.max(this.size[0], container?.scrollWidth || 0);
    return [width, Math.max(80, (container?.scrollHeight || 0) + 60)];
  }

  setSize(size) {
    this.size = [Number(size?.[0]) || this.size[0], Number(size?.[1]) || this.size[1]];
    withGraph(this.graph, () => this.onResize?.(this.size));
    this.__bridgeApplyWidth();
    this.__bridgeRefreshSoon();
  }

  // Extensions mark the canvas dirty after changing widgets (hidden rows, canvas widgets):
  // SpaghUI has no canvas loop, so refresh this node's visibility and drawings instead.
  setDirtyCanvas() { this.__bridgeRefreshSoon(); }
  setDirty() { this.__bridgeRefreshSoon(); }

  __bridgeRefreshSoon() {
    if (this.__bridge.refreshQueued) return;
    this.__bridge.refreshQueued = true;
    queueMicrotask(() => {
      this.__bridge.refreshQueued = false;
      if (this.__bridge.detached) return;
      applyVisibility(this);
      for (const widget of this.widgets || []) safe(() => widget.__bridgePaint?.());
    });
  }
  collapse() {}
  getTitle() { return this.title; }
  getBounding() { return [this.pos[0], this.pos[1], this.size[0], this.size[1]]; }

  // --- properties
  addProperty(name, value) {
    this.properties[name] = value;
    return this.properties_info.push({ name, default_value: value });
  }

  setProperty(name, value) {
    const previous = this.properties[name];
    this.properties[name] = value;
    if (this.onPropertyChanged?.(name, value, previous) === false) this.properties[name] = previous;
    this.__bridgeSaveSoon();
  }

  // --- serialization (ComfyUI workflow node shape)
  serialize() {
    return {
      id: this.id, type: this.type, pos: [...this.pos], size: [...this.size], flags: { ...this.flags },
      mode: this.mode, order: 0, properties: structuredClone(this.properties),
      widgets_values: this.widgets.filter(widget => widget.serialize !== false && widget.options?.serialize !== false)
        .map(widget => widget.value),
      inputs: this.inputs.map(input => ({ ...input })), outputs: this.outputs.map(output => ({ ...output })),
    };
  }

  configure(info) {
    if (info?.properties) Object.assign(this.properties, info.properties);
    this.onConfigure?.(info);
  }

  // --- bridge internals
  __bridgeContainer() {
    if (!this.__bridge.container) {
      const container = document.createElement("div");
      container.className = "comfy-bridge-node lg-node-widgets";
      container.style.cssText = "display:grid;gap:6px;min-width:0;min-height:0;flex:1 1 auto;grid-template-columns:minmax(0,1fr)";
      container.addEventListener("pointerdown", event => event.stopPropagation());
      container.addEventListener("wheel", event => event.stopPropagation(), { passive: true });
      trackInteraction(this, container);
      this.__bridge.container = container;
    }
    return this.__bridge.container;
  }

  // ComfyUI's own frontend previews `images` / `audio` UI results on any node.
  __bridgeCorePreview(output) {
    const media = [...(Array.isArray(output?.images) ? output.images : []),
      ...(Array.isArray(output?.audio) ? output.audio.map(item => ({ ...item, __audio: true })) : [])]
      .filter(item => item && typeof item.filename === "string");
    let box = this.__bridge.preview;
    if (!media.length) {
      box?.remove();
      return;
    }
    if (!box) {
      box = this.__bridge.preview = document.createElement("div");
      box.className = "comfy-bridge-preview";
      box.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;min-width:0";
    }
    const stamp = Date.now();
    box.replaceChildren(...media.slice(0, 64).map(item => {
      const query = new URLSearchParams({ filename: item.filename, subfolder: item.subfolder ?? "",
        type: item.type ?? "output", t: String(stamp) });
      const src = `${ROOT}/api/view?${query}`;
      let element;
      if (item.__audio || /\.(flac|wav|mp3|ogg|opus|m4a)$/i.test(item.filename)) {
        element = document.createElement("audio");
        element.controls = true;
        element.style.cssText = "width:100%";
      } else if (/\.(mp4|webm|mov|mkv)$/i.test(item.filename)) {
        element = document.createElement("video");
        Object.assign(element, { controls: true, loop: true, muted: true, autoplay: true, playsInline: true });
        element.style.cssText = "max-width:100%;border-radius:4px";
      } else {
        element = document.createElement("img");
        element.loading = "lazy";
        element.alt = item.filename;
        element.style.cssText = `max-width:${media.length > 1 ? "calc(50% - 2px)" : "100%"};height:auto;border-radius:4px`;
      }
      element.src = src;
      return element;
    }));
    const container = this.__bridgeContainer();
    if (box.parentNode !== container) container.append(box);
  }

  __bridgeSyncLinks() {
    const ctx = this.__bridge.ctx;
    if (!ctx || !this.graph) return;
    // Replace this target's observations, including deleted/reordered inputs.
    for (const link of [...this.graph.links.values()]) {
      if (String(link.target_id) === String(this.id)) this.graph.links.delete(link.id);
    }
    this.inputs.forEach((input, slot) => {
      const source = safe(() => ctx.getInputSource(input.name));
      const connected = Boolean(source) || safe(() => ctx.isConnected(input.name));
      const id = connected ? this.graph.idFor(this.id, input.name) : null;
      if (id != null) {
        let origin = null;
        let originSlot = -1;
        if (source) {
          origin = this.graph.nodes.get(String(source.id)) || stubNode(this.graph, source);
          const outputs = origin.outputs || [];
          originSlot = outputs.findIndex(output => output.__key === source.port || output.name === source.port);
        }
        const link = { id, origin_id: origin?.id ?? null, origin_slot: originSlot, origin_port: source?.port ?? null,
          target_id: this.id, target_slot: slot, type: input.type };
        this.graph.links.set(id, link);
      }
      input.link = id;
    });
    this.graph.rebuildOutputs();
  }

  __bridgeApplyWidth() {
    const container = this.__bridge.container;
    const card = container?.closest?.(".node");
    if (!card) return;
    // Native resize owns explicit dimensions. Never leave a stale min-width
    // behind when the user shrinks the card after an automatic size hint.
    if (card.style.width) {
      if (this.__bridge.hintedCard === card) card.style.minWidth = "";
      return;
    }
    const width = Math.round(this.size[0]);
    if (width > 236) {
      card.style.minWidth = `${Math.min(1200, width)}px`;
      this.__bridge.hintedCard = card;
    }
  }

  __bridgeSaveSoon() {
    scheduleFlush(this);
  }
}

function connectNodes(origin, slot, target, targetSlot) {
  const graph = origin.graph;
  if (!graph || target?.graph !== graph) return null;
  if (typeof slot === 'string') slot = origin.outputs.findIndex(p => p.name === slot || p.__key === slot);
  if (typeof targetSlot === 'string') targetSlot = target.inputs.findIndex(p => p.name === targetSlot);
  const output = origin.outputs[slot], input = target.inputs[targetSlot];
  if (!output || !input || !graph.edit({action:'connect', source:origin.id, output:output.__key || output.name,
      target:target.id, input:input.name})) return null;
  return graph.links.get(graph.idFor(target.id,input.name)) || null;
}
function disconnectOutput(node, slot, target) {
  const graph = node.graph;
  if (!graph) return false;
  graph.refreshObserved();
  if (typeof slot === 'string') slot = node.outputs.findIndex(p => p.name === slot || p.__key === slot);
  const ids = [...(node.outputs[slot]?.links || [])];
  let removed = false;
  for (const id of ids) {
    const link = graph.links.get(id);
    if (link && (!target || String(link.target_id) === String(target.id ?? target))) removed = graph.removeLink(id) || removed;
  }
  return removed;
}

function safe(fn) {
  try { return fn(); } catch { return null; }
}

function observedAlive(node) {
  const ctx = node.__bridge.ctx;
  if (!ctx) return false;
  // Native setParams({}) is a no-op, returning false for removed identities.
  if (typeof ctx.setParams !== "function") return true;
  try { return ctx.setParams({}) !== false; }
  catch { return true; } // do not destroy a facade for a transient exception
}

function retireObserved(node) {
  const state = node.__bridge;
  const graph = node.graph;
  if (!graph || graph.nodes.get(String(node.id)) !== node) return;
  graph.nodes.delete(String(node.id));
  for (const link of [...graph.links.values()]) {
    if (String(link.target_id) === String(node.id) || String(link.origin_id) === String(node.id)) graph.links.delete(link.id);
  }
  flushQueue.delete(node);
  for (const row of state.looseRows?.values() || []) row.remove();
  state.looseRows?.clear();
  LOOSE_NODES.delete(node);
  if (!LOOSE_NODES.size && looseTimer !== null) { clearInterval(looseTimer); looseTimer = null; }
  delete graph.nodeOutputs[String(node.id)];
  if (String(graph.runningNodeId) === String(node.id)) graph.runningNodeId = null;
  state.ctx = null;
  safe(() => withGraph(graph, () => node.onRemoved?.()));
  for (const widget of [...state.domWidgets]) safe(() => node.removeWidget(widget));
  state.container?.remove();
  graph.rebuildOutputs();
}

function stubNode(graph, source) {
  const info = app.kindToClass.get(source.type);
  const previous = graph.stubs.get(String(source.id));
  if (previous && previous.__sourceType === source.type) {
    previous.widgets = Object.entries(source.params || {}).filter(([name]) => name !== STATE_FIELD)
      .map(([name, value]) => ({ name, value, type: typeof value === "number" ? "number" : "text", options: {} }));
    if (source.port && !previous.outputs.some(output => output.__key === source.port))
      previous.outputs.push({ name: source.port, type: "*", links: [], __key: source.port });
    return previous;
  }
  const stub = {
    __sourceType: source.type,
    id: source.id, type: info?.name ?? source.type, comfyClass: info?.name ?? source.type,
    title: info?.display_name ?? source.type, properties: {}, flags: {}, mode: 0, inputs: [],
    outputs: (info?.spaghui_outputs ?? (source.port ? [source.port] : [])).map((key, index) => ({
      name: info?.output_name?.[index] ?? key, type: info?.output?.[index] ?? "*", links: [], __key: key,
    })),
    widgets: Object.entries(source.params || {}).filter(([name]) => name !== STATE_FIELD)
      .map(([name, value]) => ({ name, value, type: typeof value === "number" ? "number" : "text", options: {} })),
    size: [236, 80], pos: [0, 0], graph, isVirtualNode: false,
    getInputNode: () => null, getInputLink: () => null, findInputSlot: () => -1,
  };
  if (source.port && !stub.outputs.some(output => output.__key === source.port))
    stub.outputs.push({ name: source.port, type: "*", links: [], __key: source.port });
  graph.stubs.set(String(source.id), stub);
  return stub;
}

// ------------------------------------------------------------------ widgets

function makeWidget(node, { type, name, value, callback, options, dom = false, custom = false }) {
  const widget = {
    type, name, label: options?.label ?? name, options: options || {}, callback, y: 0, last_y: 0,
    computedHeight: 0, disabled: false, hidden: false, serialize: options?.serialize,
    draw() {}, computeSize: undefined, mouse() { return false; }, __bridgeNode: node, __custom: custom,
  };
  if (!dom) {
    let local = value;
    Object.defineProperty(widget, "value", {
      get() {
        if (node.__bridge.fields.has(name)) return readField(node, name);
        return local;
      },
      set(next) {
        if (node.__bridge.fields.has(name)) writeField(node, name, next);
        else {
          local = next;
          if (!dom) node.__bridge.extra[name] = next;
          node.__bridgeSaveSoon();
        }
      },
      configurable: true, enumerable: true,
    });
  }
  return widget;
}

function attachButton(node, widget) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = widget.label || widget.name;
  button.className = "comfy-bridge-button";
  button.style.cssText = "width:100%;padding:4px 8px";
  button.onclick = event => {
    withGraph(node.graph, () => widget.callback?.call(widget, widget, app.canvas, node, [0, 0], event));
  };
  button.__bridgeWidget = widget;
  const wrapper = document.createElement("div");
  wrapper.append(button);
  node.__bridgeContainer().append(wrapper);
  widget.__wrapper = wrapper;
  widget.element = button;
}

// ------------------------------------------------------------------ widgets created by pack scripts
// ComfyUI draws every widget on its canvas, so extensions freely add combos, numbers or
// canvas-drawn widgets at runtime (and splice node.widgets directly). Widgets that are
// not SpaghUI fields get a DOM control here, kept in node.widgets order.

const LOOSE_NODES = new Set();
let looseTimer = null;
const LOOSE_TYPES = new Set(["combo", "number", "slider", "int", "float", "text", "string", "customtext",
  "toggle", "boolean"]);

function watchLoose(node) {
  LOOSE_NODES.add(node);
  queueMicrotask(() => syncLooseWidgets(node));
  looseTimer ??= setInterval(() => {
    for (const item of LOOSE_NODES) {
      const container = item.__bridge.container;
      if (container?.isConnected) { syncLooseWidgets(item); applyVisibility(item); }
    }
  }, 250);
}

function widgetDraw(widget) {
  if (widget.__bridgeNode && !widget.__custom) return null;
  let draw = widget.draw;
  if (widget.__custom) draw = Object.getPrototypeOf(widget)?.draw;
  return typeof draw === "function" && !/^\s*draw\s*\(\)\s*\{\s*\}\s*$/.test(String(draw)) ? draw : null;
}

function isLoose(node, widget) {
  if (!widget || node.__bridge.fields.has(widget.name) || widget.type === "button" || widget.element) return false;
  if (widget.hidden || widget.type === "hidden" || String(widget.type).startsWith("converted-widget")) return false;
  return LOOSE_TYPES.has(String(widget.type).toLowerCase()) || Boolean(widgetDraw(widget));
}

function comboValues(widget, node) {
  let values = widget.options?.values;
  if (typeof values === "function") values = safe(() => values(widget, node)) || [];
  if (values && !Array.isArray(values) && typeof values === "object") values = Object.keys(values);
  return Array.isArray(values) ? values : [];
}

function fireWidget(node, widget, value, event) {
  widget.value = value;
  try {
    withGraph(node.graph, () => widget.callback?.call(widget, value, app.canvas, node, [0, 0], event));
  } catch (error) {
    console.error(`[Comfy bridge] widget ${widget.name} callback failed`, error);
  }
  withGraph(node.graph, () => node.onWidgetChanged?.(widget.name, value, undefined, widget));
  applyVisibility(node);
}

function looseControl(node, widget) {
  const row = document.createElement("label");
  row.className = "comfy-bridge-loose lg-node-widget";
  row.dataset.widget = widget.name;
  row.__bridgeWidget = widget;
  row.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:6px;"
    + "align-items:center;font-size:11px;min-width:0";
  const draw = widgetDraw(widget);
  if (draw) {
    row.style.display = "block";
    const canvas = document.createElement("canvas");
    canvas.style.cssText = "display:block;width:100%";
    row.append(canvas);
    widget.__bridgePaint = () => {
      const width = Math.max(40, row.clientWidth || node.size[0] || 200);
      const height = Math.max(4, Number(safe(() => widget.computeSize?.(width))?.[1]) || 20);
      const scale = window.devicePixelRatio || 1;
      if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
        canvas.width = Math.round(width * scale);
        canvas.height = Math.round(height * scale);
        canvas.style.height = `${height}px`;
      }
      const context = canvas.getContext("2d");
      context.setTransform(scale, 0, 0, scale, 0, 0);
      context.clearRect(0, 0, width, height);
      safe(() => draw.call(widget, context, node, width, 0, height));
    };
    // LiteGraph sends a canvas widget pointerdown, pointermove (while pressed) and pointerup;
    // buttons and toggles drawn on the canvas usually act on pointerup.
    const forward = event => {
      const box = canvas.getBoundingClientRect();
      safe(() => widget.mouse?.(event, [event.clientX - box.left, event.clientY - box.top], node));
      // Canvas widgets often change their value object in place: save and repaint.
      node.__bridgeSaveSoon();
      safe(() => widget.__bridgePaint?.());
    };
    canvas.addEventListener("pointerdown", event => {
      safe(() => canvas.setPointerCapture(event.pointerId));
      forward(event);
    });
    canvas.addEventListener("pointermove", event => { if (event.buttons) forward(event); });
    canvas.addEventListener("pointerup", event => {
      safe(() => canvas.releasePointerCapture(event.pointerId));
      forward(event);
    });
    return row;
  }
  const name = document.createElement("span");
  name.textContent = widget.label || widget.name;
  name.style.cssText = "overflow:hidden;text-overflow:ellipsis;white-space:nowrap";
  name.title = widget.label || widget.name;
  const type = String(widget.type).toLowerCase();
  let input;
  if (type === "combo") {
    input = document.createElement("select");
    input.onchange = event => fireWidget(node, widget, input.__values?.[input.selectedIndex] ?? input.value, event);
  } else if (type === "toggle" || type === "boolean") {
    input = document.createElement("input");
    input.type = "checkbox";
    input.style.justifySelf = "end";
    input.onchange = event => fireWidget(node, widget, input.checked, event);
  } else if (["number", "slider", "int", "float"].includes(type)) {
    input = document.createElement("input");
    input.type = "number";
    const options = widget.options || {};
    if (options.min != null) input.min = options.min;
    if (options.max != null) input.max = options.max;
    const step = options.step2 ?? (options.step != null ? options.step / 10 : null);
    input.step = step ?? (type === "int" || options.precision === 0 ? 1 : "any");
    input.onchange = event => {
      const number = Number(input.value);
      if (Number.isFinite(number)) fireWidget(node, widget, number, event);
    };
  } else {
    input = document.createElement(widget.options?.multiline ? "textarea" : "input");
    input.oninput = event => fireWidget(node, widget, input.value, event);
  }
  input.style.cssText += ";min-width:0;width:100%;box-sizing:border-box;font-size:11px";
  row.append(name, input);
  widget.__bridgePaint = () => {
    if (document.activeElement === input) return;
    if (type === "combo") {
      const values = comboValues(widget, node);
      const labels = values.map(value => typeof value === "object" && value ? (value.content ?? value.name ?? JSON.stringify(value)) : String(value));
      if (input.__labels?.join("\u0000") !== labels.join("\u0000")) {
        input.replaceChildren(...labels.map(label => new Option(label, label)));
        input.__labels = labels;
        input.__values = values;
      }
      const index = values.findIndex(value => value === widget.value || String(value) === String(widget.value));
      if (index >= 0 && input.selectedIndex !== index) input.selectedIndex = index;
    } else if (input.type === "checkbox") {
      input.checked = Boolean(widget.value);
    } else {
      const text = widget.value == null ? "" : String(widget.value);
      if (input.value !== text) input.value = text;
    }
    input.disabled = Boolean(widget.disabled);
  };
  return row;
}

function syncLooseWidgets(node) {
  const container = node.__bridge.container;
  if (!container) return;
  const owned = (node.__bridge.looseRows ??= new Map());
  const present = new Set(node.widgets);
  for (const [widget, row] of owned) {
    if (!present.has(widget) || !isLoose(node, widget)) {
      row.remove();
      owned.delete(widget);
      if (widget.__wrapper === row) widget.__wrapper = null;
    }
  }
  // Buttons removed from node.widgets disappear too.
  for (const wrapper of container.querySelectorAll(":scope > div > .comfy-bridge-button")) {
    const widget = wrapper.__bridgeWidget;
    if (widget && !present.has(widget)) wrapper.parentNode.remove();
  }
  for (const widget of node.widgets) {
    if (isLoose(node, widget) && !owned.has(widget)) {
      const row = looseControl(node, widget);
      owned.set(widget, row);
      widget.__wrapper = row;
    }
  }
  // A loose widget declared before a SpaghUI field goes among the card's fields, right
  // before that field (e.g. a separator above a group of fields); the others stay in
  // the bridge panel, in node.widgets order.
  const card = container.closest(".node");
  const anchorOf = widget => {
    if (!card || !node.__bridge.fields.has(widget.name)) return null;
    const control = card.querySelector(`.node-fields [data-param="${CSS.escape(widget.name)}"]`);
    return control?.closest(".node-field") || null;
  };
  const inFields = new Map();
  for (let index = 0; index < node.widgets.length; index += 1) {
    const widget = node.widgets[index];
    if (!owned.has(widget)) continue;
    for (let next = index + 1; next < node.widgets.length; next += 1) {
      const later = node.widgets[next];
      if (owned.has(later)) continue;
      if (node.__bridge.fields.has(later.name)) {
        const anchor = anchorOf(later);
        if (anchor) {
          inFields.set(widget, anchor);
          break;
        }
        continue;
      }
      break;
    }
  }
  for (const [widget, anchor] of inFields) {
    const row = owned.get(widget);
    // Rows sharing an anchor keep their order: each goes right before the anchor.
    if (row.nextSibling !== anchor || row.parentNode !== anchor.parentNode) {
      let check = row.nextSibling;
      while (check && check !== anchor && owned.has(check.__bridgeWidget)) check = check.nextSibling;
      if (!(row.parentNode === anchor.parentNode && check === anchor)) anchor.before(row);
    }
  }
  const ordered = [];
  for (const widget of node.widgets) {
    if (inFields.has(widget)) {
      safe(() => widget.__bridgePaint?.());
      continue;
    }
    const wrapper = owned.get(widget) || widget.__wrapper;
    if (wrapper && (wrapper.parentNode === container || owned.has(widget))) ordered.push(wrapper);
    if (owned.has(widget)) safe(() => widget.__bridgePaint?.());
  }
  // Re-append only what is out of order, so focus and scroll survive.
  const current = [...container.children].filter(child => ordered.includes(child));
  if (current.length !== ordered.length || current.some((child, index) => child !== ordered[index])) {
    let anchor = null;
    for (const wrapper of ordered) {
      if (!anchor) {
        if (wrapper.parentNode !== container) container.append(wrapper);
      } else if (anchor.nextSibling !== wrapper) {
        anchor.after(wrapper);
      }
      anchor = wrapper;
    }
  }
}

function readField(node, name) {
  const pending = node.__bridge.pending;
  if (Object.hasOwn(pending, name)) return pending[name];
  const ctx = node.__bridge.ctx;
  const params = safe(() => ctx?.getParams?.()) || node.__bridge.params || ctx?.params || {};
  return params[name];
}

function writeField(node, name, value) {
  const spec = node.__bridge.fields.get(name);
  if (spec?.spec?.[1]?.bridge_wide_integer) {
    if (typeof value === "number" && !Number.isSafeInteger(value)) throw new RangeError("Wide integer requires an exact decimal string");
    const raw = String(value).trim();
    if (!/^[+-]?\d+$/.test(raw)) throw new TypeError("Expected an exact decimal integer");
    const exact = BigInt(raw);
    // The native field is a number clamped to exact JavaScript integers; only larger
    // values (set by pack scripts) travel as decimal strings.
    value = exact >= BigInt(Number.MIN_SAFE_INTEGER) && exact <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(exact) : exact.toString();
  } else if (spec?.kind === "number") {
    const number = Number(value);
    value = Number.isFinite(number) ? number : spec.default;
  } else if (spec?.kind === "boolean") {
    value = Boolean(value);
  } else if (spec?.kind === "text" && typeof value !== "string") {
    value = value == null ? "" : String(value);
  }
  node.__bridge.pending[name] = value;
  scheduleFlush(node);
}

// ------------------------------------------------------------------ focus, caret and scroll across redraws

// SpaghUI rebuilds every node card on redraw; the bridge then moves the same DOM
// into the new card. Detaching an element drops its focus, caret and scroll
// offsets, so they are recorded here and restored after each re-attachment.
function trackInteraction(node, container) {
  const state = node.__bridge;
  state.scroll = new Map();
  const remember = target => {
    if (target instanceof HTMLTextAreaElement || (target instanceof HTMLInputElement
        && /^(text|search|url|tel|password|number|email)$/.test(target.type))) {
      try {
        state.focus = { element: target, start: target.selectionStart, end: target.selectionEnd,
          direction: target.selectionDirection, top: target.scrollTop, left: target.scrollLeft };
      } catch {
        state.focus = { element: target };
      }
    } else if (target instanceof HTMLElement) {
      state.focus = { element: target };
    }
  };
  container.addEventListener("focusin", event => remember(event.target));
  for (const type of ["input", "keyup", "mouseup", "select"]) {
    container.addEventListener(type, event => {
      if (state.focus?.element === event.target) remember(event.target);
    }, true);
  }
  container.addEventListener("focusout", event => {
    const target = event.target;
    const renders = state.renders;
    // A genuine blur leaves the element in the page; a redraw detaches and re-attaches it.
    queueMicrotask(() => {
      if (state.renders === renders && target.isConnected && document.activeElement !== target && state.focus?.element === target) {
        state.focus = null;
        scheduleFlush(node, true);
      }
    });
  });
  container.addEventListener("scroll", event => {
    const target = event.target;
    if (target instanceof Element) state.scroll.set(target, [target.scrollLeft, target.scrollTop]);
  }, true);
}

function restoreInteraction(node) {
  const state = node.__bridge;
  for (const [element, [left, top]] of state.scroll ?? []) {
    if (!element.isConnected) {
      if (!state.container?.contains(element)) state.scroll.delete(element);
      continue;
    }
    if (element.scrollLeft !== left) element.scrollLeft = left;
    if (element.scrollTop !== top) element.scrollTop = top;
  }
  const focus = state.focus;
  if (!focus?.element?.isConnected || !state.container?.contains(focus.element)) return;
  const active = document.activeElement;
  if (active && active !== document.body && active !== focus.element && !state.container.contains(active)) return;
  if (active !== focus.element) {
    try { focus.element.focus({ preventScroll: true }); } catch { /* not focusable */ }
  }
  if (Number.isInteger(focus.start)) {
    try {
      focus.element.setSelectionRange(focus.start, focus.end, focus.direction || "none");
      focus.element.scrollTop = focus.top;
      focus.element.scrollLeft = focus.left;
    } catch { /* input type without selection */ }
  }
}

function typing(node) {
  const element = node.__bridge.focus?.element;
  return Boolean(element?.isConnected && document.activeElement === element
    && (element instanceof HTMLTextAreaElement || element instanceof HTMLInputElement));
}

// ------------------------------------------------------------------ persistence

const flushQueue = new Set();
let flushScheduled = false;
let typingTimer = null;

function scheduleFlush(node, now = false) {
  flushQueue.add(node);
  if (!now && typing(node)) {
    // Each native commit redraws the whole graph and adds an undo step:
    // while the user types, commit once the typing pauses.
    clearTimeout(typingTimer);
    typingTimer = setTimeout(() => {
      typingTimer = null;
      flushAll();
    }, 400);
    return;
  }
  if (flushScheduled) return;
  flushScheduled = true;
  // A microtask keeps several consecutive widget writes in one native commit
  // and never re-enters SpaghUI's synchronous redraw from inside a render.
  queueMicrotask(flushAll);
}

function stateOf(node) {
  // Values of widgets created by the pack's scripts, read when saving like ComfyUI reads them
  // when queueing (canvas widgets often change their value object in place).
  const widgetsValues = [];
  for (const widget of node.widgets || []) {
    if (widget.serialize === false || widget.options?.serialize === false) continue;
    // A SpaghUI field keeps its value in the node's params: only its place is recorded, so a
    // field change (a new seed after a run) does not rewrite the state and clear the results.
    if (widget.name && node.__bridge.fields.has(widget.name)) {
      widgetsValues.push({ __bridge_field: widget.name });
      continue;
    }
    let value;
    try { value = widget.value; } catch { continue; }
    widgetsValues.push(value === undefined ? null : value);
    if (!widget.name || widget.element || value === undefined) continue;
    node.__bridge.extra[widget.name] = value;
  }
  return JSON.stringify({ v: 1, properties: node.properties, extra: node.__bridge.extra, widgets_values: widgetsValues });
}

function flushAll() {
  flushScheduled = false;
  clearTimeout(typingTimer);
  typingTimer = null;
  const nodes = [...flushQueue];
  flushQueue.clear();
  for (const node of nodes) {
    const ctx = node.__bridge.ctx;
    if (!ctx) continue;
    const changes = { ...node.__bridge.pending };
    let state;
    try {
      state = stateOf(node);
    } catch (error) {
      console.warn("[Comfy bridge] Node properties are not serializable.", error);
      state = node.__bridge.savedState;
    }
    if (state !== node.__bridge.savedState) changes[STATE_FIELD] = state;
    if (!Object.keys(changes).length) continue;
    node.__bridge.params = { ...(node.__bridge.params || {}), ...changes };
    node.__bridge.pending = {};
    try {
      if (ctx.setParams(changes) === false) {
        retireObserved(node);
        continue;
      }
      if (Object.hasOwn(changes, STATE_FIELD)) node.__bridge.savedState = state;
    } catch (error) {
      console.warn("[Comfy bridge] Could not save node values.", error);
    }
  }
}

if (typeof window !== "undefined") window.addEventListener("pagehide", () => flushAll(), true);

setInterval(() => {
  for (const [id, graph] of graphs) {
    for (const node of [...graph.nodes.values()]) {
      if (node.__bridge.detached && !observedAlive(node)) { retireObserved(node); continue; }
      if (!node.__bridge.ctx) continue;
      if (!node.__bridge.detached) applyVisibility(node);
      try {
        if (stateOf(node) !== node.__bridge.savedState) scheduleFlush(node);
      } catch { /* not serializable */ }
    }
    if (!graph.nodes.size) {
      graphs.delete(id);
      graph.stubs.clear(); graph.links.clear();
      if (app.graph === graph) app.graph = app.rootGraph = app.canvas.graph = null;
    }
  }
}, 1500);

// ------------------------------------------------------------------ app

const graphs = new Map();
const extensions = [];
const classes = new Map();
export const frontendDiagnostics = [];
function reportFrontendError(entry) {
  if (!frontendDiagnostics.some(item => JSON.stringify(item) === JSON.stringify(entry))) {
    frontendDiagnostics.push(entry);
    if (frontendDiagnostics.length > 100) frontendDiagnostics.shift();
  }
}
let setupDone = false;
let configuring = null;

export const app = {
  extensions,
  graph: null,
  rootGraph: null,
  get nodeOutputs() { return this.graph?.nodeOutputs ?? Object.create(null); },
  set nodeOutputs(value) { if (this.graph) this.graph.nodeOutputs = value; },
  get runningNodeId() { return this.graph?.runningNodeId ?? null; },
  set runningNodeId(value) { if (this.graph) this.graph.runningNodeId = value; },
  kindToClass: new Map(),
  canvas: {
    ds: { scale: 1, offset: [0, 0] }, graph: null, canvas: typeof document !== "undefined" ? document.body : null,
    setDirty() {}, draw() {}, selectNode() {}, deselectAllNodes() {}, getCanvasWindow: () => window,
    convertEventToCanvasOffset: event => [event?.clientX ?? 0, event?.clientY ?? 0],
  },
  canvasEl: typeof document !== "undefined" ? document.body : null,
  ui: {
    settings: {
      getSettingValue: (id, fallback) => settings.get(id) ?? fallback,
      setSettingValue: (id, value) => settings.set(id, value),
      addSetting: definition => { if (!settings.has(definition.id)) settings.set(definition.id, definition.defaultValue); },
    },
    dialog: { show: html => window.alert(typeof html === "string" ? html.replace(/<[^>]*>/g, "") : String(html)), close() {} },
  },
  extensionManager: {
    dialog: {
      prompt: async ({ title, message, defaultValue }) => window.prompt(message || title || "", defaultValue ?? ""),
      confirm: async ({ title, message }) => window.confirm(message || title || ""),
      showErrorDialog: error => window.alert(String(error?.message ?? error)),
    },
    toast: { add: ({ summary, detail }) => console.info("[Comfy bridge]", summary || "", detail || "") },
    setting: { get: id => settings.get(id), set: (id, value) => settings.set(id, value) },
    workflow: { activeWorkflow: null },
    registerSidebarTab() {}, registerBottomPanelTab() {},
  },
  registerExtension(extension) {
    extensions.push(extension);
    if (setupDone) runSetup(extension);
  },
  getPreviewFormatParam() { return ""; },
  getRandParam() { return `&rand=${Math.random()}`; },
  async graphToPrompt(graph = app.graph) {
    graph?.refreshObserved();
    const output = {};
    for (const node of graph?._nodes ?? []) {
      const inputs = {};
      for (const widget of node.widgets ?? []) if (widget.name && widget.value !== undefined) inputs[widget.name] = widget.value;
      for (const [slot, input] of (node.inputs ?? []).entries()) {
        const link = node.getInputLink?.(slot);
        if (link) inputs[input.name] = [String(link.origin_id), link.origin_slot];
      }
      output[String(node.id)] = { class_type: node.comfyClass ?? node.type, inputs, _meta: { title: node.title } };
    }
    return { output, workflow: app.serializeGraph(graph) };
  },
  serializeGraph(graph = app.graph) {
    graph?.refreshObserved();
    return { nodes: (graph?._nodes ?? []).map(node => node.serialize?.() ?? { id: node.id, type: node.type }),
      links: [...(graph?.links.values?.() ?? [])], extra: {}, version: 0.4 };
  },
  async queuePrompt() { throw new Error("Queue the workflow with SpaghUI's Run button."); },
  async registerNodeDef() {},
  loadGraphData() { console.warn("[Comfy bridge] Loading ComfyUI workflows is not supported."); },
  refreshComboInNodes() {},
  clean() {},
  getNodeById(id) { return app.graph?.getNodeById(id) ?? null; },
};
const settings = new Map();
if (typeof window !== "undefined") {
  window.comfyAPI = window.comfyAPI || {};
  window.comfyAPI[ROOT] = { app, api };
}

async function runHook(extension, name, ...args) {
  if (typeof extension?.[name] !== "function") return;
  try {
    await extension[name](...args);
  } catch (error) {
    reportFrontendError({ hook: name, extension: extension.name ?? "extension", error: String(error) });
    console.error(`[Comfy bridge] ${extension.name ?? "extension"}.${name} failed`, error);
  }
}

function runHookSync(extension, name, ...args) {
  if (typeof extension?.[name] !== "function") return;
  try {
    const graph = args.find(arg => arg?.graph instanceof ComfyGraph)?.graph || app.graph;
    const result = withGraph(graph, () => extension[name](...args));
    result?.catch?.(error => console.error(`[Comfy bridge] ${extension.name ?? "extension"}.${name} failed`, error));
  } catch (error) {
    reportFrontendError({ hook: name, extension: extension.name ?? "extension", error: String(error) });
    console.error(`[Comfy bridge] ${extension.name ?? "extension"}.${name} failed`, error);
  }
}

async function runSetup(extension) {
  await runHook(extension, "init", app);
  for (const [name, nodeClass] of classes) {
    await runHook(extension, "beforeRegisterNodeDef", nodeClass, nodeClass.nodeData, app);
  }
  await runHook(extension, "registerCustomNodes", app);
  await runHook(extension, "setup", app);
}

let started = null;

export function start(objectInfo, scripts) {
  if (started) return started;
  // Route server events before extension setup begins polling. The original
  // synchronous listeners can use app.graph, but always see the originating
  // workflow rather than whichever editor was rendered last.
  api.dispatchServerEvent = (type, detail) => {
    const id = detail?.spaghui_workflow_id;
    if (id) {
      const graph = graphs.get(id);
      if (!graph) return;
      return withGraph(graph, () => api.dispatchCustomEvent(type, detail));
    }
    const nodeId = detail?.node ?? detail?.node_id;
    if (nodeId == null) return api.dispatchCustomEvent(type, detail);
    const candidates = [...graphs.values()].filter(graph => graph.nodes.has(String(nodeId)));
    if (candidates.length === 1) {
      const graph = candidates[0];
      return withGraph(graph, () => api.dispatchCustomEvent(type, {...detail, spaghui_workflow_id: graph.cacheId}));
    }
    if (candidates.length > 1) console.warn('[Comfy bridge] Dropped ambiguous unscoped event', type, nodeId);
  };
  started = (async () => {
    for (const [name, info] of Object.entries(objectInfo)) {
      const nodeClass = class extends ComfyNodeBase {};
      Object.defineProperty(nodeClass, "name", { value: name.replace(/\W/g, "_") });
      nodeClass.comfyClass = name;
      nodeClass.title = info.display_name || name;
      nodeClass.nodeData = info;
      nodeClass.type = name;
      nodeClass.category = info.category;
      classes.set(name, nodeClass);
      app.kindToClass.set(info.spaghui_kind, info);
      LiteGraph.registered_node_types[name] = nodeClass;
    }
    for (const script of scripts) {
      try {
        await import(script);
      } catch (error) {
        reportFrontendError({ script, error: String(error) });
        console.error(`[Comfy bridge] Could not load ${script}`, error);
      }
    }
    const pending = [...extensions];
    for (const extension of pending) await runHook(extension, "init", app);
    for (const extension of pending) {
      for (const [, nodeClass] of classes) await runHook(extension, "beforeRegisterNodeDef", nodeClass, nodeClass.nodeData, app);
    }
    // ComfyUI registers each server node type after beforeRegisterNodeDef. Extensions that
    // patch LiteGraph.registerNodeType (rgthree) substitute their own class at this point.
    for (const [name, nodeClass] of classes) {
      try {
        await LiteGraph.registerNodeType(name, nodeClass);
      } catch (error) {
        console.error(`[Comfy bridge] registerNodeType ${name} failed`, error);
        LiteGraph.registered_node_types[name] = nodeClass;
      }
    }
    for (const extension of pending) await runHook(extension, "registerCustomNodes", app);
    for (const extension of pending) await runHook(extension, "setup", app);
    setupDone = true;
    api.addEventListener("executed", ({ detail }) => {
      if (!detail) return;
      for (const graph of graphs.values()) {
        if (detail.spaghui_workflow_id && graph.cacheId !== detail.spaghui_workflow_id) continue;
        if (!detail.spaghui_workflow_id && graph !== app.graph) continue;
        const node = graph.nodes.get(String(detail.node));
        if (!node) continue;
        if (graph === app.graph) app.nodeOutputs[String(detail.node)] = detail.output;
        try {
          node.__bridgeCorePreview(detail.output);
        } catch (error) {
          console.error("[Comfy bridge] preview failed", error);
        }
        try {
          node.onExecuted?.(detail.output);
        } catch (error) {
          console.error("[Comfy bridge] onExecuted failed", error);
        }
        scheduleFlush(node);
      }
    });
    api.addEventListener("executing", ({ detail }) => {
      if (!detail?.spaghui_workflow_id || detail.spaghui_workflow_id === app.graph?.cacheId) app.runningNodeId = detail?.node ?? null;
    });
    for (const event of ["execution_success", "execution_error", "execution_interrupted"]) {
      api.addEventListener(event, () => { app.runningNodeId = null; });
    }
    api.startPolling();
  })();
  return started;
}

// ------------------------------------------------------------------ SpaghUI render bridge

export function hiddenFieldsFor() { return []; }

export function withGraph(graph, fn) {
  const previous = [app.graph, app.rootGraph, app.canvas.graph];
  app.graph = app.rootGraph = app.canvas.graph = graph;
  try { return fn(); }
  finally { [app.graph, app.rootGraph, app.canvas.graph] = previous; }
}

function scopedCallback(callback) {
  if (typeof callback !== 'function') throw new TypeError('Expected a callback function');
  const graph = app.graph;
  return function(...args) {
    if (graph && graphs.get(graph.cacheId) !== graph) return;
    return withGraph(graph, () => callback.apply(this,args));
  };
}
export function scopedTimeout(callback, delay, ...args) { return globalThis.setTimeout(scopedCallback(callback),delay,...args); }
export function scopedInterval(callback, delay, ...args) {
  const graph = app.graph, scoped = scopedCallback(callback);
  const id = globalThis.setInterval(function(...values) {
    if (graph && graphs.get(graph.cacheId) !== graph) return globalThis.clearInterval(id);
    return scoped.apply(this, values);
  }, delay, ...args);
  return id;
}
export function scopedMicrotask(callback) { return globalThis.queueMicrotask(scopedCallback(callback)); }
export function scopedAnimationFrame(callback) { return globalThis.requestAnimationFrame(scopedCallback(callback)); }

function graphFor(cacheId) {
  if (!graphs.has(cacheId)) graphs.set(cacheId, new ComfyGraph(cacheId));
  return graphs.get(cacheId);
}

function loadedFromWorkflow(node, ctx) {
  const params = ctx.params || {};
  for (const [name, field] of node.__bridge.fields) {
    if (!Object.hasOwn(params, name) || params[name] === undefined) continue;
    const value = params[name];
    if (field.kind === "number" ? Number(value) !== Number(field.default ?? 0)
      : field.kind === "boolean" ? Boolean(value) !== Boolean(field.default)
        : String(value ?? "") !== String(field.default ?? "")) return true;
  }
  return false;
}

function fieldSpecs(info) {
  const map = new Map();
  for (const section of ["required", "optional"]) {
    for (const [name, raw] of Object.entries(info.input?.[section] ?? {})) {
      const spec = comboSpec(raw);
      const kind = widgetType(spec);
      const forced = spec?.[1]?.forceInput || spec?.[1]?.defaultInput;
      if (kind && !forced) {
        map.set(name, {
          kind: kind === "number" ? "number" : kind === "toggle" ? "boolean" : kind === "combo" ? "select" : "text",
          widget: kind, spec, default: spec?.[1]?.socketless && typeof spec[1].default === "object" ? JSON.stringify(spec[1].default) : (spec?.[1]?.default ?? (Array.isArray(spec[0]) ? spec[0][0] : undefined)),
        });
        const control = info.spaghui_seed_controls?.[name];
        if (control) {
          // ComfyUI's linked "control_after_generate" combo; SpaghUI advances it at queue time.
          const modes = ["fixed", "increment", "decrement", "randomize"];
          const initial = modes.includes(spec?.[1]?.control_after_generate) ? spec[1].control_after_generate : "randomize";
          map.set(control, { kind: "select", widget: "combo", spec: [modes, { default: initial }], default: initial });
        }
      }
    }
  }
  return map;
}

function createNode(graph, ctx, info) {
  const registered = LiteGraph.registered_node_types[info.name];
  const nodeClass = typeof registered === "function" ? registered : classes.get(info.name);
  const node = new nodeClass(info.display_name);
  node.id = ctx.nodeId;
  node.graph = graph;
  node.__bridge.ctx = ctx;
  node.__bridge.kind = ctx.type;
  node.__bridge.params = structuredClone(ctx.params);
  node.__bridge.fields = fieldSpecs(info);
  node.__bridge.dynamicCombos = info.spaghui_dynamic_combos || {};
  node.__bridge.dynamicSlots = info.spaghui_dynamic_slots || {};
  node.__bridge.widgetPorts = new Set(info.spaghui_widget_ports || []);
  for (const [name, field] of node.__bridge.fields) {
    const options = field.spec[1] || {};
    const widget = makeWidget(node, {
      type: field.widget, name, value: undefined, callback: undefined,
      options: { ...options, values: Array.isArray(field.spec[0]) ? field.spec[0] : undefined,
        precision: field.spec[0] === "INT" ? 0 : options.round ? undefined : 2 },
    });
    node.widgets.push(widget);
  }
  for (const section of ["required", "optional"]) {
    for (const [name, spec] of Object.entries(info.input?.[section] ?? {})) {
      if (node.__bridge.fields.has(name)) continue;
      node.inputs.push({ name, type: Array.isArray(spec[0]) ? "COMBO" : spec[0], link: null, label: spec?.[1]?.display_name ?? name,
        shape: section === "optional" ? 7 : undefined });
    }
  }
  (info.output ?? []).forEach((type, index) => {
    node.outputs.push({ name: info.output_name?.[index] ?? type, type, links: [], __key: info.spaghui_outputs?.[index],
      is_list: Boolean(info.output_is_list?.[index]) });
  });
  // Native output key of each declared output name, for outputs a script removes and re-adds.
  node.__bridge.outputKeys = new Map((info.output ?? []).map((type, index) =>
    [info.output_name?.[index] ?? type, info.spaghui_outputs?.[index]]));
  graph.nodes.set(String(node.id), node);
  graph.stubs.delete(String(node.id));
  node.__bridgeSyncLinks();
  const raw = ctx.params?.[STATE_FIELD];
  let saved = null;
  try {
    saved = raw ? JSON.parse(raw) : null;
  } catch {
    saved = null;
  }
  node.__bridge.savedState = raw || "";
  // LiteGraph order: constructor -> onNodeCreated -> (load) configure/onConfigure -> loadedGraphNode.
  try {
    node.onNodeCreated?.();
  } catch (error) {
    console.error("[Comfy bridge] onNodeCreated failed", error);
  }
  for (const extension of extensions) runHookSync(extension, "nodeCreated", node, app);
  // A node whose values differ from its defaults comes from a workflow (opened file, older
  // save without bridge state): ComfyUI runs the configure/loadedGraphNode hooks for it.
  if (saved || loadedFromWorkflow(node, ctx)) {
    saved ||= {};
    Object.assign(node.properties, saved.properties || {});
    for (const [name, value] of Object.entries(saved.extra || {})) {
      const widget = node.widgets.find(item => item.name === name);
      node.__bridge.extra[name] = value;
      if (widget && !node.__bridge.fields.has(name)) {
        try { widget.value = value; } catch { /* read-only DOM widget */ }
      }
    }
    beginConfigure();
    try {
      if (Array.isArray(saved.widgets_values) && node.configure !== ComfyNodeBase.prototype.configure) {
        // The pack rebuilds its own widgets from widgets_values (rgthree's Power Lora Loader rows).
        const widgetsValues = saved.widgets_values.map(value => value && typeof value === "object" && "__bridge_field" in value
          ? readField(node, value.__bridge_field) : value);
        node.configure({ ...node.serialize(), properties: saved.properties || {}, widgets_values: widgetsValues });
      } else {
        node.onConfigure?.(node.serialize());
      }
    } catch (error) {
      console.error("[Comfy bridge] onConfigure failed", error);
    }
    for (const extension of extensions) runHookSync(extension, "loadedGraphNode", node, app);
  }
  scheduleFlush(node);
  return node;
}

function beginConfigure() {
  if (configuring) return;
  configuring = true;
  for (const extension of extensions) runHookSync(extension, "beforeConfigureGraph", null, app);
  queueMicrotask(() => {
    setTimeout(() => {
      configuring = null;
      for (const extension of extensions) runHookSync(extension, "afterConfigureGraph", null, app);
    }, 0);
  });
}

function syncFromParams(node, ctx) {
  const before = node.__bridge.params || {};
  const now = ctx.params || {};
  node.__bridge.params = structuredClone(now);
  for (const widget of node.widgets) {
    if (!node.__bridge.fields.has(widget.name) || Object.hasOwn(node.__bridge.pending, widget.name)) continue;
    if (JSON.stringify(before[widget.name]) !== JSON.stringify(now[widget.name])) {
      try {
        withGraph(node.graph, () => widget.callback?.call(widget, now[widget.name], app.canvas, node, [0, 0], null));
      } catch (error) {
        console.error("[Comfy bridge] widget callback failed", error);
      }
    }
  }
}

// A SpaghUI field edit updates the node's params without always redrawing it, so the pack's
// widget callbacks (live previews such as the Extender's resolution) would only run at the
// next redraw. Listen on the card and run them as soon as a field changes.
const WATCHED_CARDS = new WeakMap();
function watchNativeFields(node, card) {
  if (!card) return;
  WATCHED_CARDS.set(card, node);
  if (card.dataset.comfyBridgeFields) return;
  card.dataset.comfyBridgeFields = "1";
  const sync = event => {
    if (!event.target?.closest?.("[data-param]")) return;
    queueMicrotask(() => {
      const owner = WATCHED_CARDS.get(card);
      const ctx = owner?.__bridge.ctx;
      if (!ctx?.getParams || owner.__bridge.detached) return;
      syncFromParams(owner, { params: safe(() => ctx.getParams()) || ctx.params });
    });
  };
  card.addEventListener("input", sync);
  card.addEventListener("change", sync);
}

function syncConnections(node) {
  const before = { ...node.__bridge.connected };
  for (const name of node.__bridge.widgetPorts || []) {
    if (!node.inputs.some(input => input.name === name) && safe(() => node.__bridge.ctx.isConnected(name))) {
      const field = node.__bridge.fields.get(name);
      if (field) node.inputs.push({ name, type: Array.isArray(field.spec[0]) ? "COMBO" : field.spec[0], link: null, widget: {name}, shape: 7 });
    }
  }
  const oldLinks = new Map(node.inputs.map(input => [input.name, node.graph?.links.get(input.link)]));
  node.__bridgeSyncLinks();
  const call = (slot, connected, link, input) => {
    try { withGraph(node.graph, () => node.onConnectionsChange?.(LiteGraph.INPUT, slot, connected, link, input)); }
    catch (error) { console.error("[Comfy bridge] onConnectionsChange failed", error); }
  };
  node.inputs.forEach((input, slot) => {
    const connected = input.link != null;
    node.__bridge.connected[input.name] = connected;
    const old = oldLinks.get(input.name);
    const current = node.getInputLink(slot);
    const rewired = old && current && (String(old.origin_id) !== String(current.origin_id) || old.origin_port !== current.origin_port);
    if (before[input.name] !== undefined && before[input.name] !== connected) {
      call(slot, connected, connected ? current : old, input);
    } else if (rewired) {
      call(slot, false, old, input);
      call(slot, true, current, input);
    }
  });
}

export function hiddenNames(node) {
  const hidden = new Set(node.widgets.filter(widget => node.__bridge.fields.has(widget.name) && (widget.hidden
    || widget.type === "hidden" || String(widget.type).startsWith("converted-widget")
    || (typeof widget.computeSize === "function" && safe(() => widget.computeSize(node.size[0]))?.[1] < 0)))
    .map(widget => widget.name));
  for (const [group, options] of Object.entries(node.__bridge.dynamicCombos || {})) {
    const selected = readField(node, group);
    const active = new Set(options[selected] || []);
    for (const name of Object.values(options).flat()) if (!active.has(name)) hidden.add(name);
  }
  for (const [slot, members] of Object.entries(node.__bridge.dynamicSlots || {})) {
    if (!safe(() => node.__bridge.ctx?.isConnected(slot))) for (const member of members) hidden.add(member);
  }
  return hidden;
}

export function applyVisibility(node) {
  const card = node.__bridge.container?.closest(".node");
  if (!card) return;
  applyOutputVisibility(node, card);
  const hidden = hiddenNames(node);
  // Attribute only our own changes so native visibility is never overwritten.
  for (const control of card.querySelectorAll(".node-fields [data-param], .port-row.in [data-port]")) {
    const row = control.closest(".node-field, .port-row.in");
    const name = control.dataset.param ?? control.dataset.port;
    if (!row || !name) continue;
    const hide = hidden.has(name) && !safe(() => node.__bridge.ctx?.isConnected(name));
    if (hide && !row.hasAttribute("data-comfy-bridge-hidden")) {
      row.setAttribute("data-comfy-bridge-hidden", "");
      row.style.setProperty("display", "none", "important");
      redrawHostWires();
    } else if (!hide && row.hasAttribute("data-comfy-bridge-hidden")) {
      row.removeAttribute("data-comfy-bridge-hidden");
      row.style.removeProperty("display");
      redrawHostWires();
    }
  }
}

// A pack sizes its DOM widget for ComfyUI's layout (fonts, node width). In SpaghUI the content
// can need more room (wrapped button rows): when the pack's own root clips its content, the
// row grows to fit it. A stylesheet rule wins over the pack's inline sizes, which it rewrites.
let fitStyle = null;
function ensureFitStyle() {
  if (fitStyle || typeof document === "undefined") return;
  fitStyle = document.createElement("style");
  fitStyle.textContent = ".comfy-bridge-dom-widget[data-bridge-fit]{min-height:var(--bridge-fit-min)!important}";
  document.head.append(fitStyle);
}

function fitDomWidget(widget) {
  const element = widget.element;
  const wrapper = widget.__wrapper;
  if (!element?.isConnected || !wrapper?.isConnected) return;
  const before = wrapper.getAttribute("data-bridge-fit");
  wrapper.removeAttribute("data-bridge-fit");
  const over = element.scrollHeight - element.clientHeight;
  if (over > 1 && getComputedStyle(element).overflowY !== "visible") {
    ensureFitStyle();
    const wanted = `${Math.ceil(wrapper.offsetHeight + over)}px`;
    wrapper.style.setProperty("--bridge-fit-min", wanted);
    wrapper.setAttribute("data-bridge-fit", "");
    if (before === null || wrapper.dataset.bridgeFitLast !== wanted) redrawHostWires();
    wrapper.dataset.bridgeFitLast = wanted;
  } else if (before !== null) {
    delete wrapper.dataset.bridgeFitLast;
    redrawHostWires();
  }
}

function watchDomWidgetFit(widget) {
  if (typeof ResizeObserver === "undefined" || typeof MutationObserver === "undefined") return;
  let queued = false;
  const schedule = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; fitDomWidget(widget); });
  };
  const resize = new ResizeObserver(schedule);
  resize.observe(widget.element);
  const mutation = new MutationObserver(schedule);
  mutation.observe(widget.element, { childList: true, subtree: true, characterData: true });
  const previous = widget.onRemove;
  widget.onRemove = () => { resize.disconnect(); mutation.disconnect(); previous?.(); };
  widget.__bridgeFit = schedule;
}

// SpaghUI draws wires from pin positions when it renders. Rows that a pack's script hides or
// shows afterwards move the pins, so ask the editor to draw its wires again (once per frame).
let wiresQueued = false;
function redrawHostWires() {
  if (wiresQueued || typeof globalThis.drawWires !== "function") return;
  wiresQueued = true;
  // A microtask: the wires follow the pins before the browser paints, so they never jump.
  queueMicrotask(() => {
    wiresQueued = false;
    safe(() => globalThis.drawWires());
  });
}

// Scripts that grow output sockets (WAS) remove the unused ones from node.outputs; SpaghUI
// declares them all, so hide the rows of removed outputs that nothing is connected to.
function applyOutputVisibility(node, card) {
  const keys = node.__bridge.outputKeys;
  if (!keys?.size) return;
  const present = new Set(node.outputs.map(output => output.__key ?? keys.get(output.name)).filter(Boolean));
  for (const pin of card.querySelectorAll('.port-row.out [data-direction="out"]')) {
    const row = pin.closest(".port-row.out");
    const key = pin.dataset.port;
    if (!row || !key || pin.dataset.node !== String(node.__bridge.ctx?.nodeId ?? "").split("/").at(-1)) continue;
    const hide = !present.has(key) && !pin.classList.contains("connected");
    if (hide && !row.hasAttribute("data-comfy-bridge-hidden")) {
      row.setAttribute("data-comfy-bridge-hidden", "");
      row.style.setProperty("display", "none", "important");
      redrawHostWires();
    } else if (!hide && row.hasAttribute("data-comfy-bridge-hidden")) {
      row.removeAttribute("data-comfy-bridge-hidden");
      row.style.removeProperty("display");
      redrawHostWires();
    }
  }
}

// The host renders and resizes its own card. Observe it rather than deriving
// a new native size from the DOM widget (which creates a resize feedback loop).
function observeGeometry(node, panel) {
  let observer = null;
  let stopped = false;
  let last = null;
  let frame = null;
  const sync = () => {
    if (stopped || !panel.isConnected) return;
    const card = panel.closest(".node");
    if (!card) return;
    if (card.style.width && node.__bridge.hintedCard === card) {
      card.style.minWidth = "";
      node.__bridge.hintedCard = null;
    }
    const width = card.offsetWidth;
    const height = card.offsetHeight;
    if (!width || !height || (last && last[0] === width && last[1] === height)) return;
    // The card changed size after SpaghUI drew it (pack DOM loaded late): the pins moved.
    if (last) redrawHostWires();
    last = [width, height];
    node.size = [...last];
    // Do not call setSize: the dimensions have already been applied by SpaghUI.
    safe(() => withGraph(node.graph, () => node.onResize?.([...last])));
    for (const widget of node.__bridge.domWidgets) {
      if (!node.widgets.includes(widget)) continue;
      safe(() => withGraph(node.graph, () => widget.options?.afterResize?.(node)));
    }
  };
  const attach = () => {
    frame = null;
    if (stopped || !panel.isConnected) return;
    const card = panel.closest(".node");
    if (!card) return;
    node.__bridgeApplyWidth();
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(sync);
      observer.observe(card);
    }
    sync();
  };
  frame = requestAnimationFrame(attach);
  return () => {
    stopped = true;
    if (frame !== null) cancelAnimationFrame(frame);
    observer?.disconnect();
  };
}

export function render(panel, ctx, info) {
  const graph = graphFor(ctx.cacheId);
  app.graph = graph;
  app.rootGraph = graph;
  app.canvas.graph = graph;
  let node = graph.nodes.get(String(ctx.nodeId));
  if (node && (node.__bridge.kind !== ctx.type || (node.__bridge.detached && !observedAlive(node)))) {
    retireObserved(node);
    node = null;
  }
  if (!node) {
    node = createNode(graph, ctx, info);
  } else {
    node.__bridge.ctx = ctx;
    syncFromParams(node, ctx);
  }
  node.__bridge.ctx = ctx;
  node.__bridge.detached = false;
  syncConnections(node);
  if (ctx.getGraphSnapshot) graph.refreshObserved();
  const container = node.__bridgeContainer();
  node.__bridge.renders = (node.__bridge.renders || 0) + 1;
  container.dataset.nodeId = String(node.id);
  // Fill the native extension region when the user explicitly resizes the
  // host card. Intrinsic widget minimums remain the responsibility of the pack.
  Object.assign(panel.style, { display: "flex", flexDirection: "column", flex: "1 1 auto", minHeight: "0" });
  if (frontendDiagnostics.length) {
    const warning = document.createElement('details');
    warning.className = 'comfy-bridge-diagnostics';
    const heading = document.createElement('summary');
    heading.textContent = `Comfy bridge: ${frontendDiagnostics.length} frontend error(s)`;
    const detail = document.createElement('pre');
    detail.style.whiteSpace = 'pre-wrap';
    detail.textContent = frontendDiagnostics.map(entry => `${entry.script || entry.extension + '.' + entry.hook}: ${entry.error}`).join('\n');
    warning.append(heading, detail); panel.append(warning);
  }
  panel.append(container);
  const stopGeometry = observeGeometry(node, panel);
  watchLoose(node);
  ctx.onDispose(() => {
    stopGeometry();
    if (container.parentNode === panel) {
      node.__bridge.detached = true;
      container.remove();
    }
  });
  // SpaghUI appends the panel to its card right after render(); restore then. Rows the pack
  // hides are hidden in the same task, before the browser paints the card and its wires.
  queueMicrotask(() => {
    restoreInteraction(node);
    if (container.parentNode === panel) {
      applyVisibility(node);
      watchNativeFields(node, panel.closest(".node"));
    }
  });
  requestAnimationFrame(() => {
    if (container.parentNode === panel) {
      restoreInteraction(node);
      applyVisibility(node);
      node.__bridgeApplyWidth();
      if (LOOSE_NODES.has(node)) syncLooseWidgets(node);
    }
  });
  return node;
}

LiteGraph.LGraphNode = ComfyNodeBase;
LiteGraph.LGraph = ComfyGraph;
export { ComfyNodeBase as LGraphNode, ComfyGraph as LGraph, LGraphCanvas, LGraphGroup, LLink, ROOT };
// Methods the facade canvas lacks fall back to LGraphCanvas (no-ops an extension may wrap).
Object.setPrototypeOf(app.canvas, LGraphCanvas.prototype);
export default app;
