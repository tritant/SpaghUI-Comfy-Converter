// ComfyUI `api` facade for one converted pack, served at /comfy-bridge/<pack>/__web/scripts/api.js.
// Routes registered by the pack's Python code live below /comfy-bridge/<pack>; server
// events (PromptServer.send_sync) are read from a bounded HTTP event log.

import { bridgeFetch } from "./transfer.js";

const ROOT = new URL("../../", import.meta.url).pathname.replace(/\/$/, "");
const STANDARD = new Set(["GET", "HEAD", "POST"]);

function bodyIsEmpty(body) {
  return body === undefined || body === null || body === "";
}

class ComfyApi extends EventTarget {
  constructor() {
    super();
    this.api_host = location.host;
    this.api_base = ROOT;
    this.initialClientId = null;
    this.clientId = sessionStorage.getItem("clientId") || `spaghui-${Math.random().toString(36).slice(2)}`;
    this.user = "";
    this.socket = null;
    this._sequence = -1;
    this._session = null;
    this._polling = false;
    this._registered = new Set();
    this.dispatchServerEvent = (type, detail) => this.dispatchCustomEvent(type, detail);
  }

  apiURL(route) {
    return `${ROOT}/api${route.startsWith("/") ? route : `/${route}`}`;
  }

  fileURL(route) {
    return `${ROOT}${route.startsWith("/") ? route : `/${route}`}`;
  }

  internalURL(route) {
    return `${ROOT}/internal${route.startsWith("/") ? route : `/${route}`}`;
  }

  async fetchApi(route, options = {}) {
    return bridgeFetch(this.apiURL(route), prepareRequest(options));
  }

  addEventListener(type, callback, options) {
    super.addEventListener(type, callback, options);
    this._registered.add(type);
    this.startPolling();
  }

  dispatchCustomEvent(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail: detail ?? null }));
  }

  startPolling() {
    if (this._polling) return;
    this._polling = true;
    if (!this._pollTask) this._pollTask = this._poll().finally(() => {
      this._pollTask = null;
      if (this._polling) { this._polling = false; this.startPolling(); }
    });
  }

  stopPolling() { this._polling = false; }

  async _poll() {
    // Short polls, not long polls: a browser opens at most 6 connections per host, and one
    // long poll held by each converted pack on the page (plus SpaghUI's own) used them all,
    // leaving the packs' other requests queued for seconds. Each poll answers at once; the
    // pause grows while nothing happens and shrinks as soon as events arrive.
    let delay = 0;
    let quiet = 0;
    while (this._polling) {
      try {
        const response = await fetch(`${ROOT}/__bridge/events?after=${this._sequence}&timeout=0`,
          { cache: "no-store" });
        if (!this._polling) return;
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        if (this._session !== data.session) {
          // Server restarted: do not replay an older log; start from its current end.
          const first = this._session === null;
          this._session = data.session;
          this._sequence = data.sequence;
          if (!first) this.dispatchCustomEvent("reconnected", null);
          continue;
        }
        if (data.lost) this.dispatchCustomEvent("spaghui_bridge_events_lost", { after: this._sequence });
        for (const event of data.events) {
          this._sequence = Math.max(this._sequence, event.seq);
          try {
            this.dispatchServerEvent(event.type, event.detail);
          } catch (error) {
            console.error(`[Comfy bridge] listener for ${event.type} failed`, error);
          }
        }
        this._sequence = Math.max(this._sequence, data.sequence);
        delay = 0;
        quiet = data.events.length ? 0 : Math.min(quiet + 1, 6);
        const pause = typeof document !== "undefined" && document.hidden ? 5000 : quiet ? 250 * quiet + 250 : 150;
        await new Promise(resolve => setTimeout(resolve, pause));
      } catch (error) {
        delay = Math.min(5000, delay ? delay * 2 : 500);
        await new Promise(resolve => setTimeout(resolve, delay));
      }
    }
  }

  async getNodeDefs() {
    const response = await fetch(`${ROOT}/__bridge/object_info`, { cache: "no-store" });
    return response.json();
  }

  async getExtensions() {
    return [];
  }

  async getEmbeddings() {
    return [];
  }

  async getSettings() {
    return {};
  }

  async getSetting() {
    return undefined;
  }

  async storeSetting() {
    return undefined;
  }

  async queuePrompt() {
    throw new Error("Queue the workflow with SpaghUI's Run button.");
  }

  async interrupt() {
    try {
      const response = await fetch("/api/runs/current", { cache: "no-store" });
      const run = await response.json();
      if (run?.id) {
        await fetch(`/api/runs/${run.id}/stop`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
        });
      }
    } catch (error) {
      console.warn("[Comfy bridge] interrupt failed", error);
    }
  }

  async getQueue() {
    return { Running: [], Pending: [] };
  }

  async getHistory() {
    return { History: [] };
  }

  async getSystemStats() {
    return { system: { os: navigator.platform, comfyui_version: "spaghui-bridge" }, devices: [] };
  }
}

export function prepareRequest(options = {}) {
  const prepared = { ...options };
  const headers = new Headers(options.headers || {});
  let method = String(options.method || "GET").toUpperCase();
  if (!STANDARD.has(method)) {
    headers.set("X-HTTP-Method-Override", method);
    method = "POST";
  }
  if (method === "POST" && bodyIsEmpty(options.body)) {
    // SpaghUI's native server requires a non-empty POST body.
    prepared.body = "{}";
    headers.set("X-Comfy-Empty-Body", "1");
    if (!headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  }
  prepared.method = method;
  prepared.headers = headers;
  return prepared;
}

export const api = new ComfyApi();
if (typeof window !== 'undefined') {
  window.addEventListener('pagehide', () => api.stopPolling());
  window.addEventListener('pageshow', () => { if (api._registered.size) api.startPolling(); });
}
export { ComfyApi };
export default api;
