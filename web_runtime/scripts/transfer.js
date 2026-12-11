// A pack-private fetch facade. Only large FormData POSTs to this pack are
// intercepted; all ordinary HTTP calls remain browser fetch calls.
const ROOT = new URL('../../', import.meta.url).pathname.replace(/\/$/, '');
const nativeFetch = globalThis.fetch.bind(globalThis);
const LIMIT = 32 * 1024 * 1024;
const STANDARD = new Set(['GET','HEAD','POST']);
const routeMaps = await (async () => {
  try {
    const response = await nativeFetch(ROOT + '/__bridge/routes', {cache:'no-store'});
    if (!response.ok) return [];
    const {pack=[],builtin=[]} = await response.json();
    return [...pack,...builtin].flatMap(pattern => {
      try { return [new RegExp(`^(?:${pattern})$`)]; } catch { return []; }
    });
  } catch { return []; }
})();
function resolveURL(input) {
  const raw = input instanceof Request ? input.url : input;
  let url;
  try { url = new URL(raw, location.href); } catch { return null; }
  if (url.origin !== location.origin) return null;
  if (url.pathname.startsWith(ROOT+'/')) return url;
  if (url.pathname.startsWith('/comfy-bridge/')) return null;
  const paths = [url.pathname];
  if (url.pathname.startsWith('/api/')) paths.push(url.pathname.slice(4));
  const match = paths.find(path => routeMaps.some(pattern => pattern.test(path)));
  return match ? new URL(ROOT + match + url.search + url.hash, location.href) : null;
}
// SpaghUI only dispatches GET/POST, and refuses an empty POST body: an overridden
// DELETE/PUT/PATCH without body is sent with an empty JSON object.
export class BridgeXMLHttpRequest extends (globalThis.XMLHttpRequest ?? class {}) {
  open(method, input, ...args) {
    const url = resolveURL(input);
    const verb = String(method).toUpperCase();
    const override = url && !STANDARD.has(verb);
    this.__bridgeOverride = Boolean(override);
    super.open(override ? 'POST' : method, url?.href ?? input, ...args);
    if (override) this.setRequestHeader('X-HTTP-Method-Override', verb);
  }
  send(body) {
    if (this.__bridgeOverride && (body === undefined || body === null || body === '')) {
      this.setRequestHeader('Content-Type', 'application/json');
      return super.send('{}');
    }
    return super.send(body);
  }
}

function overrideInit(init, verb) {
  const headers = new Headers(init?.headers);
  headers.set('X-HTTP-Method-Override', verb);
  let body = init?.body;
  if (body === undefined || body === null || body === '') {
    body = '{}';
    if (!headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
  }
  return {...init, method:'POST', headers, body};
}

async function check(response) {
  if (!response.ok) throw new Error(`Large upload: HTTP ${response.status}: ${(await response.text()).slice(0, 1000)}`);
  return response.json();
}

export async function bridgeFetch(input, init) {
  const resolved = resolveURL(input);
  if (resolved) {
    // Avoid global fetch overrides. Requests retain headers/body even when rewritten.
    if (input instanceof Request) {
      if (resolved.href === input.url && STANDARD.has(String(init?.method || input.method).toUpperCase())) return nativeFetch(input, init);
      const original = new Request(input, init);
      const headers = new Headers(original.headers);
      const verb = original.method.toUpperCase();
      const method = STANDARD.has(verb) ? verb : 'POST';
      if (method !== verb) headers.set('X-HTTP-Method-Override', verb);
      let body = method === 'GET' || method === 'HEAD' ? undefined : await original.blob();
      if (method !== verb && !body?.size) {
        body = '{}';
        if (!headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
      }
      return nativeFetch(resolved.href, {method, headers, body, signal: original.signal, credentials: original.credentials});
    }
    input = resolved.href;
    const verb = String(init?.method || 'GET').toUpperCase();
    if (!STANDARD.has(verb)) init = overrideInit(init, verb);
  }
  if (!(init?.body instanceof FormData) || String(init.method || 'GET').toUpperCase() !== 'POST')
    return nativeFetch(input, init);
  const url = new URL(input instanceof Request ? input.url : input, location.href);
  if (url.origin !== location.origin || !url.pathname.startsWith(ROOT + '/')) return nativeFetch(input, init);
  const entries = Array.from(init.body.entries());
  const total = entries.reduce((sum, [, value]) => sum + (typeof value === 'string' ? new Blob([value]).size : value.size), 0);
  if (total <= LIMIT) return nativeFetch(input, init);
  const path = ROOT + '/__bridge/transfer/';
  const post = (action, data, signal = init.signal) => nativeFetch(path + action, {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data), signal,
  });
  const parts = entries.map(([name, value]) => typeof value === 'string' ? {name, value} :
    {name, filename:value.name, size:value.size, contentType:value.type});
  const {token, chunkSize} = await check(await post('start', {path:url.pathname + url.search, parts}));
  let done = false;
  try {
    for (let part=0; part<entries.length; part++) {
      const value = entries[part][1];
      if (typeof value === 'string') continue;
      for (let offset=0; offset<value.size;) {
        const end = Math.min(value.size, offset + chunkSize);
        const query = new URLSearchParams({token, part, offset});
        const reply = await check(await nativeFetch(path + 'chunk?' + query, {
          method:'POST', headers:{'Content-Type':'application/octet-stream'}, body:value.slice(offset,end), signal:init.signal,
        }));
        if (reply.offset !== end) throw new Error('Large upload offset mismatch.');
        offset = end;
      }
    }
    const response = await post('finish', {token});
    done = true;
    return response;
  } finally {
    if (!done) await post('cancel', {token}, null).catch(()=>{});
  }
}
