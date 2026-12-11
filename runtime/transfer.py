"""Large multipart transfers using bounded native requests and private disk staging.

The original route still receives its multipart reader; only the transport is
changed. No host HTTP server, monkey patch, or source Python rewriting.
"""
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace
from urllib.parse import urlsplit, parse_qsl
from .shims.aiohttp import web

MAX_TOTAL = 32 * 1024**3
MAX_CHUNK = 8 * 1024**2
TTL = 3600


class Uploads:
    def __init__(self, routes, root):
        self.routes = routes
        self.root = Path(root) / 'transfer'
        self.sessions = {}
        self.lock = threading.RLock()
        self.finishing = 0
        self.timer = None
        if not self.root.parent.is_symlink() and not getattr(self.root.parent, "is_junction", lambda: False)() and self.root.is_dir() and not self.root.is_symlink() and not getattr(self.root, 'is_junction', lambda: False)():
            for path in self.root.glob('multipart-*'):
                if path.is_dir() and not path.is_symlink() and not getattr(path, 'is_junction', lambda: False)():
                    shutil.rmtree(path, ignore_errors=True)
        routes.add('POST', '/__bridge/transfer/start', self.start)
        routes.add('POST', '/__bridge/transfer/chunk', self.chunk)
        routes.add('POST', '/__bridge/transfer/finish', self.finish)
        routes.add('POST', '/__bridge/transfer/cancel', self.cancel)

    def _remove(self, token):
        session = self.sessions.pop(token, None)
        if session:
            shutil.rmtree(session['directory'], ignore_errors=True)

    def _sweep(self):
        now = time.monotonic()
        for token, session in list(self.sessions.items()):
            if now - session['touched'] > TTL:
                self._remove(token)

    def _arm_cleanup(self):
        if self.timer is None and self.sessions:
            self.timer = threading.Timer(min(TTL, 60), self._cleanup_tick)
            self.timer.daemon = True
            self.timer.start()

    def _cleanup_tick(self):
        with self.lock:
            self.timer = None
            self._sweep()
            self._arm_cleanup()

    async def start(self, request):
        payload = await request.json()
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(text='Invalid upload manifest.')
        parsed = urlsplit(str(payload.get('path', '')))
        path = parsed.path
        if parsed.scheme or parsed.netloc or not path.startswith(self.routes.prefix + '/'):
            raise web.HTTPBadRequest(text='Upload must target this converted pack.')
        inner = path[len(self.routes.prefix):]
        if inner.startswith('/api/'):
            candidates = [inner, inner[4:]]
        else:
            candidates = [inner]
        found = None
        for candidate in candidates:
            if candidate.startswith(('/__bridge/', '/__web/')):
                continue
            handler, info = self.routes._find('POST', candidate)
            if callable(handler):
                found = (handler, info, candidate)
                break
        if found is None:
            raise web.HTTPBadRequest(text='Unknown multipart POST route.')
        parts = payload.get('parts')
        if not isinstance(parts, list) or not 1 <= len(parts) <= 128:
            raise web.HTTPBadRequest(text='Invalid multipart parts.')
        entries = []
        total = 0
        for part in parts:
            if not isinstance(part, dict) or not isinstance(part.get('name'), str) or not 1 <= len(part['name']) <= 256:
                raise web.HTTPBadRequest(text='Invalid multipart field name.')
            if 'filename' in part:
                filename, size = part['filename'], part.get('size')
                if (not isinstance(filename, str) or len(filename) > 1024 or '/' in filename or '\\' in filename
                        or any(ord(c) < 32 for c in filename) or type(size) is not int or size < 0):
                    raise web.HTTPBadRequest(text='Invalid multipart file.')
                total += size
                content_type = str(part.get('contentType') or 'application/octet-stream')
                if len(content_type) > 256 or any(ord(c)<32 for c in content_type):
                    raise web.HTTPBadRequest(text='Invalid content type.')
                entries.append({'name':part['name'], 'filename':filename, 'size':size, 'offset':0, 'content_type':content_type})
            else:
                value = part.get('value')
                if not isinstance(value, str) or len(value.encode('utf-8')) > 1024**2:
                    raise web.HTTPBadRequest(text='Invalid multipart text field.')
                entries.append({'name':part['name'], 'value':value})
        if total > MAX_TOTAL:
            raise web.HTTPRequestEntityTooLarge(text='Multipart upload exceeds 32 GiB.')
        with self.lock:
            self._sweep()
            if len(self.sessions) + self.finishing >= 4:
                raise web.HTTPServiceUnavailable(text='Too many large uploads.')
            if any(path.is_symlink() or getattr(path, 'is_junction', lambda: False)() for path in (self.root.parent, self.root)):
                raise web.HTTPBadRequest(text='Unsafe transfer directory.')
            self.root.mkdir(parents=True, exist_ok=True)
            reserved = sum(p['size'] - p['offset'] for s in self.sessions.values() for p in s['parts'] if 'size' in p)
            if total + reserved > shutil.disk_usage(self.root).free:
                raise web.HTTPBadRequest(text='Insufficient disk space for upload.')
            directory = Path(tempfile.mkdtemp(prefix='multipart-', dir=self.root))
            token = uuid.uuid4().hex
            try:
                for index, entry in enumerate(entries):
                    if 'filename' in entry:
                        entry['path'] = directory / str(index)
                        entry['path'].touch()
                self.sessions[token] = {'directory':directory, 'parts':entries, 'route':found,
                                        'query':parse_qsl(parsed.query, keep_blank_values=True), 'touched':time.monotonic()}
                self._arm_cleanup()
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
        return web.json_response({'token':token, 'chunkSize':MAX_CHUNK})

    async def chunk(self, request):
        body = await request.read()
        token = str(request.query.get('token', ''))
        try:
            index, offset = int(request.query.get('part', '-1')), int(request.query.get('offset', '-1'))
        except (ValueError, TypeError):
            raise web.HTTPBadRequest(text='Invalid chunk coordinates.')
        with self.lock:
            self._sweep()
            session = self.sessions.get(token)
            if session is None:
                raise web.HTTPNotFound(text='Upload expired.')
            if not 0 <= index < len(session['parts']):
                raise web.HTTPBadRequest(text='Unknown part.')
            part = session['parts'][index]
            if ('size' not in part or offset != part['offset'] or not 0 < len(body) <= MAX_CHUNK
                    or offset + len(body) > part['size']):
                raise web.HTTPBadRequest(text='Invalid chunk length or offset.')
            with part['path'].open('r+b') as out:
                out.seek(offset)
                out.write(body)
            part['offset'] += len(body)
            session['touched'] = time.monotonic()
        return web.json_response({'offset':part['offset']})

    async def finish(self, request):
        payload = await request.json()
        token = str(payload.get('token', ''))
        with self.lock:
            self._sweep()
            session = self.sessions.get(token)
            if session is None:
                raise web.HTTPNotFound(text='Upload expired.')
            if any(p['size'] != p['offset'] for p in session['parts'] if 'size' in p):
                raise web.HTTPBadRequest(text='Incomplete multipart upload.')
            self.sessions.pop(token)
            self.finishing += 1
        handler, info, path = session['route']
        # Execute the original route on the same thread/context; file handles
        # are owned by the synthetic request and closed before staging removal.
        native = SimpleNamespace(headers={'Content-Type':'multipart/form-data'}, _body=b'',
                                 _bridge_parts=session['parts'], _bridge_query=session['query'], _bridge_open=[])
        try:
            import asyncio
            return await asyncio.to_thread(self.routes._run, handler, native, 'POST', path, info)
        finally:
            for handle in native._bridge_open:
                handle.close()
            shutil.rmtree(session['directory'], ignore_errors=True)
            with self.lock:
                self.finishing -= 1

    async def cancel(self, request):
        payload = await request.json()
        with self.lock:
            self._remove(str(payload.get('token', '')))
        return web.json_response({'ok':True})
