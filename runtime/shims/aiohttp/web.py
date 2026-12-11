"""Subset of ``aiohttp.web`` used by ComfyUI route handlers.

Requests come from SpaghUI's native HTTP server (already fully read, at most
160 MiB). Responses are converted to native ``node_extensions.Response`` by the
bridge dispatcher.
"""
from email.parser import BytesParser
from email.policy import HTTP
import io
import json
import mimetypes
import tempfile
from pathlib import Path
from urllib.parse import parse_qsl


class MultiDict(dict):
    """Dict keeping every value; ``get``/``[]`` return the first one."""

    def __init__(self, pairs=()):
        super().__init__()
        self._all = []
        for key, value in pairs:
            self.add(key, value)

    def add(self, key, value):
        self._all.append((key, value))
        if not super().__contains__(key):
            super().__setitem__(key, value)

    def getall(self, key, default=None):
        values = [value for item, value in self._all if item == key]
        if not values and default is not None:
            return default
        if not values:
            raise KeyError(key)
        return values

    def getone(self, key, default=None):
        return self.get(key, default)

    def items(self):
        return list(self._all)


class FileField:
    def __init__(self, name, filename, data, content_type, headers):
        self.name = name
        self.filename = filename
        self.file = io.BytesIO(data)
        self.content_type = content_type
        self.headers = headers


class _StreamReader:
    def __init__(self, data):
        self._buffer = io.BytesIO(data)

    async def read(self, n=-1):
        return self._buffer.read(n)

    async def readany(self):
        return self._buffer.read(65536)

    async def readexactly(self, n):
        data = self._buffer.read(n)
        if len(data) != n:
            raise EOFError("Unexpected end of request body.")
        return data

    async def iter_chunked(self, n):  # pragma: no cover - async generator protocol
        while chunk := self._buffer.read(n):
            yield chunk

    def at_eof(self):
        return self._buffer.tell() >= len(self._buffer.getbuffer())


class BodyPartReader:
    def __init__(self, name, filename, data, headers):
        self.name = name
        self.filename = filename
        self.headers = headers
        self._data = data
        self._offset = 0

    async def read(self, *, decode=False):
        data = self._data[self._offset:]
        self._offset = len(self._data)
        return data

    async def read_chunk(self, size=8192):
        data = self._data[self._offset:self._offset + size]
        self._offset += len(data)
        return data

    async def text(self, *, encoding=None):
        return (await self.read()).decode(encoding or "utf-8")

    async def json(self, *, encoding=None):
        return json.loads(await self.text(encoding=encoding))

    async def release(self):
        self._offset = len(self._data)

    def at_eof(self):
        return self._offset >= len(self._data)


class DiskBodyPartReader(BodyPartReader):
    def __init__(self, part, handles):
        self.name = part['name']
        self.filename = part['filename']
        self.headers = {'Content-Type':part['content_type']}
        self._size = part['size']
        self._file = part['path'].open('rb')
        handles.append(self._file)

    async def read(self, *, decode=False):
        return self._file.read()

    async def read_chunk(self, size=8192):
        return self._file.read(size)

    async def release(self):
        self._file.seek(0, 2)

    def at_eof(self):
        return self._file.tell() >= self._size


class MultipartReader:
    def __init__(self, parts):
        self._parts = list(parts)

    async def next(self):
        return self._parts.pop(0) if self._parts else None

    def __aiter__(self):
        return self

    async def __anext__(self):
        part = await self.next()
        if part is None:
            raise StopAsyncIteration
        return part


def _parse_multipart(content_type, body):
    message = BytesParser(policy=HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
    if not message.is_multipart():
        raise HTTPBadRequest(text="Expected a multipart body.")
    parts = []
    for part in message.iter_parts():
        disposition = part.get("Content-Disposition", "")
        params = dict(part.get_params(header="content-disposition") or [])
        name = params.get("name")
        filename = params.get("filename")
        payload = part.get_payload(decode=True) or b""
        headers = {key: value for key, value in part.items()}
        if not disposition:
            continue
        parts.append(BodyPartReader(name, filename, payload, headers))
    return parts


class URL:
    def __init__(self, path, query):
        self.path = path
        self.query = query
        self.raw_path = path

    def __str__(self):
        return self.path


class Request:
    """aiohttp-like view of a native SpaghUI request."""

    def __init__(self, native, method, path, match_info, original_path=None):
        self._native = native
        self.method = method
        self.path = original_path or path
        self.match_info = dict(match_info)
        headers = getattr(native, "headers", {}) or {}
        self.headers = {key: value for key, value in headers.items()} if hasattr(headers, "items") else {}
        empty = str(self.headers.get("X-Comfy-Empty-Body", "")) == "1"
        self._body = b"" if empty else (getattr(native, "_body", b"") or b"")
        query = getattr(native, "_bridge_query", None)
        self.query = MultiDict(query if query is not None else getattr(native, "query", {}).items())
        self.rel_url = URL(self.path, self.query)
        self.url = self.rel_url
        self._disk_parts = getattr(native, '_bridge_parts', None)
        self._disk_handles = getattr(native, '_bridge_open', [])
        self.content = _StreamReader(self._body)
        self.app = {}
        self.remote = "127.0.0.1"

    @property
    def content_type(self):
        return self.headers.get("Content-Type", "application/octet-stream").split(";")[0].strip().lower()

    @property
    def can_read_body(self):
        return self._disk_parts is not None or bool(self._body)

    @property
    def body_exists(self):
        return self._disk_parts is not None or bool(self._body)

    @property
    def content_length(self):
        return sum(p.get("size", len(p.get("value", "").encode("utf-8"))) for p in self._disk_parts) if self._disk_parts is not None else len(self._body)

    async def read(self):
        if self._disk_parts is not None:
            raise HTTPBadRequest(text='Large multipart requests must use multipart() or post().')
        return self._body

    async def text(self):
        return (await self.read()).decode("utf-8")

    async def json(self, *, loads=json.loads):
        return loads((await self.read()).decode("utf-8") or "null")

    def _parts(self):
        if self._disk_parts is None:
            return _parse_multipart(self.headers.get('Content-Type', ''), self._body)
        return [DiskBodyPartReader(part, self._disk_handles) if 'filename' in part else
                BodyPartReader(part['name'], None, part['value'].encode('utf-8'), {}) for part in self._disk_parts]

    async def post(self):
        if self.content_type == "multipart/form-data":
            values = MultiDict()
            for part in self._parts():
                if part.filename is not None:
                    if isinstance(part, DiskBodyPartReader):
                        field = FileField(part.name, part.filename, b'', part.headers['Content-Type'], part.headers)
                        field.file.close()
                        field.file = part._file
                        values.add(part.name, field)
                    else:
                        values.add(part.name, FileField(part.name, part.filename, part._data,
                                                       part.headers.get("Content-Type", "application/octet-stream"),
                                                       part.headers))
                else:
                    values.add(part.name, part._data.decode("utf-8", "replace"))
            return values
        if self.content_type == "application/x-www-form-urlencoded":
            return MultiDict(parse_qsl(self._body.decode("utf-8"), keep_blank_values=True))
        return MultiDict()

    async def multipart(self):
        return MultipartReader(self._parts())

    def get(self, key, default=None):
        return self.app.get(key, default)


class Response:
    def __init__(self, *, body=None, status=200, reason=None, text=None, headers=None,
                 content_type=None, charset=None, **_):
        self.status = int(status)
        self.reason = reason
        self.headers = dict(headers or {})
        if text is not None:
            body = text.encode(charset or "utf-8")
            content_type = content_type or "text/plain"
            charset = charset or "utf-8"
        if isinstance(body, str):
            body = body.encode(charset or "utf-8")
        self.body = body or b""
        declared = self.headers.pop("Content-Type", None) or self.headers.pop("content-type", None)
        self.content_type = content_type or declared or "application/octet-stream"
        if charset and "charset" not in self.content_type:
            self.content_type += f"; charset={charset}"

    @property
    def text(self):
        return self.body.decode("utf-8", "replace")


def json_response(data=None, *, text=None, body=None, status=200, reason=None, headers=None,
                  content_type="application/json", dumps=json.dumps):
    if text is None and body is None:
        text = dumps(data)
    return Response(text=text, body=body, status=status, reason=reason, headers=headers,
                    content_type=content_type)


class FileResponse(Response):
    def __init__(self, path, chunk_size=256 * 1024, status=200, reason=None, headers=None):
        super().__init__(status=status, reason=reason, headers=headers)
        self.path = Path(path)
        declared = (headers or {}).get("Content-Type") or (headers or {}).get("content-type")
        self.content_type = declared or mimetypes.guess_type(self.path.name)[0] or "application/octet-stream"
        self.body = None  # read lazily by the dispatcher (Range aware)


class StreamResponse(Response):
    def __init__(self, *, status=200, reason=None, headers=None):
        super().__init__(status=status, reason=reason, headers=headers)
        self._chunks = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
        self.prepared = False

    async def prepare(self, request):
        self.prepared = True
        return self

    async def write(self, data):
        self._chunks.write(bytes(data))

    async def write_eof(self, data=b""):
        if data:
            self._chunks.write(bytes(data))

    async def drain(self):
        return None

    def enable_chunked_encoding(self, *_):
        return None

    def enable_compression(self, *_):
        return None

    @property
    def content_length(self):
        return self._chunks.tell()

    @content_length.setter
    def content_length(self, value):
        self.headers["Content-Length"] = str(value)

    def finish(self):
        size = self._chunks.tell()
        self._chunks.seek(0)
        if size <= 8 * 1024 * 1024:
            self.body = self._chunks.read()
            self._chunks.close()
        else:
            # Native Handler.reply writes a buffer directly to its socket.
            # The dispatcher transfers ownership of this file to its response.
            self._chunks.rollover()
            self._chunks.flush()
            self.body = None
            self._mapped_file = self._chunks



class HTTPException(Response, Exception):
    status_code = 500

    def __init__(self, *, headers=None, reason=None, text=None, body=None, content_type=None, **_):
        Response.__init__(self, status=self.status_code, reason=reason, text=text if text is not None or body is not None else (reason or self.__class__.__name__),
                          body=body, headers=headers, content_type=content_type)
        Exception.__init__(self, reason or text or self.__class__.__name__)


def _http(name, code):
    return type(name, (HTTPException,), {"status_code": code})


HTTPBadRequest = _http("HTTPBadRequest", 400)
HTTPUnauthorized = _http("HTTPUnauthorized", 401)
HTTPForbidden = _http("HTTPForbidden", 403)
HTTPNotFound = _http("HTTPNotFound", 404)
HTTPMethodNotAllowed = _http("HTTPMethodNotAllowed", 405)
HTTPConflict = _http("HTTPConflict", 409)
HTTPRequestEntityTooLarge = _http("HTTPRequestEntityTooLarge", 413)
HTTPInternalServerError = _http("HTTPInternalServerError", 500)
HTTPServiceUnavailable = _http("HTTPServiceUnavailable", 503)
HTTPOk = _http("HTTPOk", 200)
HTTPNoContent = _http("HTTPNoContent", 204)


class HTTPFound(HTTPException):
    status_code = 302

    def __init__(self, location, **kwargs):
        super().__init__(**kwargs)
        self.headers["Location"] = str(location)


class RouteDef:
    def __init__(self, method, path, handler):
        self.method = method
        self.path = path
        self.handler = handler


class RouteTableDef(list):
    """Collects routes; the bridge registers them into the native route table."""

    def __init__(self, sink=None):
        super().__init__()
        self._sink = sink

    def route(self, method, path, **_):
        def register(handler):
            self.append(RouteDef(method.upper(), path, handler))
            if self._sink is not None:
                self._sink(method.upper(), path, handler)
            return handler
        return register

    def get(self, path, **kwargs):
        return self.route("GET", path, **kwargs)

    def post(self, path, **kwargs):
        return self.route("POST", path, **kwargs)

    def put(self, path, **kwargs):
        return self.route("PUT", path, **kwargs)

    def patch(self, path, **kwargs):
        return self.route("PATCH", path, **kwargs)

    def delete(self, path, **kwargs):
        return self.route("DELETE", path, **kwargs)

    def head(self, path, **kwargs):
        return self.route("HEAD", path, **kwargs)

    def view(self, path, **kwargs):
        raise NotImplementedError("Class-based aiohttp views are not supported by the SpaghUI bridge.")

    def static(self, prefix, path, **kwargs):
        self._static = getattr(self, "_static", []) + [(prefix, Path(path))]
        if self._sink is not None:
            self._sink("STATIC", prefix, Path(path))


def get(path, handler, **_):
    return RouteDef("GET", path, handler)


def post(path, handler, **_):
    return RouteDef("POST", path, handler)


def put(path, handler, **_):
    return RouteDef("PUT", path, handler)


def delete(path, handler, **_):
    return RouteDef("DELETE", path, handler)


def patch(path, handler, **_):
    return RouteDef("PATCH", path, handler)


def static(prefix, path, **_):
    return RouteDef("STATIC", prefix, Path(path))


def middleware(function):
    return function


class Application(dict):
    def __init__(self, *_, **__):
        super().__init__()
        self.router = None
