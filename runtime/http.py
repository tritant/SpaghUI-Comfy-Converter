"""Native route table hosting a converted pack's aiohttp-style handlers."""
import asyncio
import inspect
import json
import logging
import mmap
import re
import traceback

import node_extensions

from .shims.aiohttp import web

LOG = logging.getLogger("spaghui.comfy_bridge")
_PARAM = re.compile(r"\{(\w+)(?::([^{}]*(?:\{[^{}]*\}[^{}]*)*))?\}")


def compile_path(path):
    pattern, last = "", 0
    for match in _PARAM.finditer(path):
        pattern += re.escape(path[last:match.start()])
        pattern += f"(?P<{match[1]}>{match[2] or '[^/]+'})"
        last = match.end()
    pattern += re.escape(path[last:])
    return re.compile(pattern)


class BridgeRoutes(node_extensions.Routes):
    """Routes below ``/comfy-bridge/<pack>``; methods beyond GET/POST use an override header."""

    def __init__(self, prefix):
        super().__init__()
        self.prefix = prefix.rstrip("/")
        self.handlers = []
        self.static = []

    def add(self, method, path, handler):
        if method == "STATIC":
            self.static.append((path.rstrip("/"), handler))
            return
        if not path.startswith("/"):
            path = "/" + path
        self.handlers.append((method.upper(), compile_path(path), path, handler))

    def url(self, path):
        return self.prefix + (path if path.startswith("/") else "/" + path)

    def _find(self, method, path):
        allowed = False
        for verb, pattern, _, handler in self.handlers:
            match = pattern.fullmatch(path)
            if match:
                if verb == method or (verb == "GET" and method == "HEAD"):
                    return handler, match.groupdict()
                allowed = True
        return ("not_allowed" if allowed else None), {}

    def match(self, method, path):
        if path != self.prefix and not path.startswith(self.prefix + "/"):
            return None
        inner = path[len(self.prefix):] or "/"
        if method == "GET":
            for prefix, root in self.static:
                if inner.startswith(prefix + "/"):
                    rest = inner[len(prefix) + 1:]
                    if prefix == "/__web" and not self._static_file(root, rest):
                        # In ComfyUI, "../../x" from /extensions/<pack>/ reaches the server root, where a
                        # pack may serve its own files (rgthree: /rgthree/common/...). Here that root is __web.
                        handler, info = self._find("GET", "/" + rest)
                        if handler not in (None, "not_allowed"):
                            return self._callback(handler, "GET", "/" + rest, page_script=True), info
                    return (lambda request, root=root, rest=rest: self._static(request, root, rest)), {}
        candidates = [inner]
        if inner.startswith("/api/"):
            candidates.append(inner[4:])
        for candidate in candidates:
            if method == "GET":
                handler, info = self._find("GET", candidate)
                if handler is not None:
                    return self._callback(handler, "GET", candidate), info
            else:
                # Native POST may carry PUT/PATCH/DELETE through an override header.
                if any(pattern.fullmatch(candidate) for _, pattern, _, _ in self.handlers):
                    return self._post_callback(candidate), {}
        return None

    def _post_callback(self, inner):
        def callback(native):
            method = str((native.headers or {}).get("X-HTTP-Method-Override", "POST")).upper() or "POST"
            handler, info = self._find(method, inner)
            if handler in (None, "not_allowed"):
                return _native(web.json_response({"error": f"{method} {inner} is not available."}, status=405), native)
            native.match_info = info
            return self._run(handler, native, method, inner, info)
        return callback

    def _callback(self, handler, method, inner, page_script=False):
        def callback(native):
            if handler == "not_allowed":
                return _native(web.json_response({"error": "Method not allowed."}, status=405), native)
            _, info = self._find(method, inner)
            return self._run(handler, native, method, inner, info, page_script)
        return callback

    # Set by the pack loader: rewrites a page script for this pack (see jsrewrite.py).
    script_rewriter = None

    def _run(self, handler, native, method, inner, info, page_script=False):
        request = web.Request(native, method, inner, info, original_path=inner)
        try:
            result = handler(request)
            if inspect.isawaitable(result):
                result = asyncio.run(result)
        except web.HTTPException as exc:
            result = exc
        except Exception as exc:  # noqa: BLE001 - report every handler failure as HTTP 500
            LOG.error("Comfy route %s %s failed:\n%s", method, inner, traceback.format_exc())
            result = web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=500)
        if result is None:
            result = web.Response(status=204)
        if (page_script and self.script_rewriter is not None and isinstance(result, web.FileResponse)
                and result.path.suffix.lower() in (".js", ".mjs") and result.status == 200):
            # A script the pack serves itself and a page imports: bind it to the bridge like
            # the converted WEB_DIRECTORY scripts.
            try:
                text = self.script_rewriter(result.path.read_text("utf-8-sig"))
                result = web.Response(text=text, content_type="text/javascript", headers=result.headers)
            except (OSError, UnicodeDecodeError):
                LOG.warning("Could not rewrite page script %s", result.path)
        if isinstance(result, node_extensions.Response):
            return result
        return _native(result, native)

    @staticmethod
    def _static_file(root, rest):
        from pathlib import Path
        target = (Path(root) / rest).resolve()
        return target.is_relative_to(Path(root).resolve()) and target.is_file()

    def _static(self, native, root, rest):
        from pathlib import Path
        target = (Path(root) / rest).resolve()
        if not target.is_relative_to(Path(root).resolve()) or not target.is_file():
            return _native(web.json_response({"error": "Not found."}, status=404), native)
        return _native(web.FileResponse(target), native)


def _range(header, size):
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", str(header or "").strip())
    if not match or (not match[1] and not match[2]):
        return None
    if match[1]:
        start = int(match[1])
        end = min(int(match[2]), size - 1) if match[2] else size - 1
    else:
        length = int(match[2])
        start, end = max(0, size - length), size - 1
    if start > end or start >= size:
        return "invalid"
    return start, end


class _MappedResponse(node_extensions.Response):
    """Keep the buffer and its backing file alive through native reply()."""
    def __init__(self, file, status, content_type, headers, span=None):
        self._file = file
        self._mapping = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        body = self._mapping if span is None else memoryview(self._mapping)[span[0]:span[1]+1]
        super().__init__(body, status, content_type, headers)

    def close(self):
        if isinstance(getattr(self, 'body', None), memoryview):
            self.body.release()
        self.body = b''
        mapping, self._mapping = getattr(self, '_mapping', None), None
        file, self._file = getattr(self, '_file', None), None
        try:
            if mapping is not None:
                mapping.close()
        finally:
            if file is not None:
                file.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _native(response, native_request):
    headers = {str(key): str(value) for key, value in (response.headers or {}).items()
               if str(key).lower() not in {"content-type", "content-length", "transfer-encoding"}}
    if isinstance(response, web.FileResponse):
        size = response.path.stat().st_size
        headers["Accept-Ranges"] = "bytes"
        span = _range((getattr(native_request, "headers", None) or {}).get("Range"), size)
        if span == "invalid":
            headers["Content-Range"] = f"bytes */{size}"
            return node_extensions.Response(b"", 416, response.content_type, headers)
        if size > 8 * 1024 * 1024 and (span is None or span[1] - span[0] + 1 > 8 * 1024 * 1024):
            if span:
                headers["Content-Range"] = f"bytes {span[0]}-{span[1]}/{size}"
            file = open(response.path, "rb")
            try:
                return _MappedResponse(file, 206 if span else response.status, response.content_type, headers, span)
            except BaseException:
                file.close()
                raise
        with open(response.path, "rb") as file:
            if span:
                start, end = span
                file.seek(start)
                body = file.read(end - start + 1)
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                return node_extensions.Response(body, 206, response.content_type, headers)
            body = file.read()
        return node_extensions.Response(body, response.status, response.content_type, headers)
    if isinstance(response, web.StreamResponse):
        response.finish()
        if getattr(response, '_mapped_file', None) is not None:
            file = response._mapped_file
            try:
                return _MappedResponse(file, response.status, response.content_type, headers)
            except BaseException:
                file.close()
                raise
    body = response.body if isinstance(response.body, (bytes, bytearray)) else json.dumps(response.body).encode()
    headers.setdefault("Cache-Control", "no-store")
    return node_extensions.Response(bytes(body), response.status, response.content_type, headers)
