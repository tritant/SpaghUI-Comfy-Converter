"""Entry point of a converted pack: load the original ComfyUI source and expose native nodes."""
import importlib
import logging
import os
from pathlib import Path
import re
import time
import traceback

from . import _pack, scoped

LOG = logging.getLogger("spaghui.comfy_bridge")


class _Pack(_pack.PackState):
    def __init__(self, package, root, manifest):
        super().__init__(package, root, manifest)
        self.specs = {}
        from collections import OrderedDict
        import threading
        self.instances = OrderedDict()
        self.instance_lock = threading.RLock()

    def instance(self, class_type, node_id, namespace=None):
        key = (namespace, class_type, str(node_id))
        with self.instance_lock:
            if key not in self.instances:
                if len(self.instances) >= 512:
                    self.instances.popitem(last=False)
                self.instances[key] = self.specs[class_type].cls()
            self.instances.move_to_end(key)
            return self.instances[key]


def load_pack(package, init_file, manifest):
    from .lease import pack_lease
    # On restart, SpaghUI may start before the previous process has fully exited (Linux waits
    # only for the port): give the old holder a few seconds to release the lease.
    lease = pack_lease(Path(init_file).resolve().parent, wait=15.0)
    try:
        result = _load_pack(package, init_file, manifest)
        _pack._STATE.lease = lease
        return result
    except BaseException:
        lease.close()
        import sys
        state = _pack._STATE
        finder = getattr(state, 'finder', None)
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        raise


def _load_pack(package, init_file, manifest):
    root = Path(init_file).resolve().parent
    state = _Pack(package, root, manifest)
    _pack._STATE = state
    from . import engines  # noqa: F401
    from .engines import h3  # noqa: F401  (native MiniMax H3 engine)
    from .engines import image_flow  # noqa: F401
    scope = scoped.ScopedImports(f"{package}._compat.shims", f"{package}.source")
    state.scope = scope
    state.finder = scoped.install(f"{package}.source", root / "source", scope)
    started = time.perf_counter()
    source = importlib.import_module(f"{package}.source")
    mappings = dict(getattr(source, "NODE_CLASS_MAPPINGS", {}) or {})
    names = dict(getattr(source, "NODE_DISPLAY_NAME_MAPPINGS", {}) or {})
    from . import v3
    try:
        v3_classes = v3.discover(source)
    except Exception as exc:
        state.diagnostics.append({"class": "comfy_entrypoint", "error": f"{type(exc).__name__}: {exc}"})
        v3_classes = []
    for cls in v3_classes:
        try:
            key, adapted, display = v3.adapt(cls)
            if key in mappings:
                raise ValueError(f"Duplicate class id: {key}")
            mappings[key] = adapted
            names[key] = display
        except Exception as exc:
            state.diagnostics.append({"class": getattr(cls, "__name__", str(cls)), "error": f"{type(exc).__name__}: {exc}"})
    if not mappings:
        reasons = [item["error"] for item in state.diagnostics]
        if state.scope.missing:
            # The pack's __init__ often catches its own ImportError: name what it could not import.
            reasons.append("ComfyUI modules the pack could not import: " + ", ".join(sorted(state.scope.missing)))
        raise ValueError("The pack registered no node. " + ("; ".join(reasons) if reasons
                         else "It exports no NODE_CLASS_MAPPINGS and no V3 comfy_entrypoint."))
    from .adapter import ClassSpec
    nodes = {}
    state.discovered = set(mappings)
    state.strategies = {}
    for class_type, cls in mappings.items():
        try:
            spec = ClassSpec(state, class_type, cls, names.get(class_type))
            node = spec.node()
            node.describe()
            state.strategies[class_type] = 'runtime'
        except Exception as exc:  # one broken class must not hide the rest of the pack
            state.diagnostics.append({"class": class_type, "error": f"{type(exc).__name__}: {exc}"})
            LOG.warning("ComfyUI node %s not converted:\n%s", class_type, traceback.format_exc())
            continue
        state.specs[class_type] = spec
        nodes[spec.kind] = node
    if not nodes:
        raise ValueError("No ComfyUI node of this pack could be described: " +
                         "; ".join(item["error"] for item in state.diagnostics))
    _register_bridge_routes(state)
    if scope.missing:
        LOG.info("ComfyUI pack %s: optional host modules unavailable: %s", manifest["name"],
                 ", ".join(sorted(scope.missing)))
    LOG.info("ComfyUI pack %s: %d node(s) in %.2fs", manifest["name"], len(nodes), time.perf_counter() - started)
    return nodes, state.routes


def extension_aliases(manifest):
    """Folder names under which ComfyUI would have served this pack's web directory."""
    names = []
    for raw in (manifest.get("source_folder"), manifest.get("name"), manifest.get("pack_id")):
        if not isinstance(raw, str) or not raw:
            continue
        for name in (raw, re.sub(r"-(?:main|master)$", "", raw)):
            if re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", name) and name not in names:
                names.append(name)
    return names


def _register_bridge_routes(state):
    from .shims.aiohttp import web
    from .shims import folder_paths
    add = state.routes.add
    pack_handlers = list(state.routes.handlers)
    pack_static = list(state.routes.static)

    def pack_routes(request):
        """Route patterns of this pack, so its JS can reach them with root-relative URLs
        (``fetch("/custom_nodes/x/list")`` in ComfyUI becomes ``/comfy-bridge/<pack>/custom_nodes/x/list``)."""
        def js(handlers):
            return sorted({pattern.pattern.replace("(?P<", "(?<") for _, pattern, _, _ in handlers})
        own = js(pack_handlers) + [re.escape(prefix) + "/.*" for prefix, _ in pack_static]
        builtin = js(item for item in state.routes.handlers[len(pack_handlers):]
                     if not item[2].startswith("/__bridge/"))
        builtin += [re.escape(prefix) + "/.*" for prefix in extension_prefixes]
        return web.json_response({"pack": own, "builtin": builtin})

    def events(request):
        after = int(request.query.get("after", "-1") or -1)
        timeout = float(request.query.get("timeout", "0") or 0)
        return web.json_response(state.events.read(after, timeout))

    def object_info(request):
        return web.json_response({name: spec.object_info() for name, spec in state.specs.items()})

    def manifest(request):
        return web.json_response({**state.manifest, "diagnostics": state.diagnostics,
                                  "missingHostModules": sorted(state.scope.missing), "loadedNodes": sorted(state.specs),
                                  "discoveredNodes": sorted(state.discovered), "frontendStatus": "not verified by Python registration", "runtime": "original-source"})

    def _folder(kind):
        return {"output": folder_paths.get_output_directory, "temp": folder_paths.get_temp_directory,
                "input": folder_paths.get_input_directory}.get(kind or "output")

    def view(request):
        base = _folder(request.query.get("type", "output"))
        if base is None:
            return web.json_response({"error": "Unknown folder type."}, status=400)
        root = Path(base()).resolve()
        target = (root / request.query.get("subfolder", "") / request.query.get("filename", "")).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return web.json_response({"error": "File not found."}, status=404)
        return web.FileResponse(target)

    async def upload(request):
        form = await request.post()
        item = form.get("image") or form.get("file")
        if item is None or not getattr(item, "filename", None):
            return web.json_response({"error": "No file."}, status=400)
        kind = form.get("type", "input")
        base = _folder(kind)
        if base is None:
            return web.json_response({"error": "Unknown folder type."}, status=400)
        root = Path(base()).resolve()
        subfolder = str(form.get("subfolder", "") or "")
        folder = (root / subfolder).resolve()
        if not folder.is_relative_to(root):
            return web.json_response({"error": "Invalid subfolder."}, status=400)
        folder.mkdir(parents=True, exist_ok=True)
        name = os.path.basename(str(item.filename)) or "upload.bin"
        target = folder / name
        if target.is_symlink() or not target.resolve().is_relative_to(root):
            return web.json_response({"error": "Invalid file path."}, status=400)
        if target.exists() and str(form.get("overwrite", "")).lower() not in ("true", "1"):
            stem, suffix = os.path.splitext(name)
            counter = 1
            while target.exists():
                target = folder / f"{stem} ({counter}){suffix}"
                counter += 1
        target.write_bytes(item.file.read())
        return web.json_response({"name": target.name, "subfolder": subfolder, "type": kind})

    add("STATIC", "/__web", state.root / "web")
    # ComfyUI serves a pack's WEB_DIRECTORY at /extensions/<custom_nodes folder>/.
    extension_root = state.root / "web" / "extensions" / state.pack_id
    extension_prefixes = []
    if extension_root.is_dir():
        for alias in extension_aliases(state.manifest):
            extension_prefixes.append("/extensions/" + alias)
            add("STATIC", "/extensions/" + alias, extension_root)
    add("GET", "/__bridge/events", events)
    add("GET", "/__bridge/object_info", object_info)
    add("GET", "/__bridge/manifest", manifest)
    add("GET", "/__bridge/routes", pack_routes)
    add("GET", "/object_info", object_info)
    add("GET", "/view", view)
    add("POST", "/upload/image", upload)
