"""SpaghUI Comfy Converter as a native SpaghUI pack.

One node with a web panel: choose a ComfyUI pack (ZIP file or public GitHub
repository), convert it, and install the result in ``data/custom_nodes``. The
command line (``convert.py``) does the same thing outside SpaghUI.
"""
import json
from pathlib import Path
import re
import shutil
import tempfile
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlsplit

from app_paths import PROJECT_ROOT
from node_extensions import Routes, web
from nodes import Node

from .converter import CONVERTER_VERSION, ConversionError, convert
from .converter.install import pending_path, replace_pack
from .converter.dependencies import inspect_requirements
import threading
_DEPENDENCY_LOCK = threading.Lock()

PREFIX = "/api/spaghui-comfy-converter"
CUSTOM_NODES = PROJECT_ROOT / "data" / "custom_nodes"
MAX_DOWNLOAD = 200 * 1024 * 1024
OWN_FOLDER = Path(__file__).resolve().parent.name

NODES = {
    "spaghui_comfy_converter": Node(
        "ComfyUI Pack Converter", "⇄", "Utilities", lambda params: {}, ports=(), outputs=(),
        description="Convert a ComfyUI custom-node pack (ZIP or GitHub) into a native SpaghUI pack and install it.",
        group="Developer Tools"),
}
ROUTES = Routes()


def _error(exc, status=400):
    return web.json_response({"error": str(exc)}, status=status)


def _options(request):
    query = {key: values[0] for key, values in parse_qs(urlsplit(getattr(request, "_path", "") or "").query).items()}
    query.update(getattr(request, "query", {}) or {})
    pack_id = str(query.get("id", "") or "").strip() or None
    if pack_id is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", pack_id):
        raise ValueError("Invalid pack identifier.")
    return pack_id, str(query.get("force", "")) in ("1", "true"), str(query.get("deps", "")) in ("1", "true")


def _dependencies(target):
    """Install the pack's requirements.txt with SpaghUI's own protected installer (new wheels only)."""
    if not (target / "requirements.txt").is_file():
        return "none"
    try:
        from pack_installer import install_requirements
    except ImportError:
        return "SpaghUI's dependency installer is not available in this version; install requirements.txt manually."
    try:
        with _DEPENDENCY_LOCK:
            install_requirements(target)
    except Exception as exc:  # reported, the converted pack stays installed
        return f"failed: {exc}"
    return "installed"


def _install(archive, pack_id, force, deps=False):
    CUSTOM_NODES.mkdir(parents=True, exist_ok=True)
    # Keep the stage on the installed pack's filesystem. On Windows the OS
    # temporary directory may be on C: while SpaghUI is installed on D:.
    # The stage must not be inside custom_nodes, where the Manager scans packs.
    with tempfile.TemporaryDirectory(prefix="spaghui-comfy-convert-", dir=str(CUSTOM_NODES.parent)) as work:
        staging = Path(work) / "out"
        staging.mkdir()
        result = convert(archive, staging, pack_id=pack_id)
        folder = result["folder"]
        if folder == OWN_FOLDER:
            raise ValueError("This name is reserved for the converter itself.")
        target = CUSTOM_NODES / folder
        if target.exists():
            if not force:
                raise ValueError(f"{folder} is already installed. Tick “Replace” to overwrite it.")
        preserved = replace_pack(staging / folder, target, force=force)
        written = pending_path(target) if preserved == 'pending' else target
        result = json.loads((written / 'conversion_report.json').read_text('utf-8'))
        result['pending'] = preserved == 'pending'
        result['cache_preserved'] = preserved is True or preserved == 'pending'
    result["output"] = str(target)
    result["installed"] = folder
    # A staged update (pack loaded) brings its own requirements.txt.
    result["dependencies"] = _dependencies(written) if deps else "skipped"
    result["dependencyStatus"] = inspect_requirements(written)
    return result


def _summary(result):
    return {
        "folder": result["folder"], "name": result["manifest"]["name"], "version": result["manifest"]["version"],
        "converter": CONVERTER_VERSION, "classes": len(result["node_classes_found"]),
        "webScripts": len(result["manifest"]["web_scripts"]), "apisUsed": result["host_apis_used"],
        "missing": result["host_apis_missing"], "requirements": result["python_requirements"],
        "apiStatus": result["api_status"], "unresolvedWeb": result["web"]["unresolved_imports"], "dependencies": result.get("dependencies", "skipped"),
        "cachePreserved": result.get("cache_preserved", False), "dependencyStatus": result.get("dependencyStatus", []),
        "pending": result.get("pending", False), "deferred": result.get("host_apis_deferred", {}),
        "optionalMissing": result.get("optional_host_modules_unavailable", {}),
    }


@ROUTES.post(PREFIX + "/dependencies")
async def retry_dependencies(request):
    try:
        payload = await request.json()
        folder = str(payload.get('folder', ''))
        if not re.fullmatch(r'spaghui_[a-z0-9_]{1,100}', folder) or folder == OWN_FOLDER:
            raise ValueError('Invalid converted pack identifier.')
        target = CUSTOM_NODES / folder
        if target.is_symlink() or not (target / 'bridge_manifest.json').is_file():
            raise ValueError('Not an installed Runtime pack.')
        if pending_path(target).is_dir():  # a staged update brings its own requirements
            target = pending_path(target)
        status = _dependencies(target) if payload.get('install') is True else 'checked'
        return web.json_response({'dependencies':status, 'dependencyStatus':inspect_requirements(target)})
    except (ValueError, OSError, TypeError) as exc:
        return _error(exc)


# ZIP archives above SpaghUI's request limit (160 MiB) arrive in slices, then /convert?upload=<id>.
UPLOADS = Path(tempfile.gettempdir()) / "spaghui_comfy_converter_uploads"


def _upload_path(upload_id):
    if not re.fullmatch(r"[a-f0-9]{32}", str(upload_id or "")):
        raise ValueError("Invalid upload id.")
    return UPLOADS / f"{upload_id}.zip"


@ROUTES.post(PREFIX + "/convert_chunk")
async def convert_chunk(request):
    try:
        import time
        query = {key: values[0] for key, values in parse_qs(urlsplit(getattr(request, "_path", "") or "").query).items()}
        query.update(getattr(request, "query", {}) or {})
        path = _upload_path(query.get("id"))
        offset = int(query.get("offset", "0"))
        UPLOADS.mkdir(parents=True, exist_ok=True)
        for stale in UPLOADS.glob("*.zip"):  # abandoned uploads
            if time.time() - stale.stat().st_mtime > 86400:
                stale.unlink(missing_ok=True)
        current = path.stat().st_size if path.exists() else 0
        if offset != current and offset != 0:
            raise ValueError(f"Upload offset {offset} does not follow {current}.")
        with open(path, "wb" if offset == 0 else "ab") as handle:
            handle.write(await request.read())
        return web.json_response({"ok": True, "size": path.stat().st_size})
    except (ValueError, OSError) as exc:
        return _error(exc)


@ROUTES.post(PREFIX + "/convert")
async def convert_upload(request):
    try:
        pack_id, force, deps = _options(request)
        query = {key: values[0] for key, values in parse_qs(urlsplit(getattr(request, "_path", "") or "").query).items()}
        query.update(getattr(request, "query", {}) or {})
        if query.get("upload"):
            archive = _upload_path(query["upload"])
            if not archive.is_file():
                raise ValueError("The uploaded archive is missing; upload it again.")
        else:
            body = await request.read()
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as handle:
                handle.write(body)
                archive = Path(handle.name)
        try:
            with open(archive, "rb") as handle:
                if handle.read(2) != b"PK":
                    raise ValueError("Upload a ZIP archive of the ComfyUI pack.")
            return web.json_response(_summary(_install(archive, pack_id, force, deps)))
        finally:
            archive.unlink(missing_ok=True)
    except (ConversionError, ValueError, OSError) as exc:
        return _error(exc)


def _loaded_state(folder):
    import sys
    for name, module in list(sys.modules.items()):
        if name.endswith("._compat._pack"):
            state = getattr(module, "_STATE", None)
            if state is not None and Path(getattr(state, "root", "")).name == folder:
                return state
    return None


def _pack_report(target):
    manifest = json.loads((target / "bridge_manifest.json").read_text("utf-8"))
    pending = pending_path(target)
    state = _loaded_state(target.name)
    try:
        enabled = target.name in json.loads((CUSTOM_NODES.parent / "custom_nodes_manager.json")
                                            .read_text("utf-8")).get("enabled", [])
    except (OSError, ValueError):
        enabled = None
    return {
        "folder": target.name, "name": manifest.get("name", target.name), "version": manifest.get("version", ""),
        "converter": manifest.get("converter", ""), "enabled": enabled, "loaded": state is not None,
        "pending": pending.is_dir(),
        "nodes": len(state.specs) if state is not None and hasattr(state, "specs") else None,
        "failures": list(getattr(state, "diagnostics", []) or [])[:50] if state is not None else [],
        "missingHostModules": sorted(getattr(getattr(state, "scope", None), "missing", {}) or {}),
        "dependencyStatus": inspect_requirements(pending if pending.is_dir() else target),
    }


@ROUTES.get(PREFIX + "/packs")
async def list_packs(request):
    """Converted packs: load state, diagnostics, staged updates and dependency status."""
    packs = []
    for manifest in sorted(CUSTOM_NODES.glob("*/bridge_manifest.json")):
        if manifest.parent.name == OWN_FOLDER or manifest.parent.name.startswith("."):
            continue  # the converter itself, staged updates
        try:
            packs.append(_pack_report(manifest.parent))
        except Exception as exc:  # one damaged pack must not hide the others
            packs.append({"folder": manifest.parent.name, "error": str(exc)})
    return web.json_response({"packs": packs})


class _GitHubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https" or urlsplit(newurl).netloc != "codeload.github.com":
            raise ValueError("Unexpected GitHub redirect.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@ROUTES.post(PREFIX + "/github")
async def convert_github(request):
    try:
        data = json.loads((await request.read()).decode("utf-8") or "{}")
        url = str(data.get("url", "")).strip()
        parsed = urlsplit(url)
        match = re.fullmatch(r"/([A-Za-z0-9-]{1,39})/([A-Za-z0-9_.-]{1,100})/?", parsed.path)
        if parsed.scheme != "https" or parsed.netloc != "github.com" or not match:
            raise ValueError("Use a public https://github.com/owner/repository URL.")
        owner, repo = match[1], match[2].removesuffix(".git")
        pack_id = str(data.get("id") or "").strip() or None
        if pack_id is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,60}", pack_id):
            raise ValueError("Invalid pack identifier.")
        opener = urllib.request.build_opener(_GitHubRedirect())
        req = urllib.request.Request(f"https://codeload.github.com/{owner}/{repo}/zip/HEAD",
                                     headers={"User-Agent": f"SpaghUI-Comfy-Converter/{CONVERTER_VERSION}"})
        with tempfile.TemporaryDirectory(prefix='spaghui-comfy-download-') as work:
            archive = Path(work) / 'source.zip'
            with archive.open('wb') as handle, opener.open(req, timeout=60) as response:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_DOWNLOAD:
                        raise ValueError("Repository archive exceeds 200 MiB.")
                    handle.write(chunk)
            return web.json_response(_summary(_install(archive, pack_id or repo, bool(data.get("force")),
                                                       bool(data.get("deps")))))
    except urllib.error.HTTPError as exc:
        return _error(f"GitHub answered {exc.code}: check the repository URL.")
    except (ConversionError, ValueError, OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        return _error(exc)


WEB_MODULES = {"spaghui_comfy_converter": "index.js"}
