"""Build a native SpaghUI pack from a ComfyUI custom-node pack.

The conversion is a packaging step, as a person porting the pack would do it:
the original sources are kept byte-for-byte, and a pack-local compatibility
runtime (Python host modules + browser ``app``/``api``/LiteGraph facades) is
vendored next to them. Nothing is installed into SpaghUI and nothing in
SpaghUI is modified. No ComfyUI installation and no Node.js are required.
"""
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile

from . import report
from .jsrewrite import rewrite_script

CONVERTER_VERSION = "2.0.4"
HERE = Path(__file__).resolve().parent.parent
RUNTIME = HERE / "runtime"
WEB_RUNTIME = HERE / "web_runtime"
SKIP_DIRS = {".git", "__pycache__", ".github", "node_modules", ".venv", "venv", ".idea", ".vscode"}
MAX_FILES = 20000
MAX_BYTES = 4 * 1024 ** 3


class ConversionError(ValueError):
    pass


def _slug(text):
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    for prefix in ("comfyui_", "comfy_ui_", "comfy_"):
        if slug.startswith(prefix):
            slug = slug[len(prefix):]
    for suffix in ("_main", "_master"):
        if slug.endswith(suffix):
            slug = slug[: -len(suffix)]
    return slug or "pack"


def _safe_extract(archive, target):
    total = 0
    files, dirs, names = set(), set(), {}
    reserved = {'con','prn','aux','nul','conin$','conout$'} | {f'{p}{i}' for p in ('com','lpt') for i in '0123456789¹²³'}
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(members) > MAX_FILES:
            raise ConversionError("Archive has too many files.")
        for member in members:
            raw = member.orig_filename
            parts = raw.removesuffix('/').split('/')
            if ('\x00' in raw or len(raw)>1024 or any(not part or part in ('.','..') or len(part)>255
                    or part.endswith(('.', ' ')) or part.split('.')[0].lower().rstrip(' ') in reserved
                    or any(ord(c)<32 or ord(c)==127 or c in '<>:"\\|?*' for c in part) for part in parts)):
                raise ConversionError(f"Unsafe archive path: {raw}")
            mode = stat.S_IFMT(member.external_attr >> 16)
            if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or (member.external_attr & 0x400):
                raise ConversionError(f"Links or special files are not accepted: {raw}")
            for i in range(1,len(parts)+1):
                relative = '/'.join(parts[:i]); key = relative.casefold()
                if key in names and names[key] != relative:
                    raise ConversionError(f"Case-colliding archive path: {raw}")
                names[key] = relative
                if i < len(parts) or member.is_dir():
                    if key in files:
                        raise ConversionError(f"File/directory collision: {raw}")
                    dirs.add(key)
                else:
                    if key in files or key in dirs:
                        raise ConversionError(f"Duplicate or colliding archive file: {raw}")
                    files.add(key)
            total += member.file_size
            if total > MAX_BYTES:
                raise ConversionError("Archive is too large.")
        for member in members:
            path = target.joinpath(*member.filename.removesuffix('/').split('/'))
            if member.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as src, path.open('xb') as out:
                    shutil.copyfileobj(src, out, length=1024**2)


def find_pack_root(path):
    """Directory holding the pack ``__init__.py`` that exports NODE_CLASS_MAPPINGS."""
    candidates = [path] + sorted(item for item in path.rglob("*") if item.is_dir()
                                 and not any(part in SKIP_DIRS for part in item.relative_to(path).parts))
    for folder in candidates:
        init = folder / "__init__.py"
        if init.is_file():
            text = init.read_text("utf-8", errors="replace")
            if "NODE_CLASS_MAPPINGS" in text or "comfy_entrypoint" in text:
                return folder
    raise ConversionError("No ComfyUI pack found (V1 mappings or V3 comfy_entrypoint).")


def _literal_assignment(source, name):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                return None
    return None


def _project_metadata(root):
    name = version = description = None
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        import tomllib
        try:
            data = tomllib.loads(pyproject.read_text("utf-8"))
            project = data.get("project", {})
            name, version, description = project.get("name"), project.get("version"), project.get("description")
            display = data.get("tool", {}).get("comfy", {}).get("DisplayName")
            if display:
                description = description or display
                name = name or display
        except (tomllib.TOMLDecodeError, OSError):
            pass
    init_source = (root / "__init__.py").read_text("utf-8", errors="replace")
    version = version or _literal_assignment(init_source, "__version__")
    return name or root.name, str(version or "0"), description or ""


def extension_aliases(manifest):
    """Folder names under which ComfyUI would have served the pack's web directory
    (same list as the runtime's bootstrap.extension_aliases)."""
    names = []
    for raw in (manifest.get("source_folder"), manifest.get("name"), manifest.get("pack_id")):
        if not isinstance(raw, str) or not raw:
            continue
        for name in (raw, re.sub(r"-(?:main|master)$", "", raw)):
            if re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", name) and name not in names:
                names.append(name)
    return names


def _pyproject_web(root):
    """``[tool.comfy] web`` of the pack's pyproject.toml, or None."""
    path = Path(root) / 'pyproject.toml'
    if not path.is_file():
        return None
    try:
        import tomllib
        value = tomllib.loads(path.read_text('utf-8', errors='replace')).get('tool', {}).get('comfy', {}).get('web')
    except (ValueError, ImportError):
        return None
    return value if isinstance(value, str) and value.strip() else None


def _static_prefixes(root):
    """Folders the pack's Python serves at the site root (``web.static("/x", ...)``, ``add_static``)."""
    prefixes = set()
    for path in Path(root).rglob('*.py'):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        try:
            tree = ast.parse(path.read_text('utf-8', errors='replace'))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', '')
            first = node.args[0]
            if name in ('static', 'add_static') and isinstance(first, ast.Constant) and isinstance(first.value, str):
                if re.fullmatch(r"/?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*/?", first.value):
                    prefixes.add('/' + first.value.strip('/'))
    return sorted(prefixes)


def _copy_tree(source, target, skip=SKIP_DIRS):
    def ignore(directory, names):
        return {name for name in names if name in skip or name.endswith((".pyc", ".pyo"))}
    from .install import inventory
    inventory(source, skip=skip, hash_files=False)
    shutil.copytree(source, target, ignore=ignore, symlinks=False)


def refresh_generated(target, manifest):
    """Regenerate derived files from the *merged* source, not stale upstream bytes.

    Keep the upstream inventory separate from user edits and tombstones. An export
    is built before merging so it does not contain any private user data.
    """
    target = Path(target)
    root = target / 'source'
    pack_id = manifest['pack_id']
    web = target / 'web'
    if web.exists():
        shutil.rmtree(web)
    _copy_tree(WEB_RUNTIME, web)
    (web / 'index.js').write_text((WEB_RUNTIME / 'index.js').read_text('utf-8').replace('__PACK_ID__', pack_id), 'utf-8')
    web_directory = _literal_assignment((root / '__init__.py').read_text('utf-8', errors='replace'), 'WEB_DIRECTORY')
    if not isinstance(web_directory, str):
        # ComfyUI also reads the web folder from pyproject.toml ([tool.comfy] web = "web").
        web_directory = _pyproject_web(root)
    scripts = []
    if isinstance(web_directory, str):
        original_web = (root / web_directory).resolve()
        if original_web.is_dir() and original_web.is_relative_to(root.resolve()):
            destination = web / 'extensions' / pack_id
            _copy_tree(original_web, destination)
            scripts = sorted(path.relative_to(web).as_posix() for path in destination.rglob('*.js'))
            # ComfyUI serves the web directory at /extensions/<folder>/: point those URLs
            # (strings in JS, url() in CSS, attributes in HTML) at this pack's copy.
            web_root = f"/comfy-bridge/{pack_id}/__web/extensions/{pack_id}"
            names = "|".join(re.escape(name) for name in extension_aliases(manifest))
            extension_url = re.compile(r"(?<![\w/.-])/extensions/(?:" + names + r")(?=[/\"'`)\s?#]|$)")
            for path in [*destination.rglob('*.css'), *destination.rglob('*.html'), *destination.rglob('*.htm')]:
                text = path.read_text('utf-8-sig', errors='replace')
                rewritten = extension_url.sub(web_root, text)
                if rewritten != text:
                    path.write_text(rewritten, 'utf-8')
            statics = _static_prefixes(root)
            for path in [*destination.rglob('*.js'), *destination.rglob('*.mjs')]:
                path.write_text(rewrite_script(path.read_text('utf-8-sig'), pack_id, extension_aliases(manifest),
                                               statics), 'utf-8')
    bridge_manifest = web / '_rt' / 'bridge.json'
    bridge_manifest.parent.mkdir(parents=True, exist_ok=True)
    bridge_manifest.write_text(json.dumps({'packId': pack_id, 'scripts': scripts}, indent=2), 'utf-8')
    manifest['web_scripts'] = scripts
    (target / 'bridge_manifest.json').write_text(json.dumps(manifest, indent=2), 'utf-8')
    (target / '__init__.py').write_text(_INIT_TEMPLATE.format(converter=CONVERTER_VERSION), 'utf-8')
    requirements = root / 'requirements.txt'
    if requirements.is_file():
        shutil.copyfile(requirements, target / 'requirements.txt')
    else:
        (target / 'requirements.txt').unlink(missing_ok=True)
    result = report.analyze(root, RUNTIME, scripts=[web / item for item in scripts], pack_id=pack_id)
    result.update(manifest=manifest, folder=target.name)
    (target / 'conversion_report.json').write_text(json.dumps(result, indent=2), 'utf-8')
    (target / 'README_SPAGHUI.md').write_text(report.markdown(result), 'utf-8')
    return result


def convert(source, output_dir, *, pack_id=None, make_zip=False, force=False):
    """Convert ``source`` (zip or folder) into ``output_dir/<pack folder>``. Returns the report."""
    source = Path(source).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="spaghui-comfy-", dir=output_dir.parent) as work:
        work = Path(work)
        if source.is_file() and source.suffix.lower() == ".zip":
            try:
                _safe_extract(source, work / "src")
            except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError) as exc:
                raise ConversionError(f"Invalid or unsupported ZIP archive: {exc}") from exc
            base = work / "src"
        elif source.is_dir():
            base = source
        else:
            raise ConversionError("Source must be a .zip archive or a folder.")
        root = find_pack_root(base)
        if source.is_dir() and (output_dir.is_relative_to(root) or work.is_relative_to(root)):
            raise ConversionError("Output and staging must be outside the source directory.")
        name, version, description = _project_metadata(root)
        pack_id = _slug(pack_id or name)
        folder_name = "spaghui_" + pack_id if not pack_id.startswith("spaghui_") else pack_id
        if len(folder_name) > 100 or folder_name == "spaghui_comfy_converter":
            raise ConversionError("Invalid or reserved pack identifier.")
        installed = output_dir / folder_name
        target = work / folder_name
        target.mkdir()

        _copy_tree(root, target / "source")
        _copy_tree(RUNTIME, target / "_compat")

        manifest = {
            "pack_id": pack_id, "name": name, "version": version, "description": description,
            "source_folder": root.name, "converter": CONVERTER_VERSION,
        }
        from .install import inventory, replace_pack
        manifest['source_inventory'] = inventory(target / 'source')
        result = refresh_generated(target, manifest)
        result.update(folder=folder_name)

        # Export the clean generated pack, never the existing user's cache/presets.
        archive = None
        if make_zip:
            archive = output_dir / f"{folder_name}.zip"
            staged_zip = work / 'export.zip'
            with zipfile.ZipFile(staged_zip, "w", zipfile.ZIP_DEFLATED) as bundle:
                for path in sorted(target.rglob("*")):
                    if path.is_file() and "__pycache__" not in path.parts:
                        bundle.write(path, path.relative_to(work).as_posix())
        preserved = replace_pack(target, installed, force=force)
        from .install import pending_path
        written = pending_path(installed) if preserved == 'pending' else installed
        result = json.loads((written / 'conversion_report.json').read_text('utf-8'))
        result['pending'] = preserved == 'pending'
        result['cache_preserved'] = preserved is True or preserved == 'pending'
        if archive:
            staged_zip.replace(archive)
        result["output"] = str(installed)
        result["archive"] = str(archive) if archive else None
        return result


_INIT_TEMPLATE = '''"""SpaghUI pack converted with SpaghUI Comfy converter {converter}.

The original pack is in ``source/`` unchanged. ``_compat/`` is the pack-local
ComfyUI compatibility runtime; it changes nothing outside this pack.
"""


def _bridge_apply_pending():
    """Swap in an update staged while this pack was loaded (``.<folder>.pending``).

    Runs before anything is imported from this folder. User files saved since the
    update was prepared are carried over. Returns True when the folder was replaced."""
    import hashlib, json, logging, os, shutil, tempfile, time
    from pathlib import Path
    here = Path(__file__).resolve().parent
    pending = here.parent / ("." + here.name + ".pending")
    if not pending.is_dir() or pending.is_symlink():
        return False
    log = logging.getLogger("spaghui.comfy_bridge")
    lock_path = here.parent / ("." + here.name + ".install.lock")
    handle = None
    deadline = time.monotonic() + 15
    while handle is None:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        candidate = os.fdopen(fd, "r+b")
        try:
            if os.fstat(fd).st_size == 0:
                candidate.write(b"\\0")
                candidate.flush()
            candidate.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle = candidate
        except OSError:
            candidate.close()
            if time.monotonic() > deadline:
                log.warning("%s: staged update not applied (pack locked).", here.name)
                return False
            time.sleep(0.25)

    def digest(path):
        with open(path, "rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    def files(root):
        found = {{}}
        for folder, dirs, names in os.walk(root):
            dirs[:] = [name for name in dirs if name != "__pycache__"]
            for name in names:
                if not name.endswith((".pyc", ".pyo")):
                    path = Path(folder) / name
                    if not path.is_symlink():
                        found[path.relative_to(root).as_posix()] = path
        return found

    try:
        manifest = json.loads((pending / "bridge_manifest.json").read_text("utf-8"))
        base = manifest.get("pending_base_inventory") or {{}}
        current = files(here / "source")
        # Files saved or deleted by the user after the update was prepared.
        for rel, path in current.items():
            value = digest(path)
            if base.get(rel) != value:
                dest = pending / "source" / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        for rel, value in base.items():
            dest = pending / "source" / rel
            if rel not in current and dest.is_file() and digest(dest) == value:
                dest.unlink()
        managed = {{"source", "_compat", "_native", "web", "bridge_manifest.json", "conversion_report.json",
                   "README_SPAGHUI.md", "requirements.txt", "__init__.py", "__pycache__", ".bridge-data"}}
        for child in here.iterdir():
            if child.name in managed or child.is_symlink():
                continue
            dest = pending / child.name
            if dest.is_dir():
                shutil.rmtree(dest)
            elif dest.exists():
                dest.unlink()
            if child.is_dir():
                shutil.copytree(child, dest)
            else:
                shutil.copy2(child, dest)
        keep = bool(manifest.pop("pending_keep_backup", False))
        manifest.pop("pending_base_inventory", None)
        (pending / "bridge_manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
        work = Path(tempfile.mkdtemp(prefix="spaghui-converter-replace-", dir=here.parent.parent))
        backup = work / "previous"
        here.rename(backup)
        try:
            pending.rename(here)
        except BaseException:
            backup.rename(here)
            shutil.rmtree(work, ignore_errors=True)
            raise
        if keep:
            log.warning("%s: staged update applied; previous version kept at %s", here.name, backup)
        else:
            shutil.rmtree(work, ignore_errors=True)
            log.info("%s: staged update applied.", here.name)
        return True
    except Exception:
        log.exception("%s: staged update could not be applied; the installed version is loaded.", here.name)
        return False
    finally:
        handle.close()


if _bridge_apply_pending():
    # The folder now holds the new version: run its own __init__.py instead of this one.
    from pathlib import Path as _Path
    exec(compile(_Path(__file__).read_text(encoding="utf-8"), __file__, "exec"))
else:
    import json
    from pathlib import Path

    from ._compat.bootstrap import load_pack
    from ._compat import _pack

    MANIFEST = json.loads(Path(__file__).with_name("bridge_manifest.json").read_text(encoding="utf-8"))
    NODES, ROUTES = load_pack(__name__, __file__, MANIFEST)
    SOURCE_TYPES = {{spec.kind: name for name, spec in _pack.pack().specs.items()}}
    WEB_MODULES = {{kind: "index.js" for kind in NODES}}
'''
