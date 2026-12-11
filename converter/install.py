"""One transactional installer for CLI and UI. Never execute source to inventory it."""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inventory(root, *, skip=(), hash_files=True):
    root = Path(root)
    if root.is_symlink() or getattr(root, 'is_junction', lambda: False)() or not root.is_dir():
        raise ValueError(f'Invalid inventory directory: {root}')
    result, names = {}, {}
    def walk_error(exc):
        raise exc
    for folder, dirs, files in os.walk(root, topdown=True, followlinks=False, onerror=walk_error):
        dirs[:] = sorted(n for n in dirs if n not in skip and n != '__pycache__')
        for name in sorted(dirs + [n for n in files if n not in skip and not n.endswith(('.pyc','.pyo'))]):
            path = Path(folder) / name
            rel = path.relative_to(root).as_posix()
            key = rel.casefold()
            if key in names and names[key] != rel:
                raise ValueError(f'Case-colliding paths: {names[key]} and {rel}')
            names[key] = rel
            if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
                raise ValueError(f'Links are not accepted: {rel}')
            if path.is_file():
                result[rel] = digest(path) if hash_files else None
            elif not path.is_dir():
                raise ValueError(f'Special file: {rel}')
    return result


@contextmanager
def installation_lock(target):
    if '.' in __package__:
        from ..runtime.lease import pack_lease
    else:
        from runtime.lease import pack_lease
    with pack_lease(target):
        yield


def _check_legacy_running(target):
    """Guard older installed packs that do not yet hold an OS lifetime lease."""
    import sys
    host = target.parent.parent.parent
    if target.parent.name != 'custom_nodes' or target.parent.parent.name != 'data' or not (host / 'spaghui_app').is_dir():
        return
    # UI: authoritative loaded-module registry in the current host process.
    nodes = sys.modules.get('nodes')
    modules = getattr(nodes, 'NODE_PACKAGES', {})
    for module in set(modules.values()):
        path = getattr(module, '__file__', None)
        if path and Path(path).resolve().parent == target.resolve():
            raise ValueError('Pack is loaded. Disable it in the Manager and restart before replacing, then re-enable it.')
    # CLI outside the host: refuse replacement while that host's HTTP server
    # is live. A lease also guards newly converted packs during host startup.
    if 'spaghui_app.server' in sys.modules:
        return
    from urllib.request import urlopen
    ports = [8189]
    try:
        port = json.loads((host / 'data/server.json').read_text('utf-8')).get('port')
        if type(port) is int and 0 < port <= 65535:
            ports.insert(0, port)
    except (OSError, ValueError, AttributeError):
        pass
    for port in dict.fromkeys(ports):
        try:
            with urlopen(f'http://127.0.0.1:{port}/api/status', timeout=1) as response:
                status = json.loads(response.read(1024 * 1024))
        except (OSError, ValueError):
            continue
        if isinstance(status, dict) and Path(status.get('projectRoot', '')).resolve() == host.resolve():
            raise ValueError('Stop the SpaghUI server before replacing a pack from the CLI.')


def _merge(staged, target, old, new):
    old_root, new_root = target / 'source', staged / 'source'
    current, incoming = inventory(old_root), inventory(new_root)
    baseline = old.get('source_inventory')
    legacy = not isinstance(baseline, dict)
    # Without a prior baseline, old-only files may be user data or retired
    # upstream files. Keep data, but do not silently resurrect Python/JS code.
    # Any ambiguous data collision requires a conscious decision by the user.
    preserve = []
    conflicts = []
    for rel, value in current.items():
        fresh = incoming.get(rel)
        if value == fresh:
            continue
        if legacy:
            if fresh is None and Path(rel).suffix.lower() not in ('.py','.js','.mjs','.cjs','.dll','.so','.exe','.pyd'):
                preserve.append(rel)
            elif fresh is not None and Path(rel).suffix.lower() not in ('.py','.js','.mjs','.cjs','.dll','.so','.exe','.pyd'):
                conflicts.append(rel)
            continue
        original = baseline.get(rel)
        if value == original:
            continue
        if fresh is not None and fresh != original:
            conflicts.append(rel)
        else:
            preserve.append(rel)
    # Record intentional user deletions, including those whose upstream file
    # disappears in one release and returns in a later release. If upstream
    # edited the deleted file, refuse the ambiguous conflict.
    tombstones = dict(old.get('source_tombstones', {})) if not legacy else {}
    if not legacy:
        tombstones = {rel: value for rel, value in tombstones.items() if rel not in current}
        tombstones.update({rel: value for rel, value in baseline.items() if rel not in current})
    for rel, original in tombstones.items():
        # Only act on validated incoming inventory paths; never trust an edited
        # old manifest as a filesystem path.
        if rel in incoming and incoming[rel] != original:
            conflicts.append(rel)
    # Do not silently overwrite an incoming path differing only in case.
    folded = {}
    for rel in incoming:
        parts = rel.split('/')
        for i in range(1,len(parts)+1):
            prefix = '/'.join(parts[:i]); folded[prefix.casefold()] = prefix
    for rel in preserve:
        parts = rel.split('/')
        for i in range(1,len(parts)+1):
            prefix = '/'.join(parts[:i])
            if prefix.casefold() in folded and folded[prefix.casefold()] != prefix:
                conflicts.append(rel)
                break
    if conflicts:
        raise ValueError('User data conflicts with incoming files; existing pack untouched: ' + ', '.join(conflicts[:20]))
    for rel in tombstones:
        if rel in incoming:
            (new_root / rel).unlink()
            preserve.append(rel)
    new['source_tombstones'] = tombstones
    for rel in preserve:
        if rel not in current:
            continue
        dest = new_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old_root / rel, dest)
    # Preserve data outside source only if it was not distributed by the
    # converter. Transport upload scratch space is intentionally transient.
    for child in target.iterdir():
        if child.name in MANAGED:
            continue
        if child.is_symlink() or getattr(child,'is_junction',lambda:False)():
            raise ValueError(f'Unsafe user data: {child.name}')
        dest = staged / child.name
        if dest.exists():
            raise ValueError(f'User data conflicts with incoming path: {child.name}')
        if child.is_dir():
            inventory(child)
            shutil.copytree(child, dest)
        else:
            shutil.copy2(child, dest)
        preserve.append(child.name)
    return preserve, legacy


PENDING_MARKER = "_bridge_apply_pending"
MANAGED = {'source','_compat','_native','web','bridge_manifest.json','conversion_report.json','README_SPAGHUI.md',
           'requirements.txt','__init__.py','__pycache__','.bridge-data'}


def pending_path(target):
    target = Path(target)
    return target.parent / ('.' + target.name + '.pending')


def _supports_pending(target):
    """Packs generated by this converter apply a staged update themselves at the next start."""
    try:
        return PENDING_MARKER in (Path(target) / '__init__.py').read_text('utf-8', errors='replace')
    except OSError:
        return False


def _stage_pending(staged, target):
    """The pack is loaded: merge user data now and leave the result next to it.

    Its ``__init__.py`` swaps it in at the next start, before loading anything, after
    copying the user files changed in the meantime (``pending_base_inventory``)."""
    old = json.loads((target / 'bridge_manifest.json').read_text('utf-8'))
    new = json.loads((staged / 'bridge_manifest.json').read_text('utf-8'))
    if (old.get('pack_id'), old.get('name')) != (new.get('pack_id'), new.get('name')):
        raise ValueError('Replacement pack identity differs; existing pack left unchanged.')
    base = inventory(target / 'source')
    preserve, legacy = _merge(staged, target, old, new)
    new['pending_base_inventory'] = base
    new['pending_keep_backup'] = legacy
    from .build import refresh_generated
    refresh_generated(staged, new)
    destination = pending_path(target)
    if destination.is_symlink() or getattr(destination, 'is_junction', lambda: False)():
        raise ValueError('Unsafe pending update path.')
    work = Path(tempfile.mkdtemp(prefix='.spaghui-converter-pending-', dir=target.parent))
    try:
        shutil.move(str(staged), str(work / 'pack'))
        if destination.exists():
            shutil.rmtree(destination)
        (work / 'pack').rename(destination)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 'pending'


def replace_pack(staged, target, *, force=True):
    """Install ``staged`` as ``target``. Returns True/False (user data preserved), or
    ``'pending'`` when the pack is loaded: the update is then applied at the next start."""
    staged, target = Path(staged), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock = installation_lock(target)
        lock.__enter__()
    except ValueError as exc:
        if force and target.is_dir() and _supports_pending(target):
            return _stage_pending(staged, target)
        if target.is_dir():
            raise ValueError(f"{exc} This pack was converted before DEV16.1 and cannot apply a staged update: "
                             "once, disable it, restart, convert again with Replace, enable it and restart.") from exc
        raise
    try:
        if target.exists() and force and _supports_pending(target):
            try:
                _check_legacy_running(target)
            except ValueError:
                return _stage_pending(staged, target)
        return _replace_locked(staged, target, force)
    finally:
        lock.__exit__(None, None, None)


def _replace_locked(staged, target, force):
    if target.is_symlink() or getattr(target, 'is_junction', lambda: False)():
        raise ValueError('Target cannot be a link.')
    if not target.exists():
        staged.rename(target)
        return False
    if not force:
        raise ValueError(f'{target} already exists. Enable Replace to overwrite it.')
    _check_legacy_running(target)
    old = json.loads((target / 'bridge_manifest.json').read_text('utf-8'))
    new = json.loads((staged / 'bridge_manifest.json').read_text('utf-8'))
    if (old.get('pack_id'), old.get('name')) != (new.get('pack_id'), new.get('name')):
        raise ValueError('Replacement pack identity differs; existing pack left unchanged.')
    before = inventory(target / 'source')
    preserve, legacy = _merge(staged, target, old, new)
    from .build import refresh_generated
    refresh_generated(staged, new)
    # Refuse publication if another writer changed source during the merge.
    # The lifetime lease prevents new-runtime jobs; this also detects many
    # unexpected external edits from editors or legacy packs.
    if inventory(target / 'source') != before:
        raise ValueError('Existing pack source changed during update; retry with the pack stopped.')
    work = Path(tempfile.mkdtemp(prefix='spaghui-converter-replace-', dir=target.parent.parent))
    backup = work / 'previous'
    try:
        target.rename(backup)
    except BaseException:
        work.rmdir()
        raise
    try:
        staged.rename(target)
    except BaseException:
        try:
            backup.rename(target)
            work.rmdir()
        except BaseException as exc:
            raise RuntimeError(f'Replacement rollback failed; backup retained at {backup}') from exc
        raise
    # First migration has no inventory: retain full original pack so no
    # ambiguous legacy file is lost (including retired or edited code).
    if legacy:
        print(f'Legacy pack backup retained at {backup}')
    else:
        try:
            shutil.rmtree(work)
        except OSError:
            print(f'Installed successfully; old backup retained at {backup}')
    return bool(preserve)
