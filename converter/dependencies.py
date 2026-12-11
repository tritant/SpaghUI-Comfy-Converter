"""Read-only package status. Installation remains with SpaghUI's protected installer."""
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


def inspect_requirements(folder):
    from packaging.requirements import Requirement
    result = []
    req = Path(folder) / 'requirements.txt'
    if not req.is_file():
        return result
    for raw in req.read_text('utf-8-sig').splitlines():
        import re
        line = re.split(r'\s+#', raw.strip(), maxsplit=1)[0].strip()
        if not line or line.startswith('#'):
            continue
        try:
            item = Requirement(line)
            if item.marker is not None and not item.marker.evaluate():
                continue
            try:
                current = version(item.name)
            except PackageNotFoundError:
                current = None
            status = 'missing' if current is None else 'satisfied' if current in item.specifier else 'incompatible'
            result.append({'requirement':line,'installed':current,'status':status})
        except Exception as exc:
            result.append({'requirement':line,'installed':None,'status':'invalid','error':str(exc)})
    return result
