"""Per-pack singleton state. The runtime package is vendored once per converted pack."""
from pathlib import Path

_STATE = None


class PackState:
    def __init__(self, package, root, manifest):
        from .events import EventLog
        from .http import BridgeRoutes
        self.package = package
        self.root = Path(root)
        self.manifest = manifest
        self.pack_id = manifest["pack_id"]
        self.routes = BridgeRoutes(f"/comfy-bridge/{self.pack_id}")
        from .bootstrap import extension_aliases
        from .jsrewrite import rewrite_script
        aliases = extension_aliases(manifest)
        def statics():
            return [prefix for prefix, _ in self.routes.static
                    if prefix != "/__web" and not prefix.startswith("/extensions/")]
        self.routes.script_rewriter = lambda text: rewrite_script(text, self.pack_id, aliases, statics())
        from .transfer import Uploads
        self.uploads = Uploads(self.routes, self.root / '.bridge-data')
        self.events = EventLog()
        self.classes = {}
        self.display_names = {}
        self.kinds = {}
        self.diagnostics = []


def init(package, root, manifest):
    global _STATE
    _STATE = PackState(package, root, manifest)
    return _STATE


def pack():
    if _STATE is None:
        raise RuntimeError("SpaghUI Comfy bridge used before pack initialization.")
    return _STATE
