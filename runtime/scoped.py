"""Load an unmodified ComfyUI pack with pack-local host modules.

ComfyUI packs import host modules by absolute name (``comfy``, ``folder_paths``,
``server``, ``nodes``...). SpaghUI already owns some of these names (``nodes``,
``server``) and must not see a fake ``comfy`` in ``sys.modules``. Each source
module therefore receives private builtins whose ``__import__`` redirects only
those host names to this pack's shims. Nothing global is replaced: other packs,
SpaghUI and third-party libraries keep the real import system.
"""
import builtins
import importlib
import importlib.abc
import importlib.machinery
import sys
import types

from .missing import import_is_guarded, placeholder

# Names provided by ComfyUI itself (not by pip). Always redirected.
HOST_MODULES = frozenset({
    "comfy", "comfy_api", "comfy_execution", "folder_paths", "server", "nodes",
    "node_helpers", "latent_preview", "execution", "comfy_extras", "aiohttp",
})
# Libraries that ComfyUI installs but SpaghUI does not. Redirected only when the
# real library is not importable, so a user installation always wins.
FALLBACK_MODULES = frozenset({"torchaudio"})


class ScopedImports:
    def __init__(self, shim_package, source_package):
        self.shim_package = shim_package
        self.source_package = source_package
        self.missing = {}
        self._fallback = {}
        self.builtins = dict(builtins.__dict__)
        self.builtins["__import__"] = self.import_
        self._importlib = None

    def _redirected(self, root):
        if root in HOST_MODULES:
            return True
        if root in FALLBACK_MODULES:
            if root not in self._fallback:
                try:
                    importlib.import_module(root)
                    self._fallback[root] = False
                except ImportError:
                    self._fallback[root] = True
            return self._fallback[root]
        return False

    def resolve(self, name):
        """Import a host module by its ComfyUI name and return the shim module."""
        try:
            return importlib.import_module(f"{self.shim_package}.{name}")
        except ModuleNotFoundError as exc:
            # A dependency missing inside an existing shim is not a missing shim.
            if exc.name and not (f"{self.shim_package}.{name}" == exc.name or f"{self.shim_package}.{name}".startswith(exc.name + ".")):
                raise
            # Keep ImportError semantics so guarded optional imports fall back.
            self.missing[name] = self.missing.get(name, 0) + 1
            raise ModuleNotFoundError(f"No module named '{name}' (not provided by the SpaghUI Comfy bridge)",
                                      name=name) from exc

    def import_(self, name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name:
            root = name.partition(".")[0]
            if self._redirected(root):
                try:
                    module = self.resolve(name)
                except ModuleNotFoundError:
                    # Guarded imports keep failing so the pack takes its own fallback; an
                    # unguarded one gets placeholders that fail only when a node uses them.
                    if import_is_guarded(2):
                        raise
                    partial = self._placeholder_module(name)
                    return partial if fromlist else self.resolve(root)
                if fromlist:
                    absent = []
                    for item in fromlist:
                        if item != "*" and not hasattr(module, item):
                            try:
                                self.resolve(f"{name}.{item}")
                            except ModuleNotFoundError:
                                pass
                            if not hasattr(module, item):
                                absent.append(item)
                    if absent and not import_is_guarded(2):
                        for item in absent:
                            key = f"{name}.{item}"
                            self.missing[key] = self.missing.get(key, 0) + 1
                        return _PartialModule(module, name, self)
                    return module
                return self.resolve(root)
            if root == "importlib" and name == "importlib":
                return self.importlib_proxy()
        return builtins.__import__(name, globals, locals, fromlist, level)

    def _placeholder_module(self, name):
        """Attach a placeholder module for ``name`` below its closest existing host module."""
        parts = name.split(".")
        parent = None
        for index in range(len(parts), 0, -1):
            try:
                parent = self.resolve(".".join(parts[:index])) if index < len(parts) else None
            except ModuleNotFoundError:
                continue
            if parent is not None:
                break
        index = index if parent is not None else 0
        module = parent
        for depth in range(index + 1, len(parts) + 1):
            dotted = ".".join(parts[:depth])
            existing = getattr(module, parts[depth - 1], None) if module is not None else None
            if not isinstance(existing, types.ModuleType):
                existing = _PartialModule(None, dotted, self)
                if module is not None:
                    setattr(module, parts[depth - 1], existing)
            module = existing
        return module

    def import_module(self, name, package=None):
        if not name.startswith("."):
            root = name.partition(".")[0]
            if self._redirected(root):
                return self.resolve(name)
        return importlib.import_module(name, package)

    def importlib_proxy(self):
        if self._importlib is None:
            proxy = types.ModuleType("importlib")
            proxy.__dict__.update(importlib.__dict__)
            proxy.import_module = self.import_module
            self._importlib = proxy
        return self._importlib


class _PartialModule(types.ModuleType):
    """A host module seen through ``from x import a, b``: names the bridge lacks become placeholders."""

    def __init__(self, module, name, scope):
        super().__init__(getattr(module, "__name__", name))
        self.__dict__["_bridge_module"] = module
        self.__dict__["_bridge_name"] = name

    def __getattr__(self, attribute):
        module = self.__dict__["_bridge_module"]
        if module is not None and hasattr(module, attribute):
            return getattr(module, attribute)
        if attribute.startswith("__") and attribute.endswith("__"):
            raise AttributeError(attribute)
        return placeholder(f"{self.__dict__['_bridge_name']}.{attribute}")


class _ScopedLoader(importlib.machinery.SourceFileLoader):
    scope = None

    def exec_module(self, module):
        code = self.get_code(module.__name__)
        if code is None:
            raise ImportError(f"Cannot load {module.__name__}")
        module.__dict__["__builtins__"] = self.scope.builtins
        exec(code, module.__dict__)


class ScopedFinder(importlib.abc.MetaPathFinder):
    """Find modules below one source package and give them private builtins."""

    def __init__(self, prefix, root, scope):
        self.prefix = prefix
        self.root = root
        self.scope = scope

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.prefix and not fullname.startswith(self.prefix + "."):
            return None
        relative = fullname[len(self.prefix):].lstrip(".")
        base = self.root.joinpath(*relative.split(".")) if relative else self.root
        loader_type = type("Loader", (_ScopedLoader,), {"scope": self.scope})
        if (base / "__init__.py").is_file():
            init = base / "__init__.py"
            spec = importlib.machinery.ModuleSpec(fullname, loader_type(fullname, str(init)),
                                                  origin=str(init), is_package=True)
            spec.submodule_search_locations = [str(base)]
            spec.has_location = True
            return spec
        file = base.with_suffix(".py")
        if file.is_file():
            spec = importlib.machinery.ModuleSpec(fullname, loader_type(fullname, str(file)), origin=str(file))
            spec.has_location = True
            return spec
        return None


def install(prefix, root, scope):
    finder = ScopedFinder(prefix, root, scope)
    sys.meta_path.insert(0, finder)
    return finder
