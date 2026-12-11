"""Resolve ComfyUI API names against the bridge's own shims, by importing them.

Runs in a separate Python process (``python -I -B probe.py RUNTIME [SPAGHUI_ROOT]``,
names as JSON on stdin). Only the converter's own runtime is imported, never the
converted pack. When SpaghUI's modules are not importable (CLI outside SpaghUI),
missing third-party/host modules are replaced by inert stand-ins so that the
shims still load; the answer then only concerns what the shims declare.
"""
import ast
import importlib
import importlib.abc
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import textwrap
import types

PACKAGE = "_spaghui_bridge_probe"


class _Inert:
    """Stand-in value for a host module attribute: any operation gives another stand-in."""

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Inert()

    def __call__(self, *args, **kwargs):
        return _Inert()

    def __truediv__(self, other):
        return _Inert()

    __rtruediv__ = __truediv__

    def __iter__(self):
        return iter(())

    def __str__(self):
        return "inert"

    def __fspath__(self):
        return "inert"

    def __bool__(self):
        return False

    def __int__(self):
        return 0

    __index__ = __len__ = __int__

    def __float__(self):
        return 0.0

    def __getitem__(self, key):
        return _Inert()

    def __contains__(self, item):
        return False

    def __mro_entries__(self, bases):
        return (object,)


for _name in ("add", "sub", "mul", "floordiv", "mod", "pow", "and", "or", "xor", "lshift", "rshift", "matmul"):
    setattr(_Inert, f"__{_name}__", _Inert.__truediv__)
    setattr(_Inert, f"__r{_name}__", _Inert.__truediv__)
for _name in ("lt", "le", "gt", "ge"):
    setattr(_Inert, f"__{_name}__", lambda self, other: False)


class _InertModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Inert()


class _InertFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Last-resort finder: unknown top-level host modules (``app_paths``, ``diffusion``...)."""

    def find_spec(self, name, path=None, target=None):
        if name.startswith(PACKAGE):
            return None
        # Only host modules imported by the bridge itself get a stand-in; a third-party
        # library probing its own optional dependencies must see them missing.
        frame = sys._getframe(1)
        while frame is not None and frame.f_globals.get("__name__", "").startswith(("importlib", "_frozen_importlib")):
            frame = frame.f_back
        importer = frame.f_globals.get("__name__", "") if frame is not None else ""
        if not importer.startswith(PACKAGE):
            return None
        return importlib.util.spec_from_loader(name, self, is_package=True)

    def create_module(self, spec):
        module = _InertModule(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        pass


def _load_runtime(runtime):
    spec = importlib.util.spec_from_file_location(PACKAGE, runtime / "__init__.py",
                                                  submodule_search_locations=[str(runtime)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = package
    spec.loader.exec_module(package)
    # Some shims (server.PromptServer, ...) need an initialized pack: a throwaway one.
    import tempfile
    state_root = Path(tempfile.mkdtemp(prefix="spaghui-probe-"))
    import atexit
    import shutil
    atexit.register(shutil.rmtree, state_root, True)
    try:
        importlib.import_module(PACKAGE + "._pack").init(PACKAGE, state_root, {"pack_id": "probe"})
    except Exception:
        pass
    return importlib.import_module(PACKAGE + ".bridge_errors").NotBridged


def _raises_only(function):
    """A shim function whose body is only ``raise NotBridged(...)``."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError):
        return None
    node = tree.body[0] if tree.body else None
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    body = list(node.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body.pop(0)
    if len(body) == 1 and isinstance(body[0], ast.Raise):
        return ast.unparse(body[0].exc) if body[0].exc is not None else "raise"
    return None


def resolve(dotted, not_bridged):
    parts = dotted.split(".")
    module = None
    cut = 0
    for index in range(len(parts), 0, -1):
        name = PACKAGE + ".shims." + ".".join(parts[:index])
        try:
            module = importlib.import_module(name)
            cut = index
            break
        except ModuleNotFoundError as exc:
            if exc.name and not (name == exc.name or name.startswith(exc.name + ".")):
                return ["unknown", f"shim import failed: {exc}"]
            continue
        except not_bridged as exc:
            return ["not_bridged", str(exc)]
        except Exception as exc:
            return ["unknown", f"shim import failed: {type(exc).__name__}: {exc}"]
    if module is None:
        return ["missing", "host module not provided"]
    value = module
    for depth, attribute in enumerate(parts[cut:], start=cut):
        try:
            value = getattr(value, attribute)
        except not_bridged as exc:
            return ["not_bridged", str(exc)]
        except AttributeError:
            where = ".".join(parts[:depth]) or parts[0]
            return ["missing", f"{where} has no '{attribute}'"]
        except Exception as exc:
            return ["unknown", f"{type(exc).__name__}: {exc}"]
    if isinstance(value, _Inert):
        return ["unknown", "provided by the host application (not importable here)"]
    if callable(value) and not isinstance(value, type):
        raised = _raises_only(value)
        if raised and "NotBridged" in raised:
            return ["not_bridged", "always raises NotBridged"]
    return ["ok", ""]


def main():
    runtime = Path(sys.argv[1]).resolve()
    if len(sys.argv) > 2 and sys.argv[2]:
        sys.path.insert(0, sys.argv[2])
    sys.meta_path.append(_InertFinder())
    names = json.load(sys.stdin)
    try:
        not_bridged = _load_runtime(runtime)
    except Exception as exc:
        json.dump({name: ["unknown", f"runtime import failed: {exc}"] for name in names}, sys.stdout)
        return
    result = {}
    for name in names:
        try:
            result[name] = resolve(name, not_bridged)
        except BaseException as exc:  # one bad name must not hide the others
            result[name] = ["unknown", f"{type(exc).__name__}: {exc}"]
    sys.stdout.write("\n" + json.dumps(result))


if __name__ == "__main__":
    main()
