"""Placeholders for ComfyUI APIs a pack imports without a fallback and the bridge lacks.

A guarded import (inside ``try: ... except ImportError``) still fails, so the pack takes its
own fallback. An unguarded one gets a placeholder: the module loads, every node that does not
use the API works, and a node that does use it fails with an explicit NotBridged error when it
runs. Placeholders are classes, so a pack can subclass them at import time.
"""
import ast
import linecache
import sys

from .bridge_errors import NotBridged

_GUARD_NAMES = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
_guard_cache = {}


class _MissingMeta(type):
    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        child = placeholder(f"{cls.__bridge_api__}.{name}")
        setattr(cls, name, child)
        return child

    def __call__(cls, *args, **kwargs):
        raise NotBridged(cls.__bridge_api__)

    def __instancecheck__(cls, instance):
        return False

    def __subclasscheck__(cls, subclass):
        return subclass is cls

    def __repr__(cls):
        return f"<missing ComfyUI API {cls.__bridge_api__}>"


def placeholder(api):
    name = api.rsplit(".", 1)[-1] or "Missing"
    return _MissingMeta(name if name.isidentifier() else "Missing", (), {"__bridge_api__": api})


def _guarded_lines(filename):
    """Line ranges of try-bodies that catch import errors in one source file."""
    if filename in _guard_cache:
        return _guard_cache[filename]
    ranges = []
    try:
        tree = ast.parse("".join(linecache.getlines(filename)) or open(filename, encoding="utf-8").read())
    except (OSError, SyntaxError, ValueError):
        tree = None
    for node in ast.walk(tree) if tree is not None else ():
        if not isinstance(node, ast.Try) or not node.body:
            continue
        for handler in node.handlers:
            kinds = handler.type
            names = set()
            if kinds is None:
                names.add("BaseException")
            for item in (kinds.elts if isinstance(kinds, ast.Tuple) else [kinds] if kinds is not None else []):
                if isinstance(item, ast.Name):
                    names.add(item.id)
                elif isinstance(item, ast.Attribute):
                    names.add(item.attr)
            if names & _GUARD_NAMES:
                ranges.append((node.body[0].lineno, max(getattr(item, "end_lineno", item.lineno) for item in node.body)))
                break
    _guard_cache[filename] = ranges
    return ranges


def import_is_guarded(depth=2):
    """True when the import statement being executed sits in a try that catches import errors."""
    try:
        frame = sys._getframe(depth)
    except ValueError:
        return True
    # Skip importlib frames between the statement and the scoped __import__.
    while frame is not None and frame.f_code.co_filename.startswith("<frozen"):
        frame = frame.f_back
    if frame is None:
        return True
    line = frame.f_lineno
    return any(start <= line <= end for start, end in _guarded_lines(frame.f_code.co_filename))
