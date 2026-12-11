"""Sockets of "open" ComfyUI nodes, read from the node's own Python code.

Some nodes declare an ``optional`` mapping that accepts any name (``FlexibleOptionalInputType``
and its copies): ComfyUI's frontend lets their JavaScript add sockets freely, and the
function reads them from ``**kwargs``. SpaghUI fixes a node's sockets on the server, so the
bridge derives them from how the function reads ``kwargs``:

* ``key.startswith("any_")`` over the keys      -> growable family ``any_1 .. any_N``;
* ``kwargs.get("name")`` / ``"name" in kwargs``  -> optional socket ``name``;
* ``kwargs["name"]``                             -> required socket ``name``;
* only a loop over all of ``kwargs``             -> generic family ``input_1 .. input_N``.
"""
import ast
import re
import inspect
import textwrap

PROBE = "__spaghui_bridge_probe__"
FAMILY_SIZE = 16


def open_type(optional):
    """The socket type an open ``optional`` mapping gives to unknown names, or None if it is closed."""
    if not isinstance(optional, dict):
        return None
    try:
        if PROBE not in optional:
            return None
        value = optional[PROBE]
    except Exception:  # noqa: BLE001 - a mapping that refuses the probe is closed
        return None
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    return str(value) if isinstance(value, str) else "*"


def _literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def read_names(function):
    """(families, optional names, required names, iterates_all) read from the function's kwargs use."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError):
        return [], [], [], False
    definition = next((item for item in ast.walk(tree) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if definition is None or definition.args.kwarg is None:
        return [], [], [], False
    kwargs = definition.args.kwarg.arg

    def is_kwargs(node):
        if isinstance(node, ast.Name) and node.id == kwargs:
            return True
        # kwargs.items() / kwargs.keys()
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("items", "keys") and isinstance(node.func.value, ast.Name)
                and node.func.value.id == kwargs)

    keys, iterates = set(), False
    for item in ast.walk(definition):
        loops = []
        if isinstance(item, (ast.For, ast.AsyncFor)):
            loops.append((item.target, item.iter))
        elif isinstance(item, ast.comprehension):
            loops.append((item.target, item.iter))
        for target, source in loops:
            if not is_kwargs(source):
                continue
            iterates = True
            first = target.elts[0] if isinstance(target, ast.Tuple) and target.elts else target
            if isinstance(first, ast.Name):
                keys.add(first.id)

    families, optional, required = [], [], []
    def add(collection, name):
        if name and name not in collection:
            collection.append(name)

    for item in ast.walk(definition):
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute):
            receiver = item.func.value
            if (item.func.attr == "startswith" and isinstance(receiver, ast.Name) and receiver.id in keys
                    and item.args):
                add(families, _literal(item.args[0]))
            elif item.func.attr == "get" and isinstance(receiver, ast.Name) and receiver.id == kwargs and item.args:
                add(optional, _literal(item.args[0]))
        elif (isinstance(item, ast.Subscript) and isinstance(item.ctx, ast.Load)
              and isinstance(item.value, ast.Name) and item.value.id == kwargs):
            add(required, _literal(item.slice))
        elif (isinstance(item, ast.Compare) and len(item.ops) == 1 and isinstance(item.ops[0], ast.In)
              and isinstance(item.comparators[0], ast.Name) and item.comparators[0].id == kwargs):
            add(optional, _literal(item.left))
    optional = [name for name in optional if name not in required]
    return families, optional, required, iterates


def family_names(prefix, size=FAMILY_SIZE):
    """Socket names for a family read as ``startswith(prefix)``, numbered so SpaghUI can grow them."""
    stem = prefix if prefix.endswith("_") else prefix + "_"
    if not stem[:-1] or not stem[-2].isalpha():
        stem = stem[:-1] + "x_"
    return [f"{stem}{index}" for index in range(1, size + 1)]


def open_inputs(cls, schema, known):
    """Extra (name, type, section) sockets for an open node; empty for ordinary nodes."""
    kind = open_type(schema.get("optional"))
    if kind is None:
        return []
    # V3 nodes run through the bridge's EXECUTE_NORMALIZED: their own code is ``execute``.
    function = getattr(cls, "execute", None) if hasattr(cls, "_bridge_info") else None
    function = function or getattr(cls, getattr(cls, "FUNCTION", "") or "", None)
    if function is None:
        return []
    families, optional, required, iterates = read_names(function)
    # A numbered family the node already declares (image_1, image_2) grows the same way.
    for name in known:
        match = re.fullmatch(r"(.*?[A-Za-z])_(\d+)", name)
        if match and match[1] + "_" not in families:
            families.append(match[1] + "_")
    hidden = set((schema.get("hidden") or {}).keys())
    skip = set(known) | hidden
    extra = []
    for prefix in families:
        extra.extend((name, kind, "optional") for name in family_names(prefix) if name not in skip)
    extra.extend((name, kind, "optional") for name in optional if name not in skip)
    extra.extend((name, kind, "required") for name in required if name not in skip)
    if not extra and iterates:
        extra.extend((name, kind, "optional") for name in family_names("input") if name not in skip)
    return extra
