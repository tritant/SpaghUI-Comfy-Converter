"""Browser-script rewriting for a converted pack (shared by the converter and the runtime).

The converter applies it to the pack's WEB_DIRECTORY; the runtime applies it to scripts the
pack serves through its own routes (rgthree's /rgthree/common/...), which ComfyUI pages import
with "../../" paths. Pure text functions: no SpaghUI import.
"""
import re


def rewrite_script(original, pack_id, aliases, static_prefixes=()):
    """ComfyUI page script -> script bound to this pack's bridge (URLs, fetch, LiteGraph, timers).

    ``static_prefixes``: folders the pack serves itself at the site root (``web.static("/kjweb_async",
    ...)``); a string starting with one of them (absolute or page-relative) points at the bridge.
    """
    for prefix in static_prefixes:
        segment = prefix.strip("/")
        if segment:
            original = re.sub(r"""(["'`])/?""" + re.escape(segment) + r"/",
                              lambda m, segment=segment: f"{m.group(1)}/comfy-bridge/{pack_id}/{segment}/", original)
    web_root = f"/comfy-bridge/{pack_id}/__web/extensions/{pack_id}"
    names = "|".join(re.escape(name) for name in aliases) or re.escape(pack_id)
    extension_url = re.compile(r"(?<![\w/.-])/extensions/(?:" + names + r")(?=[/\"'`)\s?#]|$)")
    original = extension_url.sub(web_root, original)
    # A string that starts with "extensions/<folder>/" is resolved against ComfyUI's
    # page root (rgthree's injectCss("extensions/rgthree-comfy/rgthree.css")).
    original = re.sub(r"""(["'`])extensions/(?:""" + names + r""")(?=/)""",
                      lambda m: m.group(1) + web_root, original)
    # ComfyUI also serves its frontend modules at the site root: older packs import
    # "/scripts/app.js" instead of "../../scripts/app.js". Point those at the bridge.
    original = re.sub(r"""(["'`])/scripts/""", lambda m: f"{m.group(1)}/comfy-bridge/{pack_id}/__web/scripts/", original)
    # Explicit global fetch calls go through the pack's fetch too (route redirection,
    # large uploads), unless the script defines its own fetch.
    if not re.search(r"\b(?:const|let|var|function|class)\s+fetch\b", original):
        original = re.sub(r"(?<![\w$.])(?:window|globalThis|self)\.fetch(?=\s*\()", "fetch", original)
    # Imports can only be added to ES modules: a classic script (a vendored library
    # loaded by <script src>) would stop parsing with an import statement.
    registry = re.compile(r"(?<![\w$.])(?:(?:window|globalThis|self)\s*\.\s*)?comfyAPI\b(?!\s*:)")
    # A script that reads window.comfyAPI is an extension module (ComfyUI imports it) even
    # without an import statement of its own.
    module = re.search(r"^\s*(?:import\s*[\w{*'\"]|export\s)", original, re.M) or registry.search(original)
    if not module:
        return original
    aliases = []
    for symbol, replacement in (("fetch", "bridgeFetch"), ("XMLHttpRequest", "BridgeXMLHttpRequest")):
        if (re.search(r"(?<![.\w$])" + symbol + r"\s*\(", original)
                and not re.search(r"\b(?:const|let|var|function|class)\s+" + symbol + r"\b|\bimport\b[^;\n]*\b" + symbol + r"\b", original)):
            aliases.append(f"{replacement} as {symbol}")
    prefixes = []
    if aliases:
        prefixes.append(f'import {{ {", ".join(aliases)} }} from "/comfy-bridge/{pack_id}/__web/scripts/transfer.js";\n')
    # Local lexical binding for LiteGraph. Explicit global access is
    # left to the minimal shared constants facade; never share the
    # per-pack registry through that facade.
    # Same for the other LiteGraph globals (LGraphCanvas.prototype patches, LGraphNode
    # subclasses ...): bound to the pack's facade, never to a shared window object.
    graph_symbols = []
    for symbol in ("LiteGraph", "LGraphCanvas", "LGraphNode", "LGraph", "LGraphGroup", "LLink"):
        if (re.search(r"(?<![.\w$])" + symbol + r"\b(?!\s*:)", original)
                and not re.search(r"\b(?:const|let|var|function|class)\s+" + symbol + r"\b|\bimport\b[^;\n]*\b"
                                  + symbol + r"\b", original)):
            graph_symbols.append(symbol)
    if graph_symbols:
        prefixes.append(f'import {{ {", ".join(graph_symbols)} }} from "/comfy-bridge/{pack_id}/__web/scripts/app.js";\n')
    callbacks = []
    for symbol, replacement in (("setTimeout", "scopedTimeout"), ("setInterval", "scopedInterval"),
                                ("queueMicrotask", "scopedMicrotask"), ("requestAnimationFrame", "scopedAnimationFrame")):
        if (re.search(r"(?<![.\w$])" + symbol + r"\s*\(", original)
                and not re.search(r"\b(?:const|let|var|function|class)\s+" + symbol + r"\b|\bimport\b[^;\n]*\b" + symbol + r"\b", original)):
            callbacks.append(f"{replacement} as {symbol}")
    if callbacks:
        prefixes.append(f'import {{ {", ".join(callbacks)} }} from "/comfy-bridge/{pack_id}/__web/scripts/app.js";\n')
    # The current ComfyUI frontend also exposes its modules as window.comfyAPI.<module>
    # (``const { app } = window.comfyAPI.app``): bind that to this pack's facade modules.
    if registry.search(original) and not re.search(r"\b(?:const|let|var|function|class)\s+comfyAPI\b", original):
        base = f"/comfy-bridge/{pack_id}/__web/scripts"
        names = ("app", "api", "utils", "ui", "widgets")
        prefixes.extend(f'import * as __bridge_{name} from "{base}/{name}.js";\n' for name in names)
        prefixes.append("const __bridgeComfyAPI = { " + ", ".join(f"{name}: __bridge_{name}" for name in names) + " };\n")
        original = registry.sub("__bridgeComfyAPI", original)
    return ''.join(prefixes) + original
