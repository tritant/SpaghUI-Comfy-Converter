"""Non-blocking compatibility report: which ComfyUI host APIs a pack uses and which are bridged.

The pack is read with ``ast`` (never executed). The names it uses are then checked against
the bridge's shims by importing them in a separate process (``probe.py``).

The pack is never refused because of this report: missing APIs only fail if and
when the code path that uses them runs, with an explicit error. The report
tells the user in advance which features are likely to work.
"""
import ast
import json
from collections import defaultdict
from pathlib import Path
import re

HOST_ROOTS = {"comfy", "comfy_api", "comfy_execution", "folder_paths", "server", "nodes", "node_helpers",
              "latent_preview", "execution", "comfy_extras", "aiohttp"}
JS_IMPORT = re.compile(r"""(?:import|from)\s*(?:[^'"]*?from\s*)?['"]([^'"]+)['"]""")


def _attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return list(reversed(parts))
    return None


# ComfyUI APIs set aside on purpose, reported apart from what is missing.
DEFERRED = {
    "comfy.ldm.wan.model_vsr": "RelayVSR: waits for native WAN support in SpaghUI",
    "comfy.sd.load_diffusion_model": "RelayVSR: waits for native WAN support in SpaghUI",
}


def _deferred(dotted):
    for prefix, reason in DEFERRED.items():
        if dotted == prefix or dotted.startswith(prefix + "."):
            return reason
    return None


def _spaghui_root(runtime):
    """SpaghUI's folder when known (converter running inside SpaghUI, or SpaghUI's CLI layout)."""
    try:
        from app_paths import PROJECT_ROOT
        return Path(PROJECT_ROOT)
    except Exception:
        pass
    for parent in Path(runtime).resolve().parents:
        if (parent / "spaghui_app").is_dir() and (parent / "app.py").is_file():
            return parent
    return None


def resolve_names(runtime, names):
    """Status of each ComfyUI name against the shims: ok, missing, not_bridged, deferred, unknown.

    The pack is only read (AST); the shims, which are this converter's own code, are
    imported for real in a separate process, so the answer is exact rather than guessed."""
    import os
    import subprocess
    import sys
    result = {}
    todo = []
    for name in sorted(set(names)):
        reason = _deferred(name)
        if reason:
            result[name] = {"status": "deferred", "reason": reason}
        else:
            todo.append(name)
    if not todo:
        return result
    root = _spaghui_root(runtime)
    command = [sys.executable, "-I", "-B", str(Path(__file__).with_name("probe.py")), str(Path(runtime).resolve()),
               str(root) if root else ""]
    try:
        completed = subprocess.run(command, input=json.dumps(todo), capture_output=True, text=True, timeout=180,
                                   cwd=str(root) if root else None,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
        lines = [line for line in completed.stdout.splitlines() if line.strip()]
        answers = json.loads(lines[-1]) if lines else {}
        error = (completed.stderr or "").strip().splitlines()[-1:] if not answers else []
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        answers, error = {}, [str(exc)]
    for name in todo:
        status, reason = answers.get(name) or ["unknown", "probe failed: " + (error[0] if error else "no answer")]
        result[name] = {"status": status, "reason": reason}
    return result


def analyze(root, runtime, scripts=(), pack_id=None):
    locations = defaultdict(list)
    external = defaultdict(list)
    guarded_names = set()

    def record(dotted, place, optional=False):
        used.add(dotted)
        locations[dotted].append(place)
        if optional:
            guarded_names.add(dotted)
    used = set()
    classes = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if any(part in {"tests", "test", "__pycache__", ".git"} for part in path.relative_to(root).parts):
            continue
        try:
            tree = ast.parse(path.read_text("utf-8", errors="replace"))
        except SyntaxError as exc:
            missing["<syntax>"].append(f"{relative}:{exc.lineno}")
            continue
        aliases = {}
        guarded = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                for statement in node.body:
                    for inner in ast.walk(statement):
                        if isinstance(inner, (ast.Import, ast.ImportFrom)):
                            guarded.add(id(inner))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_name = alias.name.split(".")[0]
                    if root_name not in HOST_ROOTS:
                        external[root_name].append(f"{relative}:{node.lineno}")
                        continue
                    if alias.asname:
                        aliases[alias.asname] = alias.name
                    else:
                        aliases[root_name] = root_name
                    record(alias.name, f"{relative}:{node.lineno}", id(node) in guarded)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root_name = node.module.split(".")[0]
                if root_name not in HOST_ROOTS:
                    external[root_name].append(f"{relative}:{node.lineno}")
                    continue
                for alias in node.names:
                    dotted = f"{node.module}.{alias.name}"
                    aliases[alias.asname or alias.name] = dotted
                    record(dotted, f"{relative}:{node.lineno}", id(node) in guarded)
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in {"INPUT_TYPES", "define_schema"}:
                        classes.append(f"{relative}:{node.name}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and not isinstance(getattr(node, "ctx", None), ast.Store):
                chain = _attribute_chain(node)
                if not chain or chain[0] not in aliases:
                    continue
                dotted = ".".join([aliases[chain[0]], *chain[1:]])
                if not dotted.split(".")[0] in HOST_ROOTS:
                    continue
                record(dotted, f"{relative}:{node.lineno}")
    statuses = resolve_names(runtime, used)
    missing = defaultdict(list)
    deferred = defaultdict(list)
    optional_modules = defaultdict(list)
    for name, info in statuses.items():
        if info["status"] in ("missing", "not_bridged"):
            (optional_modules if name in guarded_names else missing)[name].extend(locations[name])
        elif info["status"] == "deferred":
            deferred[name].extend(locations[name])
    # Report a missing API once: comfy.x.Y also covers comfy.x.Y.z.
    def collapse(found):
        result = {}
        for key in sorted(found, key=len):
            if not any(key.startswith(other + ".") for other in result):
                result[key] = sorted(set(found[key]))[:12]
        return result
    collapsed = collapse(missing)
    web = {"scripts": [], "unresolved_imports": [], "limitations": [
        "The graph facade only observes nodes exposed by native editor contexts.",
        "Creating/removing nodes and disconnecting native cables are not implemented.",
        "Workflow serialization is partial; direct ComfyUI graph import is unsupported.",
        "Global LiteGraph compatibility and deferred/asynchronous listeners are not fully isolated.",
        "JavaScript imports/member references do not establish functional parity."], "known_calls": []}
    known_calls = {"app.loadGraphData":"unsupported", "app.queuePrompt":"unsupported", "api.queuePrompt":"unsupported", "app.clean":"partial", "app.refreshComboInNodes":"partial", "app.graphToPrompt":"partial", "app.serializeGraph":"partial", "app.canvas.setDirty":"partial", "app.canvas.selectNode":"partial"}
    provided_web = {"scripts/app.js", "scripts/api.js", "scripts/widgets.js", "scripts/ui.js", "scripts/utils.js", "scripts/transfer.js"}
    for script in scripts:
        script = Path(script)
        web["scripts"].append(script.name)
        try:
            text = script.read_text("utf-8", errors="replace")
        except OSError:
            continue
        for name, status in known_calls.items():
            if re.search(r"(?<![.\w$])"+re.escape(name)+r"\s*\(",text):
                web["known_calls"].append({"api":name,"status":status,"script":script.name})
        for specifier in JS_IMPORT.findall(text):
            if "/scripts/" in specifier:
                tail = "scripts/" + specifier.split("/scripts/", 1)[1]
                if tail not in provided_web or (specifier.startswith("/") and specifier != f"/comfy-bridge/{pack_id}/__web/{tail}"):
                    web["unresolved_imports"].append(f"{script.name}: {specifier}")
    requirements = []
    if (root / "requirements.txt").is_file():
        requirements = [line.strip() for line in (root / "requirements.txt").read_text("utf-8").splitlines()
                        if line.strip() and not line.startswith("#")]
    return {
        "node_classes_found": classes,
        "api_status": {key:{**value,"locations":sorted(set(locations[key]))[:12]} for key,value in sorted(statuses.items())},
        "external_imports": {key:sorted(set(value))[:12] for key,value in sorted(external.items())},
        "analysis_limitations": ["The pack is read, never executed: dynamic imports and getattr() are not seen.",
                                 "\"ok\" means the name exists in the bridge, not that every option behaves like ComfyUI.",
                                 "Converted packs execute trusted upstream Python and JavaScript with application permissions; not a sandbox."],
        "host_apis_used": len(used),
        "host_apis_missing": collapsed,
        "host_apis_deferred": {key: {"reason": statuses[key]["reason"], "locations": places}
                               for key, places in collapse(deferred).items()},
        "optional_host_modules_unavailable": {key: sorted(set(value))[:6] for key, value in optional_modules.items()},
        "web": web,
        "python_requirements": requirements,
    }


def markdown(result):
    manifest = result["manifest"]
    lines = [f"# {manifest['name']} — SpaghUI conversion", "",
             f"Converted with the SpaghUI Comfy converter {manifest['converter']} from `{manifest['source_folder']}` "
             f"(version {manifest['version']}).", "",
             "The original ComfyUI code is in `source/`, unchanged. `_compat/` is a private compatibility runtime "
             "used only by this pack. No ComfyUI installation is needed.", "",
             "## Install", "",
             f"Copy the `{result['folder']}` folder into SpaghUI's `data/custom_nodes/`, enable it in the Custom "
             "Nodes Manager and restart SpaghUI.", ""]
    lines += ["## ComfyUI APIs used by the pack", "",
              "The pack's code is read (never executed); each ComfyUI name it uses is checked against this "
              "bridge by importing the bridge itself.", ""]
    counts = {}
    for info in result.get('api_status', {}).values():
        counts[info['status']] = counts.get(info['status'], 0) + 1
    lines.append(" · ".join(f"{key}: {value}" for key, value in sorted(counts.items())) or "None.")
    lines.append("")
    for name, info in result.get('api_status', {}).items():
        if info['status'] == 'unknown':
            lines.append(f"- `{name}` — unknown: {info['reason']}")
    if result.get("host_apis_deferred"):
        lines += ["", "## Deferred on purpose", ""]
        for api, info in result["host_apis_deferred"].items():
            lines.append(f"- `{api}` — {info['reason']} ({', '.join(info['locations'][:3])})")
    lines += ["", "Actual loaded nodes and diagnostics: `/comfy-bridge/" + manifest['pack_id'] + "/__bridge/manifest`.", ""]
    if result["python_requirements"]:
        lines += ["## Python requirements of the original pack", "",
                  "Install them in SpaghUI's environment if the nodes that need them are used:", ""]
        lines += [f"- `{item}`" for item in result["python_requirements"]] + [""]
    lines += ["## ComfyUI APIs without a SpaghUI equivalent yet", ""]
    if result["host_apis_missing"]:
        lines += ["These findings are diagnostic, not blocking at conversion time. Missing imports may prevent registration; missing calls may fail at execution.", ""]
        for api, places in result["host_apis_missing"].items():
            lines.append(f"- `{api}` — {', '.join(places[:4])}{' …' if len(places) > 4 else ''}")
    else:
        lines.append("None detected statically.")
    lines.append("")
    lines += ["## Frontend limitations", ""] + ["- "+item for item in result['web']['limitations']] + [""]
    for entry in result['web']['known_calls']:
        lines.append(f"- `{entry['api']}` in `{entry['script']}` — {entry['status']} (textual detection).")
    if result["web"]["unresolved_imports"]:
        lines += ["## Frontend imports not provided", ""]
        lines += [f"- `{item}`" for item in result["web"]["unresolved_imports"]] + [""]
    return "\n".join(lines)
