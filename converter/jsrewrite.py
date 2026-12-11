"""Loads the runtime's script rewriting (one implementation for conversion and serving)."""
import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "runtime" / "jsrewrite.py"
_SPEC = importlib.util.spec_from_file_location("_spaghui_bridge_jsrewrite", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
rewrite_script = _MODULE.rewrite_script
