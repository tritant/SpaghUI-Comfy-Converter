"""Describe and run a ComfyUI V1 node class as a native SpaghUI ``Node``.

The schema is read from the class at load time (``INPUT_TYPES`` is ordinary
Python executed inside SpaghUI, exactly as ComfyUI does at startup). Widgets
become native fields, sockets become native ports, and execution follows the
ComfyUI contract: lazy inputs with ``check_lazy_status``, hidden inputs,
list inputs/outputs, ``{"ui": ..., "result": ...}`` returns and OUTPUT_NODE.
"""
import hashlib
import inspect
import json
import logging
import math
import re
import traceback
import uuid

from local_nodes import _argument
from nodes import Node

from . import context
from .engines import ENGINES
from .open_inputs import open_inputs, open_type
from .values import ComfySeries, accepted_types, port_type, to_comfy, to_native

LOG = logging.getLogger("spaghui.comfy_bridge")
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
BATCH_TYPES = {"IMAGE", "MASK", "LATENT", "AUDIO"}
JS_SAFE = 2 ** 53 - 1
STATE_FIELD = "__comfy_state"
# ComfyUI's frontend caps random seeds so they stay exact in JavaScript.
SEED_RANDOM_MAX = 1125899906842624
SEED_MODES = ("fixed", "increment", "decrement", "randomize")


def kind_for(pack_id, class_type):
    slug = re.sub(r"[^a-z0-9]+", "_", class_type.lower()).strip("_") or "node"
    digest = hashlib.sha1(f"{pack_id}\0{class_type}".encode()).hexdigest()[:6]
    return f"{slug[:41]}_{digest}"


def _finite(value, fallback):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return fallback
    return max(-JS_SAFE, min(JS_SAFE, value))


class InputSpec:
    def __init__(self, name, raw, section):
        self.name = name
        self.section = section
        raw = raw if isinstance(raw, (list, tuple)) else (raw,)
        self.type = raw[0] if raw else "*"
        self.options = dict(raw[1]) if len(raw) > 1 and isinstance(raw[1], dict) else {}
        self.lazy = bool(self.options.get("lazy"))
        self.optional = section == "optional"
        self.force_input = bool(self.options.get("forceInput") or self.options.get("defaultInput"))
        if isinstance(self.type, str) and "," in self.type and not self.force_input:
            # V3 MultiType built around a widget (e.g. INT that also accepts FLOAT, or a COMBO that
            # also accepts STRING): keep the widget.
            first = self.type.split(",", 1)[0].strip()
            if (first in WIDGET_TYPES or first == "COMBO") and ("default" in self.options or "options" in self.options):
                self.type = first
        if self.type == "COMBO" and "options" in self.options:
            self.type = list(self.options["options"])
        self.is_combo = isinstance(self.type, (list, tuple))
        socketless = bool(self.options.get("socketless")) and not self.is_combo and self.type not in WIDGET_TYPES
        self.is_widget = (self.is_combo or self.type in WIDGET_TYPES or socketless) and not self.force_input
        # Widget-only V3 values (colour, bounding box, curve ...) are edited as text / JSON.
        self.json_widget = self.is_widget and socketless
        self.label = str(self.options.get("display_name") or name)

    @property
    def wide_integer(self):
        return self.type == "INT" and any(type(self.options.get(k)) is int and abs(self.options[k]) > JS_SAFE for k in ("min", "max", "default"))

    def integer_value(self, value):
        if type(value) is int:
            number = value
        elif isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
            number = int(value)
        elif isinstance(value, float) and math.isfinite(value) and value.is_integer() and abs(value) <= JS_SAFE:
            number = int(value)
        else:
            raise ValueError(f"Expected an exact integer for {self.label}")
        for key, op in (("min", max), ("max", min)):
            bound = self.options.get(key)
            if type(bound) is int:
                number = op(number, bound)
        return number

    @property
    def comfy_type(self):
        return "COMBO" if self.is_combo else str(self.type)

    def field(self):
        options = self.options
        if self.json_widget:
            default = options.get("default", "")
            return {"kind": "text", "label": self.label, "optional": False, "maximumLength": None,
                    "multiline": not isinstance(default, str),
                    "default": default if isinstance(default, str) else json.dumps(default)}
        if self.is_combo:
            choices = list(self.type)
            default = options.get("default", choices[0] if choices else "")
            if choices and default not in choices:
                default = choices[0]
            return {"kind": "select", "label": self.label, "default": default, "optional": False,
                    "options": [(item, str(item)) for item in choices]}
        # 64-bit INT contracts (ComfyUI's standard seed max 0xffffffffffffffff) keep a number field:
        # its range is clamped to JavaScript's exact integers, the backend still parses exact ints.
        if self.type in ("INT", "FLOAT"):
            integer = self.type == "INT"
            low = _finite(options.get("min"), None)
            high = _finite(options.get("max"), None)
            default = _finite(options.get("default", 0 if low is None or low <= 0 <= (high or 0) else low), 0)
            if low is not None and default < low:
                default = low
            if high is not None and default > high:
                default = high
            step = options.get("step", 1 if integer else 0.01)
            step = _finite(step, 1 if integer else 0.01) or (1 if integer else "any")
            return {"kind": "number", "label": self.label, "default": int(default) if integer else float(default),
                    "optional": False, "minimum": low, "maximum": high, "step": step}
        if self.type == "BOOLEAN":
            return {"kind": "boolean", "label": self.label, "default": bool(options.get("default", False)),
                    "optional": False}
        return {"kind": "text", "label": self.label, "default": str(options.get("default", "")), "optional": False,
                "multiline": bool(options.get("multiline")), "maximumLength": None}


class ClassSpec:
    def __init__(self, pack, class_type, cls, display_name):
        self.pack = pack
        self.class_type = class_type
        self.cls = cls
        self.display_name = display_name or getattr(cls, "DISPLAY_NAME", None) or class_type
        schema = cls.INPUT_TYPES()
        self.schema = schema
        self.inputs = []
        for section in ("required", "optional"):
            for name, raw in (schema.get(section) or {}).items():
                self.inputs.append(InputSpec(name, raw, section))
        # "Open" nodes accept sockets their JavaScript adds: derive them from the function's kwargs use.
        known = [spec.name for spec in self.inputs]
        self.open = open_type(schema.get("optional")) is not None
        self.inputs.extend(InputSpec(name, (kind,), section)
                           for name, kind, section in open_inputs(cls, schema, known))
        self.hidden = {name: str(kind[0] if isinstance(kind, (list, tuple)) else kind)
                       for name, kind in (schema.get("hidden") or {}).items()}
        self.return_types = tuple(getattr(cls, "RETURN_TYPES", ()) or ())
        names = getattr(cls, "RETURN_NAMES", None) or self.return_types
        self.return_names = tuple(str(item) for item in names)
        self.output_keys = tuple("out" if index == 0 else f"out_{index}" for index in range(len(self.return_types)))
        self.output_is_list = tuple(getattr(cls, "OUTPUT_IS_LIST", ()) or (False,) * len(self.return_types))
        self.input_is_list = bool(getattr(cls, "INPUT_IS_LIST", False))
        self.function = getattr(cls, "FUNCTION", None)
        if not self.function or not callable(getattr(cls, self.function, None)):
            raise ValueError(f"{class_type}: FUNCTION is missing or not callable.")
        self.output_node = bool(getattr(cls, "OUTPUT_NODE", False))
        fingerprint = getattr(cls, "fingerprint_inputs", None)
        self.volatile = (callable(getattr(cls, "IS_CHANGED", None)) or bool(getattr(cls, "NOT_IDEMPOTENT", False))
                         or (callable(fingerprint)
                             and not getattr(getattr(fingerprint, "__func__", fingerprint), "_bridge_default", False)))
        self.port_families = tuple(getattr(cls, "BRIDGE_PORT_FAMILIES", ()) or ())
        self.category = str(getattr(cls, "CATEGORY", "") or "ComfyUI")
        self.description = str(getattr(cls, "DESCRIPTION", "") or "")
        self.kind = kind_for(pack.pack_id, class_type)
        self.ports = [spec for spec in self.inputs if not spec.is_widget]
        self.widgets = [spec for spec in self.inputs if spec.is_widget]
        # In ComfyUI every widget can also take a link; SpaghUI shows it as a pin on the field row.
        self.widget_ports = [spec for spec in self.widgets if not spec.json_widget and not spec.options.get("socketless")]
        # ComfyUI adds a "control after generate" combo to seed widgets.
        names = {spec.name for spec in self.inputs}
        self.seed_controls = {}
        for spec in self.widgets:
            if spec.type == "INT" and (spec.options.get("control_after_generate")
                                       or spec.name in ("seed", "noise_seed")):
                control = "control_after_generate"
                if control in names or control in self.seed_controls.values():
                    control = f"control_after_generate_{spec.name}"
                self.seed_controls[spec.name] = control

    # ------------------------------------------------------------ description

    def object_info(self):
        """ComfyUI ``/object_info`` entry, used by the browser-side shims."""
        def jsonable(value):
            try:
                json.dumps(value)
                return value
            except TypeError:
                return str(value)
        required = {}
        optional = {}
        for spec in self.inputs:
            options = dict(spec.options)
            if spec.wide_integer:
                for key in ("min", "max", "default", "step"):
                    if type(options.get(key)) is int:
                        options[key] = str(options[key])
                options["bridge_wide_integer"] = True
            entry = [list(spec.type) if spec.is_combo else spec.type, jsonable(options)]
            (optional if spec.optional else required)[spec.name] = entry
        dynamic_combos = {}
        if hasattr(self.cls, '_bridge_info'):
            _, projection = self.cls._bridge_info()
            dynamic_combos = {group: {str(key): [flat for _, flat, _ in members] for key, members in details.items()}
                              for group, kind, details in projection.groups if kind == 'combo'}
        return {
            "spaghui_dynamic_combos": dynamic_combos,
            "spaghui_dynamic_slots": {group: details for group, kind, details in projection.groups if kind == 'slot'} if hasattr(self.cls, '_bridge_info') else {},
            "input": {"required": required, "optional": optional, "hidden": self.hidden},
            "input_order": {"required": [s.name for s in self.inputs if not s.optional],
                            "optional": [s.name for s in self.inputs if s.optional]},
            "output": list(self.return_types), "output_is_list": list(self.output_is_list),
            "output_name": list(self.return_names), "name": self.class_type,
            "display_name": self.display_name, "description": self.description,
            "python_module": "custom_nodes." + self.pack.pack_id, "category": self.category,
            "output_node": self.output_node, "spaghui_kind": self.kind,
            "spaghui_outputs": list(self.output_keys),
            "spaghui_seed_controls": dict(self.seed_controls),
            "spaghui_widget_ports": [spec.name for spec in self.widget_ports],
        }

    def node(self):
        fields = {}
        for spec in self.widgets:
            fields[spec.name] = spec.field()
            if spec.name in self.seed_controls:
                default = spec.options.get("control_after_generate")
                default = default if default in SEED_MODES else "randomize"
                fields[self.seed_controls[spec.name]] = {
                    "kind": "select", "label": "control_after_generate", "default": default, "optional": False,
                    "options": [(mode, mode) for mode in SEED_MODES]}
        fields[STATE_FIELD] = {"kind": "text", "label": "ComfyUI node state", "default": "", "optional": False,
                               "hidden": True, "maximumLength": None}
        ports = tuple((spec.name, spec.label) for spec in self.ports + self.widget_ports)
        port_types = {spec.name: port_type(spec.type) for spec in self.ports + self.widget_ports}
        accepted = {spec.name: accepted_types(spec.type) for spec in self.ports if accepted_types(spec.type)}
        members = self.family_members()
        # A required first socket of a growable family (prompt_1 + optional prompt_2..N) is optional for
        # SpaghUI so the family can grow and compact; the node still reports it when it is missing.
        optional = frozenset([spec.name for spec in self.ports if spec.optional or spec.name in members]
                             + [spec.name for spec in self.widget_ports])
        lazy = frozenset(spec.name for spec in self.ports if spec.lazy)
        outputs = tuple(zip(self.output_keys, self.return_names))
        output_types = {key: port_type(kind) for key, kind in zip(self.output_keys, self.return_types)}
        terminal = not self.return_types
        if terminal:
            # SpaghUI runs a terminal node through an output: a short status text.
            outputs, output_types = (("out", "Status"),), {"out": "text"}
        pattern = dynamic_port_pattern(sorted(members), self.port_families)
        extra = {}
        if pattern and "compact_dynamic_ports" in getattr(Node, "__dataclass_fields__", {}):
            # SpaghUI with input compaction: removing a cable in a numbered family closes the gap.
            extra["compact_dynamic_ports"] = True
        # ComfyUI's multiline widgets fill the node: SpaghUI's text-editor layout does the same
        # (large text boxes that grow when the node is resized). Internal JSON/config text
        # fields, hidden by the pack's own UI, do not count.
        if any(spec.field().get("multiline") for spec in self.widgets
               if not spec.json_widget and not spec.name.endswith(("_json", "_config"))):
            extra["editor"] = "text"
        if self.seed_controls and "prepare_queue" in getattr(Node, "__dataclass_fields__", {}):
            # SpaghUI advances queue controls on the snapshot of each queued run and shows the new value.
            extra["prepare_queue"] = self.next_seeds
        return Node(self.display_name, "◆", self.category, self.process, ports=ports, fields=fields,
                    terminal=terminal, outputs=outputs, port_types=port_types, output_types=output_types,
                    accepted_port_types=accepted, optional_ports=optional, preserve_mode=True,
                    description=self.description or f"ComfyUI node {self.class_type} ({self.pack.manifest['name']}).",
                    group=self.pack.manifest["name"], lazy_ports=lazy, collects=True,
                    run_target=self.output_node and not terminal, volatile=self.volatile,
                    uses_checkpoint=True, uses_node_context=True, preserve_color_model=True,
                    dynamic_port_pattern=pattern, **extra)

    def next_seeds(self, params):
        import secrets
        changes = {}
        for name, control in self.seed_controls.items():
            mode = params.get(control, "randomize")
            if mode not in ("increment", "decrement", "randomize"):
                continue
            spec = next(item for item in self.widgets if item.name == name)
            field = spec.field()
            low = int(field["minimum"]) if field["minimum"] is not None else 0
            high = int(field["maximum"]) if field["maximum"] is not None else SEED_RANDOM_MAX
            try:
                raw_value = params.get(name, field["default"])
                value = spec.integer_value(raw_value) if spec.wide_integer else int(raw_value)
            except (TypeError, ValueError):
                value = int(field["default"])
            if mode == "randomize":
                top = min(high, max(low, SEED_RANDOM_MAX))
                value = low + secrets.randbelow(top - low + 1) if top >= low else low
            else:
                raw_step = field["step"]
                step = int(raw_step) if isinstance(raw_step, (int, float)) and raw_step >= 1 else 1
                value += step if mode == "increment" else -step
            value = max(low, min(high, value))
            changes[name] = value
        return changes

    def family_members(self):
        """Socket names of growable numbered families (optional ones, plus a required first member)."""
        optional = [spec.name for spec in self.ports if spec.optional]
        prefixes = {match[1] for name in optional if (match := re.fullmatch(r"(.*?[A-Za-z])_(\d+)", name))}
        names = set(optional)
        for spec in self.ports:
            match = re.fullmatch(r"(.*?[A-Za-z])_(\d+)", spec.name)
            if not spec.optional and match and match[1] in prefixes and int(match[2]) <= 1:
                names.add(spec.name)
        pattern = dynamic_port_pattern(sorted(names), self.port_families)
        if not pattern:
            return set()
        compiled = re.compile(pattern.replace("(?<", "(?P<"))
        return {name for name in names if compiled.fullmatch(name)}

    # ------------------------------------------------------------ execution

    def _widget_value(self, spec, params):
        field = spec.field()
        value = params.get(spec.name, field["default"])
        if spec.wide_integer:
            return spec.integer_value(value)
        if field["kind"] == "number" and isinstance(value, bool):
            value = field["default"]
        value = _argument(field, value)
        if spec.json_widget and not isinstance(spec.options.get("default", ""), str):
            try:
                parsed = json.loads(value)
                choices = spec.options.get('bridge_multicombo_choices')
            except (TypeError, ValueError):
                raise ValueError(f"Invalid JSON for {spec.label}")
            if choices is not None and (not isinstance(parsed, list) or any(item not in choices for item in parsed)):
                raise ValueError(f"Invalid MultiCombo selection for {spec.label}")
            return parsed
        if spec.type == "INT":
            return int(round(value))
        if spec.type == "FLOAT":
            return float(value)
        return value

    def _hidden_values(self, execution):
        values = {}
        for name, kind in self.hidden.items():
            if kind == "UNIQUE_ID":
                values[name] = execution.node_id
            elif kind == "PROMPT":
                values[name] = comfy_prompt(execution)
            elif kind == "EXTRA_PNGINFO":
                workflow = execution.workflow() if callable(execution.workflow) else None
                values[name] = {"workflow": workflow} if workflow is not None else {}
            elif kind in ("DYNPROMPT", "AUTH_TOKEN_COMFY_ORG", "API_KEY_COMFY_ORG"):
                values[name] = None
            else:
                values[name] = None
        return values

    def process(self, params, *linked, checkpoint=None, node_context=None):
        from execution import RunStopped
        import media_files
        node_id = node_context.url.split("/", 4)[4] if node_context is not None else "0"
        namespace = node_context.url.split("/", 4)[3] if node_context is not None else None
        execution = context.Execution(self.pack, node_id, self.class_type, checkpoint,
                                      media_files.embedded_workflow(), prompt_id=uuid.uuid4().hex, workflow_id=namespace)
        token = context.enter(execution)
        events = self.pack.events
        events.publish("executing", {"node": node_id, "display_node": node_id, "prompt_id": execution.prompt_id})
        try:
            import torch
            with torch.inference_mode():
                outputs, ui = self._run(params, linked, execution)
            if ui:
                events.publish("executed", {"node": node_id, "display_node": node_id, "output": ui,
                                            "prompt_id": execution.prompt_id})
            events.publish("execution_success", {"prompt_id": execution.prompt_id, "node": node_id,
                                                 "scope": "node"})
            return outputs
        except (RunStopped, context.InterruptProcessingException) as exc:
            events.publish("execution_interrupted", {"prompt_id": execution.prompt_id, "node_id": node_id,
                                                     "node_type": self.class_type})
            if isinstance(exc, RunStopped):
                raise
            raise RunStopped() from exc
        except Exception as exc:
            LOG.error("ComfyUI node %s [%s] failed:\n%s", self.class_type, node_id, traceback.format_exc())
            events.publish("execution_error", {"prompt_id": execution.prompt_id, "node_id": node_id,
                                               "node_type": self.class_type, "exception_message": str(exc),
                                               "exception_type": type(exc).__name__})
            if isinstance(exc, (ValueError, RuntimeError, OSError)):
                raise
            raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            execution.extras.pop('h3_cpu_dit', None)
            context.leave(token)

    def _run(self, params, linked, execution):
        from graph_values import Series
        extra = tuple(linked[len(self.ports):]) + (None,) * len(self.widget_ports)
        linked_widgets = dict(zip((spec.name for spec in self.widget_ports), extra))
        linked = linked[:len(self.ports)]
        port_values = dict(zip((spec.name for spec in self.ports), linked, strict=True))
        lazy_names = {spec.name for spec in self.ports if spec.lazy}
        by_name = {spec.name: spec for spec in self.ports}
        lazy_pending = {name: value for name, value in port_values.items() if name in lazy_names and callable(value)}
        types = {spec.name: spec.comfy_type for spec in self.inputs}
        series_inputs = set()
        kwargs = {spec.name: self._widget_value(spec, params) for spec in self.widgets}
        linked_widget_names = set()
        for spec in self.widget_ports:
            value = linked_widgets.get(spec.name)
            if value is None:
                continue
            linked_widget_names.add(spec.name)
            if isinstance(value, Series):
                items = [self._linked_widget_value(spec, item) for item in value]
                if self.input_is_list:
                    kwargs[spec.name] = items
                else:
                    kwargs[spec.name] = items
                    series_inputs.add(spec.name)
            else:
                kwargs[spec.name] = self._linked_widget_value(spec, value)
                if self.input_is_list:
                    kwargs[spec.name] = [kwargs[spec.name]]

        def accept(name, value):
            if value is None:
                kwargs[name] = None
                return
            spec = by_name[name]
            if isinstance(value, Series) and spec.comfy_type not in ("IMAGE", "MASK") and not self.input_is_list:
                series_inputs.add(name)
            kwargs[name] = self._convert_input(value, spec)

        for spec in self.ports:
            if spec.name not in lazy_pending and port_values.get(spec.name) is not None:
                accept(spec.name, port_values[spec.name])
            elif not spec.optional and not spec.lazy and port_values.get(spec.name) is None:
                raise ValueError(f"Connect the “{spec.label}” input.")
        if self.open:
            # Widgets that the pack's scripts added (not declared in INPUT_TYPES) reach an open
            # node like in ComfyUI, which queues every serialized widget value.
            try:
                js_widgets = json.loads(params.get(STATE_FIELD) or "{}").get("extra") or {}
            except (TypeError, ValueError, AttributeError):
                js_widgets = {}
            declared = {spec.name for spec in self.inputs} | set(self.hidden)
            for name, value in js_widgets.items():
                if isinstance(name, str) and name not in declared and name not in kwargs:
                    kwargs[name] = value
        kwargs.update(self._hidden_values(execution))
        instance = self.pack.instance(self.class_type, execution.node_id, execution.workflow_id)
        check = getattr(instance, "check_lazy_status", None)
        while lazy_pending:
            if check is None:
                needed = list(lazy_pending)
            else:
                probe = {**kwargs, **{name: None for name in lazy_pending}}
                needed = [name for name in (_call(check, probe) or []) if name in lazy_pending]
            if not needed:
                break
            for name in needed:
                accept(name, lazy_pending.pop(name)())
        for name in lazy_pending:
            kwargs[name] = None
        function = getattr(instance, self.function)
        result, force_list = self._call_function(function, kwargs, series_inputs, linked_widget_names, instance=instance)
        ui = {}
        if isinstance(result, dict):
            ui = result.get("ui") or {}
            # A UI-only result (a preview mode of a node that also has outputs) leaves them empty,
            # as in ComfyUI.
            result = result.get("result", (None,) * len(self.return_types))
        if result is None:
            result = ()
        if not isinstance(result, (tuple, list)):
            result = (result,)
        if self.return_types and len(result) < len(self.return_types):
            # ComfyUI does not check the count: outputs the node did not return stay empty.
            result = tuple(result) + (None,) * (len(self.return_types) - len(result))
        outputs = {}
        if not self.return_types:
            saved = sum(len(value) for value in ui.values() if isinstance(value, (list, tuple))) if ui else 0
            outputs["out"] = f"{self.display_name}: done" + (f" ({saved} result(s))" if saved else "")
        for index, (key, kind) in enumerate(zip(self.output_keys, self.return_types)):
            value = result[index]
            is_list = force_list or (index < len(self.output_is_list) and self.output_is_list[index])
            if is_list and isinstance(value, (list, tuple)):
                converted = [to_native(item, kind, ENGINES) for item in value]
                outputs[key] = ComfySeries(len(converted), converted.__getitem__, None)
            else:
                outputs[key] = to_native(value, kind, ENGINES)
        return outputs, ui

    def _linked_widget_value(self, spec, value):
        """A value arriving on a widget's socket, shaped like the widget's own value."""
        if spec.is_combo:
            value = to_comfy(value, "STRING", ENGINES)
            for choice in spec.type:
                if choice == value or str(choice) == str(value):
                    return choice
            return value
        value = to_comfy(value, spec.comfy_type, ENGINES)
        try:
            if spec.type == "INT":
                if spec.wide_integer:
                    return spec.integer_value(value)
                if isinstance(value, str) and re.fullmatch(r'[+-]?\d+', value.strip()):
                    return int(value)
                return int(value) if isinstance(value, int) else int(round(float(value)))
            if spec.type == "FLOAT":
                return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"“{spec.label}” needs a number, got {value!r}.") from exc
        if spec.type == "BOOLEAN":
            return value.strip().lower() not in ("", "0", "false", "no", "off") if isinstance(value, str) else bool(value)
        if spec.type == "STRING" and not isinstance(value, str):
            return "" if value is None else str(value)
        return value

    def _convert_input(self, value, spec):
        comfy_type = spec.comfy_type
        if self.input_is_list:
            from graph_values import Series
            if isinstance(value, Series) and comfy_type not in ("IMAGE", "MASK"):
                return [to_comfy(item, comfy_type, ENGINES) for item in value]
            return [to_comfy(value, comfy_type, ENGINES)]
        return to_comfy(value, comfy_type, ENGINES)

    # ComfyUI type reported to VALIDATE_INPUTS(input_types) for a native SpaghUI producer.
    _NATIVE_COMFY = {"image": "IMAGE", "audio": "AUDIO", "video": "VIDEO", "latent": "LATENT",
                     "conditioning": "CONDITIONING", "diffusion_model": "MODEL", "text_encoder": "CLIP",
                     "vae": "VAE", "text": "STRING", "boolean": "BOOLEAN"}

    @classmethod
    def _value_type(cls, value):
        """Best ComfyUI type for a value whose producer contract is unknown ("*" when unsure)."""
        if isinstance(value, bool):
            return "BOOLEAN"
        if isinstance(value, int):
            return "INT"
        if isinstance(value, float):
            return "FLOAT"
        if isinstance(value, str):
            return "STRING"
        return "*"

    def _validation_types(self, kwargs=None):
        kwargs = kwargs or {}
        execution = context.current()
        if execution is not None and 'expansion_types' in execution.extras:
            return dict(execution.extras['expansion_types'])
        workflow = execution.workflow() if execution is not None and callable(execution.workflow) else None
        if not isinstance(workflow, dict):
            # No graph snapshot: describe the connectable inputs from their values, like ComfyUI
            # would for "*" sockets, instead of refusing to run.
            return {spec.name: self._value_type(kwargs.get(spec.name)) for spec in self.ports
                    if kwargs.get(spec.name) is not None}
        indexed = {str(n.get('id')):n for n in workflow.get('nodes', [])}
        node = indexed.get(str(execution.node_id), {})
        specs = {spec.kind:spec for spec in self.pack.specs.values()}
        import sys
        from nodes import NODE_PACKAGES
        for module in set(NODE_PACKAGES.values()):
            foreign = sys.modules.get(module.__name__ + '._compat._pack')
            state = getattr(foreign, '_STATE', None)
            if state is not None:
                specs.update({spec.kind: spec for spec in state.specs.values()})
        catalog = getattr(sys.modules.get('spaghui_app.server'), 'CATALOG', {}) or {}
        result = {}
        for name, reference in (node.get('inputs') or {}).items():
            if reference is None: continue
            if isinstance(reference,str): origin,port=reference,'out'
            elif isinstance(reference,dict): origin,port=reference.get('node'),reference.get('port','out')
            elif isinstance(reference,(tuple,list)) and len(reference)>=2: origin,port=reference[:2]
            else:
                result[name] = '*'
                continue
            kind = indexed.get(str(origin),{}).get('type')
            producer = specs.get(kind)
            if producer is not None and port in producer.output_keys:
                result[name] = producer.return_types[producer.output_keys.index(port)]
                continue
            # Native SpaghUI producer: translate its port type; numbers take the value's type.
            native = catalog.get(kind)
            native_type = native.output_types.get(port, "image") if native is not None else None
            if native_type == "number":
                result[name] = self._value_type(kwargs.get(name))
            else:
                result[name] = self._NATIVE_COMFY.get(native_type, '*')
        return result

    def _validate(self, instance, kwargs):
        validator = getattr(instance, 'VALIDATE_INPUTS', None)
        if callable(validator):
            args = dict(kwargs)
            if 'input_types' in inspect.signature(validator).parameters:
                args['input_types'] = self._validation_types(kwargs)
            result = _call(validator, args)
        else:
            validator = getattr(instance, 'validate_inputs', None)
            if not callable(validator) or getattr(getattr(validator, '__func__', validator), '_bridge_default', False):
                return
            if hasattr(self.cls, '_bridge_info'):
                schema, projection = self.cls._bridge_info()
                values = projection.regroup({k:v for k,v in kwargs.items() if k not in projection.hidden}, input_is_list=schema.is_input_list)
            else:
                values = kwargs
            result = _call(validator, values)
        if result is not True:
            raise ValueError(f'{self.class_type}: input validation failed: {result}')

    def _call_function(self, function, kwargs, series_inputs, linked_widget_names=(), instance=None):
        def invoke(values):
            if instance is not None:
                self._validate(instance, values)
            result = _call(function, values)
            from .expansion import resolve_expansion
            return resolve_expansion(self, result)
        if self.input_is_list:
            linked = linked_widget_names
            for spec in self.widgets:
                if spec.name not in linked:
                    kwargs[spec.name] = [kwargs[spec.name]]
            for name in self.hidden:
                kwargs[name] = [kwargs.get(name)]
            return invoke(kwargs), False
        if not series_inputs:
            return invoke(kwargs), False
        lengths = {name:len(kwargs[name]) for name in series_inputs}
        length = max(lengths.values())
        if length and not all(lengths.values()):
            raise ValueError(f'{self.class_type}: cannot map an empty input list alongside nonempty lists.')
        results, ui = [], {}
        for index in range(length):
            item = dict(kwargs)
            for name in series_inputs:
                item[name] = kwargs[name][min(index, len(kwargs[name]) - 1)]
            entry = invoke(item)
            if isinstance(entry, dict):
                for key, value in (entry.get('ui') or {}).items():
                    ui.setdefault(key, []).extend(value if isinstance(value, (list, tuple)) else [value])
                entry = entry.get('result', ())
            if entry is None:
                entry = ()
            elif not isinstance(entry, (tuple,list)):
                entry = (entry,)
            if len(entry) < len(self.return_types):
                raise ValueError(f'{self.class_type}: incomplete result at list item {index}.')
            results.append(entry)
        merged = []
        for position in range(len(self.return_types)):
            items = [entry[position] for entry in results]
            if position < len(self.output_is_list) and self.output_is_list[position]:
                items = [element for item in items for element in (item if isinstance(item, (list, tuple)) else [item])]
            merged.append(items)
        return {'result':tuple(merged), 'ui':ui}, True


def dynamic_port_pattern(names, prefixes=()):
    """Growable socket families (``image_1..image_N``) as SpaghUI's named-group port pattern.

    ComfyUI frontends usually reveal numbered optional sockets one at a time;
    SpaghUI does the same natively for ports matching ``dynamicPortPattern``.
    Families sharing indices with a longer prefix (``ref_video_N``,
    ``ref_video_fps_N``, ``ref_video_audio_N``) grow together.
    """
    if prefixes:
        # Declared families (V3 Autogrow): ``<prefix><index>`` socket names.
        group = "|".join(re.escape(item) for item in sorted(prefixes, key=len, reverse=True))
        return f"^(?<group>{group})(?<index>\\d+)$"
    families = {}
    for name in names:
        match = re.fullmatch(r"(.*?[A-Za-z])_(\d+)", name)
        if match:
            families.setdefault(match[1], set()).add(int(match[2]))
    groups = {}
    for prefix, indices in families.items():
        ordered = sorted(indices)
        if len(ordered) >= 2 and ordered[0] <= 1 and ordered == list(range(ordered[0], ordered[0] + len(ordered))):
            groups[prefix] = tuple(ordered)
    if not groups:
        return None
    owners, suffixes = [], set()
    for prefix in sorted(groups, key=len):
        owner = next((other for other in owners if prefix.startswith(other + "_") and groups[other] == groups[prefix]),
                     None)
        if owner is None:
            owners.append(prefix)
        else:
            suffixes.add(prefix[len(owner):])
    group = "|".join(re.escape(item) for item in sorted(owners, key=len, reverse=True))
    tail = (f"(?<companion>{'|'.join(re.escape(item) for item in sorted(suffixes, key=len, reverse=True))})?"
            if suffixes else "")
    return f"^(?<group>{group}){tail}_(?<index>\\d+)$"


def _call(function, kwargs):
    """Call a node function with the arguments it declares; ``async def`` functions are awaited."""
    signature = inspect.signature(function)
    if not any(item.kind == item.VAR_KEYWORD for item in signature.parameters.values()):
        kwargs = {name: value for name, value in kwargs.items() if name in signature.parameters}
    result = function(**kwargs)
    if inspect.isawaitable(result):
        from .v3 import await_value
        result = await_value(result)
    return result


def comfy_prompt(execution):
    """Project the running SpaghUI workflow to a ComfyUI API prompt dictionary."""
    workflow = execution.workflow() if callable(execution.workflow) else None
    if not isinstance(workflow, dict):
        return {}
    pack = execution.pack
    by_kind = {spec.kind: spec for spec in pack.specs.values()}
    prompt = {}

    def link(reference):
        if isinstance(reference, str):
            return reference, "out"
        if isinstance(reference, dict):
            return reference.get("node"), reference.get("port", "out")
        if isinstance(reference, (list, tuple)) and len(reference) >= 2:
            return reference[0], reference[1]
        return None, None

    for node in workflow.get("nodes", []):
        kind = node.get("type")
        spec = by_kind.get(kind)
        inputs = dict(node.get("params", {}))
        inputs.pop(STATE_FIELD, None)
        for control in (spec.seed_controls.values() if spec is not None else ()):
            inputs.pop(control, None)
        for port, reference in (node.get("inputs") or {}).items():
            source, output = link(reference)
            if source is None:
                continue
            source_node = next((item for item in workflow.get("nodes", []) if item.get("id") == source), None)
            source_spec = by_kind.get(source_node.get("type")) if source_node else None
            if source_spec is not None and output in source_spec.output_keys:
                index = source_spec.output_keys.index(output)
            else:
                index = 0 if output in (None, "out") else output
            inputs[port] = [str(source), index]
        prompt[str(node.get("id"))] = {"class_type": spec.class_type if spec else kind, "inputs": inputs,
                                       "_meta": {"title": spec.display_name if spec else kind}}
    return prompt
