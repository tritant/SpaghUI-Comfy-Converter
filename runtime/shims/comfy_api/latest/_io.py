"""ComfyUI V3 node schema (``comfy_api.latest.io``), written for the SpaghUI bridge.

A V3 node declares a ``Schema`` and a classmethod ``execute``. The bridge already runs
V1 nodes, so every ``ComfyNode`` subclass also exposes the V1 attributes
(``INPUT_TYPES``, ``RETURN_TYPES``, ``FUNCTION`` ...), computed from its schema, and a
V1 entry point that rebuilds the V3 call: hidden values on ``cls.hidden``, dynamic
inputs (Autogrow, DynamicCombo) regrouped into nested dictionaries, ``NodeOutput``
normalized to a V1 result.
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import threading
from abc import ABCMeta
from enum import Enum
from typing import Any

from ....bridge_errors import NotBridged


def _prune(values):
    return {key: value for key, value in values.items() if value is not None}


def _enum_value(value):
    return value.value if isinstance(value, Enum) else value


class FolderType(str, Enum):
    input = "input"
    output = "output"
    temp = "temp"


class UploadType(str, Enum):
    image = "image_upload"
    audio = "audio_upload"
    video = "video_upload"
    model = "file_upload"


class NumberDisplay(str, Enum):
    number = "number"
    slider = "slider"
    gradient_slider = "gradientslider"


class ControlAfterGenerate(str, Enum):
    fixed = "fixed"
    increment = "increment"
    decrement = "decrement"
    randomize = "randomize"


class RemoteOptions:
    def __init__(self, route=None, refresh_button=None, control_after_refresh=None, timeout=None,
                 max_retries=None, refresh=None, **extra):
        self.values = _prune({"route": route, "refresh_button": refresh_button,
                              "control_after_refresh": control_after_refresh, "timeout": timeout,
                              "max_retries": max_retries, "refresh": refresh, **extra})

    def as_dict(self):
        return dict(self.values)


# ----------------------------------------------------------------------------- inputs / outputs


class _ComfyType:
    io_type = None
    Type = Any


class _IO:
    Parent = None

    @property
    def io_type(self):
        return self.Parent.io_type if self.Parent is not None else "*"

    @property
    def Type(self):  # noqa: N802
        return self.Parent.Type if self.Parent is not None else Any

    def validate(self):
        return None


class Input(_IO):
    def __init__(self, id, display_name=None, optional=False, tooltip=None, lazy=None, extra_dict=None,
                 raw_link=None, advanced=None, **_ignored):
        self.id = id
        self.display_name = display_name
        self.optional = bool(optional)
        self.tooltip = tooltip
        self.lazy = lazy
        self.extra_dict = dict(extra_dict or {})
        self.raw_link = raw_link
        self.advanced = advanced

    def options(self):
        return {**_prune({"display_name": self.display_name, "tooltip": self.tooltip, "lazy": self.lazy,
                          "rawLink": self.raw_link, "advanced": self.advanced}), **_prune(self.extra_dict)}

    as_dict = options

    def get_io_type(self):
        return self.io_type

    def get_all(self):
        return [self]


class WidgetInput(Input):
    def __init__(self, id, display_name=None, optional=False, tooltip=None, lazy=None, default=None, socketless=None,
                 widget_type=None, force_input=None, extra_dict=None, raw_link=None, advanced=None, **_ignored):
        super().__init__(id, display_name, optional, tooltip, lazy, extra_dict, raw_link, advanced)
        self.default = default
        self.socketless = socketless
        self.widget_type = widget_type
        self.force_input = force_input

    def options(self):
        return {**super().options(), **_prune({"default": _enum_value(self.default), "socketless": self.socketless,
                                               "widgetType": self.widget_type, "forceInput": self.force_input})}

    as_dict = options

    def get_io_type(self):
        return self.widget_type or super().get_io_type()


class Output(_IO):
    def __init__(self, id=None, display_name=None, tooltip=None, is_output_list=False, **_ignored):
        self.id = id
        self.display_name = display_name or id
        self.tooltip = tooltip
        self.is_output_list = bool(is_output_list)

    def get_io_type(self):
        return self.io_type


class ComfyTypeI(_ComfyType):
    class Input(Input):
        pass


class ComfyTypeIO(ComfyTypeI):
    class Output(Output):
        pass


def _bind(cls, io_type):
    """Give ``cls`` its own Input/Output classes bound to ``io_type``."""
    cls.io_type = io_type
    for name in ("Input", "Output"):
        inner = cls.__dict__.get(name) or getattr(cls, name, None)
        if inner is None:
            continue
        own = type(inner.__name__, (inner,), {"Parent": cls, "__module__": cls.__module__,
                                             "__qualname__": f"{cls.__qualname__}.{name}"})
        setattr(cls, name, own)
    return cls


def comfytype(io_type, **_ignored):
    def decorator(cls):
        if not issubclass(cls, _ComfyType):
            cls = type(cls.__name__, (cls, ComfyTypeIO), {"__module__": cls.__module__, "__doc__": cls.__doc__})
        return _bind(cls, io_type)
    return decorator


def Custom(io_type):  # noqa: N802
    return _bind(type(f"Custom_{io_type}", (ComfyTypeIO,), {}), io_type)


def _plain(name, io_type, base=ComfyTypeIO):
    return _bind(type(name, (base,), {"__module__": __name__}), io_type)


class _Boolean(ComfyTypeIO):
    Type = bool

    class Input(WidgetInput):
        def __init__(self, id, display_name=None, optional=False, tooltip=None, lazy=None, default=None,
                     label_on=None, label_off=None, socketless=None, force_input=None, extra_dict=None, raw_link=None,
                     advanced=None, **_ignored):
            super().__init__(id, display_name, optional, tooltip, lazy, default, socketless, None, force_input,
                             extra_dict, raw_link, advanced)
            self.label_on, self.label_off = label_on, label_off

        def options(self):
            return {**super().options(), **_prune({"label_on": self.label_on, "label_off": self.label_off})}


class _Int(ComfyTypeIO):
    Type = int

    class Input(WidgetInput):
        def __init__(self, id, display_name=None, optional=False, tooltip=None, lazy=None, default=None, min=None,
                     max=None, step=None, control_after_generate=None, display_mode=None, socketless=None,
                     force_input=None, extra_dict=None, raw_link=None, advanced=None, **_ignored):
            super().__init__(id, display_name, optional, tooltip, lazy, default, socketless, None, force_input,
                             extra_dict, raw_link, advanced)
            self.min, self.max, self.step = min, max, step
            self.control_after_generate, self.display_mode = control_after_generate, display_mode

        def options(self):
            return {**super().options(), **_prune({
                "min": self.min, "max": self.max, "step": self.step,
                "control_after_generate": _enum_value(self.control_after_generate),
                "display": _enum_value(self.display_mode)})}


class _Float(ComfyTypeIO):
    Type = float

    class Input(WidgetInput):
        def __init__(self, id, display_name=None, optional=False, tooltip=None, lazy=None, default=None, min=None,
                     max=None, step=None, round=None, display_mode=None, gradient_stops=None, socketless=None,
                     force_input=None, extra_dict=None, raw_link=None, advanced=None, **_ignored):
            super().__init__(id, display_name, optional, tooltip, lazy, default, socketless, None, force_input,
                             extra_dict, raw_link, advanced)
            self.min, self.max, self.step, self.round = min, max, step, round
            self.display_mode, self.gradient_stops = display_mode, gradient_stops

        def options(self):
            return {**super().options(), **_prune({
                "min": self.min, "max": self.max, "step": self.step, "round": self.round,
                "display": _enum_value(self.display_mode), "gradient_stops": self.gradient_stops})}


class _String(ComfyTypeIO):
    Type = str

    class Input(WidgetInput):
        def __init__(self, id, display_name=None, optional=False, tooltip=None, lazy=None, multiline=False,
                     placeholder=None, default=None, dynamic_prompts=None, socketless=None, force_input=None,
                     extra_dict=None, raw_link=None, advanced=None, **_ignored):
            super().__init__(id, display_name, optional, tooltip, lazy, default, socketless, None, force_input,
                             extra_dict, raw_link, advanced)
            self.multiline, self.placeholder, self.dynamic_prompts = multiline, placeholder, dynamic_prompts

        def options(self):
            return {**super().options(), **_prune({"multiline": self.multiline or None,
                                                   "placeholder": self.placeholder,
                                                   "dynamicPrompts": self.dynamic_prompts})}


class _Combo(ComfyTypeIO):
    Type = str

    class Input(WidgetInput):
        def __init__(self, id, options=None, display_name=None, optional=False, tooltip=None, lazy=None, default=None,
                     control_after_generate=None, upload=None, image_folder=None, remote=None, socketless=None,
                     extra_dict=None, raw_link=None, advanced=None, **_ignored):
            if isinstance(options, type) and issubclass(options, Enum):
                options = [item.value for item in options]
            super().__init__(id, display_name, optional, tooltip, lazy, _enum_value(default), socketless, None, None,
                             extra_dict, raw_link, advanced)
            self.combo_options = list(options or [])
            self.multiselect = False
            self.control_after_generate, self.upload = control_after_generate, upload
            self.image_folder, self.remote = image_folder, remote

        def options(self):
            upload = _enum_value(self.upload)
            return {**super().options(), **_prune({
                "options": self.combo_options, "multiselect": self.multiselect or None,
                "control_after_generate": _enum_value(self.control_after_generate),
                "image_folder": _enum_value(self.image_folder),
                "remote": self.remote.as_dict() if self.remote is not None else None}),
                **({upload: True} if upload else {})}

    class Output(Output):
        def __init__(self, id=None, display_name=None, options=None, tooltip=None, is_output_list=False, **_ignored):
            super().__init__(id, display_name, tooltip, is_output_list)
            self.combo_options = list(options or [])


_COMBO_INPUT = _Combo.Input


class _MultiCombo(ComfyTypeI):
    Type = list

    class Input(_Combo.Input):
        def __init__(self, id, options, display_name=None, optional=False, tooltip=None, lazy=None, default=None,
                     placeholder=None, chip=None, control_after_generate=None, socketless=None, extra_dict=None,
                     raw_link=None, advanced=None, **_ignored):
            super().__init__(id, options, display_name, optional, tooltip, lazy, default, control_after_generate,
                             socketless=socketless, extra_dict=extra_dict, raw_link=raw_link, advanced=advanced)
            self.multiselect = True


Boolean = _bind(_Boolean, "BOOLEAN")
Int = _bind(_Int, "INT")
Float = _bind(_Float, "FLOAT")
String = _bind(_String, "STRING")
Combo = _bind(_Combo, "COMBO")
MultiCombo = _bind(_MultiCombo, "COMBO")


def _socketless_widget(name, io_type, default=None, **defaults):
    """Widget-only V3 types (colour pickers, boxes, curves): a value edited on the node."""
    class _Widget(ComfyTypeIO):
        class Input(WidgetInput):
            def __init__(self, id, display_name=None, optional=False, tooltip=None, socketless=True, default=None,
                         advanced=None, force_input=None, **extra):
                value = copy.deepcopy(_default) if default is None else default
                super().__init__(id, display_name, optional, tooltip, None, value, socketless, None, force_input,
                                 None, None, advanced)
                self.extra = {key: _enum_value(item) for key, item in extra.items() if item is not None}

            def options(self):
                return {**super().options(), **self.extra}

    _default = default
    _Widget.__name__ = name
    return _bind(_Widget, io_type)


_PLAIN_TYPES = {
    "Image": "IMAGE", "Mask": "MASK", "Latent": "LATENT", "Conditioning": "CONDITIONING", "Sampler": "SAMPLER",
    "Sigmas": "SIGMAS", "Noise": "NOISE", "Guider": "GUIDER", "Clip": "CLIP", "ControlNet": "CONTROL_NET",
    "Vae": "VAE", "Model": "MODEL", "ModelState": "MODEL_STATE", "BackgroundRemoval": "BACKGROUND_REMOVAL",
    "ClipVision": "CLIP_VISION", "ClipVisionOutput": "CLIP_VISION_OUTPUT", "StyleModel": "STYLE_MODEL",
    "Gligen": "GLIGEN", "UpscaleModel": "UPSCALE_MODEL", "LatentUpscaleModel": "LATENT_UPSCALE_MODEL",
    "Audio": "AUDIO", "Video": "VIDEO", "SVG": "SVG", "LoraModel": "LORA_MODEL", "LossMap": "LOSS_MAP",
    "Voxel": "VOXEL", "Mesh": "MESH", "Splat": "SPLAT", "File3DAny": "FILE_3D", "File3DGLB": "FILE_3D_GLB",
    "File3DGLTF": "FILE_3D_GLTF", "File3DFBX": "FILE_3D_FBX", "File3DOBJ": "FILE_3D_OBJ",
    "File3DSTL": "FILE_3D_STL", "File3DUSDZ": "FILE_3D_USDZ", "File3DPLY": "FILE_3D_PLY",
    "File3DSPLAT": "FILE_3D_SPLAT", "File3DSPZ": "FILE_3D_SPZ", "File3DKSPLAT": "FILE_3D_KSPLAT",
    "File3DSplatAny": "FILE_3D_SPLAT_ANY", "File3DPointCloudAny": "FILE_3D_POINT_CLOUD_ANY", "Hooks": "HOOKS",
    "HookKeyframes": "HOOK_KEYFRAMES", "TimestepsRange": "TIMESTEPS_RANGE", "LatentOperation": "LATENT_OPERATION",
    "FlowControl": "FLOW_CONTROL", "Accumulation": "ACCUMULATION", "Load3DCamera": "LOAD3D_CAMERA",
    "Load3DModelInfo": "LOAD3D_MODEL_INFO", "Load3D": "LOAD_3D", "Load3DAnimation": "LOAD_3D_ANIMATION",
    "Layers": "LAYERS", "Photomaker": "PHOTOMAKER", "Point": "POINT", "FaceAnalysis": "FACE_ANALYSIS",
    "BBOX": "BBOX", "SEGS": "SEGS", "AnyType": "*", "ModelPatch": "MODEL_PATCH", "AudioEncoder": "AUDIO_ENCODER",
    "AudioEncoderOutput": "AUDIO_ENCODER_OUTPUT", "Tracks": "TRACKS", "Dict": "DICT", "Array": "ARRAY",
    "WanCameraEmbedding": "WAN_CAMERA_EMBEDDING", "Histogram": "HISTOGRAM", "Webcam": "WEBCAM",
}
for _name, _io_type in _PLAIN_TYPES.items():
    globals()[_name] = _plain(_name, _io_type)

Color = _socketless_widget("Color", "COLOR", "#ffffff")
Colors = _socketless_widget("Colors", "COLORS", [])
BoundingBox = _socketless_widget("BoundingBox", "BOUNDING_BOX", {"x": 0, "y": 0, "width": 512, "height": 512})
BoundingBoxes = _socketless_widget("BoundingBoxes", "BOUNDING_BOXES", [])
Curve = _socketless_widget("Curve", "CURVE", [(0.0, 0.0), (1.0, 1.0)])
Range = _socketless_widget("Range", "RANGE", {"min": 0.0, "max": 1.0})
VideoEdit = _socketless_widget("VideoEdit", "VIDEO_EDIT", {})
ResolutionPreview = _socketless_widget("ResolutionPreview", "RESOLUTION_PREVIEW", {})
ImageCompare = _socketless_widget("ImageCompare", "IMAGECOMPARE", {})
Compositor = _socketless_widget("Compositor", "COMPOSITOR", {})
CameraInfoState = _socketless_widget("CameraInfoState", "CAMERA_INFO_STATE", {})


class MultiType:
    io_type = "COMFY_MULTITYPED_V3"
    Type = Any

    class Input(Input):
        def __init__(self, id, types, display_name=None, optional=False, tooltip=None, lazy=None, extra_dict=None,
                     raw_link=None, advanced=None, **_ignored):
            self.input_override = None
            if isinstance(id, Input):
                self.input_override = copy.copy(id)
                optional = optional or id.optional
                tooltip = tooltip if id.tooltip is None else id.tooltip
                display_name = display_name if id.display_name is None else id.display_name
                lazy = lazy if id.lazy is None else id.lazy
                id = id.id
            super().__init__(id, display_name, optional, tooltip, lazy, extra_dict, raw_link, advanced)
            self.types = list(types)

        def get_io_type(self):
            names = [item.io_type for item in self.types]
            if self.input_override is not None:
                names.insert(0, self.input_override.get_io_type())
            return ",".join(dict.fromkeys(str(item) for item in names))

        def options(self):
            base = self.input_override.options() if self.input_override is not None else {}
            return {**base, **super().options()}


class MatchType(ComfyTypeIO):
    io_type = "COMFY_MATCHTYPE_V3"

    class Template:
        def __init__(self, template_id, allowed_types=None):
            self.template_id = template_id
            if allowed_types is None:
                allowed_types = [AnyType]  # noqa: F821  (defined above through _PLAIN_TYPES)
            elif not isinstance(allowed_types, (list, tuple)):
                allowed_types = [allowed_types]
            self.allowed_types = list(allowed_types)

        def io_types(self):
            names = [str(item.io_type) for item in self.allowed_types]
            return "*" if "*" in names else ",".join(names)

    class Input(Input):
        def __init__(self, id, template, display_name=None, optional=False, tooltip=None, lazy=None, extra_dict=None,
                     raw_link=None, advanced=None, **_ignored):
            super().__init__(id, display_name, optional, tooltip, lazy, extra_dict, raw_link, advanced)
            self.template = template

        def get_io_type(self):
            return self.template.io_types()

    class Output(Output):
        def __init__(self, template, id=None, display_name=None, tooltip=None, is_output_list=False, **_ignored):
            super().__init__(id, display_name or (None if id else "MATCHTYPE"), tooltip, is_output_list)
            self.template = template

        def get_io_type(self):
            return self.template.io_types()

    @property
    def io_type_name(self):
        return "*"


class DynamicInput(Input):
    pass


class DynamicOutput(Output):
    pass


class Autogrow(ComfyTypeI):
    io_type = "COMFY_AUTOGROW_V3"
    Type = dict

    class _Template:
        def __init__(self, input, names, min):
            if isinstance(input, DynamicInput):
                raise NotBridged("io.Autogrow with a dynamic template")
            self.input = copy.copy(input)
            if isinstance(self.input, WidgetInput):
                self.input.force_input = True
            self.names = list(names)[:100]
            self.min = max(0, int(min))

        def create(self, name):
            item = copy.copy(self.input)
            item.id = name
            return item

    class TemplatePrefix(_Template):
        def __init__(self, input, prefix, min=1, max=10):
            super().__init__(input, [f"{prefix}{index}" for index in range(int(max))], min)
            self.prefix = prefix

    class TemplateNames(_Template):
        def __init__(self, input, names, min=1):
            super().__init__(input, names, min)
            self.prefix = None

    class Input(DynamicInput):
        def __init__(self, id, template, display_name=None, optional=False, tooltip=None, lazy=None, extra_dict=None,
                     **_ignored):
            super().__init__(id, display_name, optional, tooltip, lazy, extra_dict)
            self.template = template

        def get_io_type(self):
            return Autogrow.io_type


class DynamicCombo(ComfyTypeI):
    io_type = "COMFY_DYNAMICCOMBO_V3"
    Type = dict

    class Option:
        def __init__(self, key, inputs):
            self.key = key
            self.inputs = list(inputs or [])

    class Input(DynamicInput):
        def __init__(self, id, options, display_name=None, optional=False, tooltip=None, lazy=None, extra_dict=None,
                     default=None, **_ignored):
            super().__init__(id, display_name, optional, tooltip, lazy, extra_dict)
            self.combo = list(options or [])
            self.default = default

        def get_io_type(self):
            return DynamicCombo.io_type


class DynamicSlot(ComfyTypeI):
    io_type = "COMFY_DYNAMICSLOT_V3"

    class Input(DynamicInput):
        def __init__(self, slot, inputs, display_name=None, tooltip=None, lazy=None, extra_dict=None, **_ignored):
            super().__init__(getattr(slot, "id", "slot"), display_name, True, tooltip, lazy, extra_dict)
            self.slot, self.inputs = slot, list(inputs or [])


class Hidden(str, Enum):
    unique_id = "UNIQUE_ID"
    prompt = "PROMPT"
    extra_pnginfo = "EXTRA_PNGINFO"
    dynprompt = "DYNPROMPT"
    auth_token_comfy_org = "AUTH_TOKEN_COMFY_ORG"
    api_key_comfy_org = "API_KEY_COMFY_ORG"
    comfy_usage_source = "COMFY_USAGE_SOURCE"
    execution_list = "EXECUTION_LIST"


class HiddenHolder:
    def __init__(self, values=None):
        self.__dict__.update(values or {})

    def __getattr__(self, key):
        return None


class NodeReplace:
    """Node replacement declarations: accepted and ignored (SpaghUI has no node replacement)."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def as_dict(self):
        return dict(self.kwargs)


class PriceBadgeDepends:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class PriceBadge:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class Schema:
    def __init__(self, node_id, display_name=None, category="sd", inputs=None, outputs=None, hidden=None,
                 description="", search_aliases=None, is_input_list=False, is_output_node=False, is_deprecated=False,
                 is_experimental=False, is_dev_only=False, is_api_node=False, price_badge=None, not_idempotent=False,
                 enable_expand=False, accept_all_inputs=False, essentials_category=None,
                 has_intermediate_output=False, loop_boundary=None, **_ignored):
        self.node_id = node_id
        self.display_name = display_name
        self.category = category
        self.inputs = list(inputs or [])
        self.outputs = list(outputs or [])
        self.hidden = list(hidden or [])
        self.description = description or ""
        self.is_input_list = bool(is_input_list)
        self.is_output_node = bool(is_output_node)
        self.is_deprecated = is_deprecated
        self.is_experimental = is_experimental
        self.not_idempotent = bool(not_idempotent)
        self.is_api_node = bool(is_api_node)
        self.enable_expand = bool(enable_expand)
        self.accept_all_inputs = bool(accept_all_inputs)
        self.has_intermediate_output = bool(has_intermediate_output)

    def finalize(self):
        if self.is_output_node:
            for hidden in (Hidden.prompt, Hidden.extra_pnginfo):
                if hidden not in self.hidden:
                    self.hidden.append(hidden)
        for index, output in enumerate(self.outputs):
            if output.id is None:
                output.id = f"_{index}_{output.get_io_type()}_"
        return self

    def validate(self):
        return None


# ----------------------------------------------------------------------------- V1 projection


class _OpenInputs(dict):
    """V1 view of ``accept_all_inputs``: any extra socket name is accepted, typed "*"."""

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        return dict.__getitem__(self, key) if dict.__contains__(self, key) else ("*",)


class _FailedProjection:
    """A schema that cannot be projected: its error is raised when the node is described."""

    def __init__(self, error):
        self.error = error

    def __getattr__(self, name):
        raise self.error


class _Projection:
    """V1 ``INPUT_TYPES`` of a V3 schema, and how to regroup flat V1 kwargs for ``execute``."""

    def __init__(self, schema):
        if schema.is_api_node:
            raise NotBridged("V3 remote API node")
        # accept_all_inputs: the node's scripts add sockets; the bridge treats it as an "open" node.
        self.open = schema.accept_all_inputs
        self.required, self.optional = {}, {}
        self.minimums = {}
        self.groups = []         # (input id, kind, details) for nested dynamic inputs
        self.families = []       # socket name prefixes that grow (Autogrow)
        self.tree = [self._add(item) for item in schema.inputs]
        if any(Hidden(item) not in (Hidden.unique_id, Hidden.prompt, Hidden.extra_pnginfo) for item in schema.hidden):
            raise NotBridged("V3 hidden graph/API context")
        self.hidden = {Hidden(item).name: (Hidden(item).value,) for item in schema.hidden}
        self.outputs = schema.outputs

    def _entry(self, item, name=None, optional=None, label=None):
        options = dict(item.options())
        if item.raw_link or options.get("rawLink"):
            raise NotBridged("V3 raw_link")
        key = name or item.id
        if not isinstance(key, str) or not key or key in self.required or key in self.optional:
            raise ValueError(f"Missing or duplicated V3 input id: {key}")
        if label:
            options["display_name"] = label
        io_type = item.get_io_type()
        if isinstance(item, _COMBO_INPUT) and not getattr(item, "multiselect", False):
            choices = options.pop("options", [])
            value = (list(choices), options)
        elif isinstance(item, _COMBO_INPUT):
            choices = list(options.pop("options", []))
            default = options.get("default")
            if default is None:
                default = []
            if not isinstance(default, (list, tuple)) or any(choice not in choices for choice in default):
                raise ValueError(f"Invalid MultiCombo default for {key}")
            options.update(default=list(default), socketless=True, bridge_multicombo_choices=choices)
            value = ("COMFY_MULTICOMBO", options)
        else:
            value = (io_type, options)
        target = self.optional if (item.optional if optional is None else optional) else self.required
        target[name or item.id] = value

    def _add(self, item, flat=None, conditional=False, depth=0):
        """Project a finite schema to native sockets and widgets. Branches own
        their fields; inactive branches are never required or passed to execute.
        """
        if depth > 12 or len(self.required) + len(self.optional) > 1024:
            raise ValueError("V3 dynamic schema exceeds bridge limits")
        name = item.id
        flat = flat or name
        if isinstance(item, Autogrow.Input):
            template = item.template
            children = []
            if len(set(template.names)) != len(template.names) or template.min > len(template.names):
                raise ValueError(f"Invalid Autogrow template for {flat}")
            for index, key in enumerate(template.names):
                member = f"{flat}.{key}"
                self._entry(template.create(member), member, optional=conditional or item.optional or template.input.optional or index >= template.min, label=key)
                children.append((key, member))
            minimum = 0 if item.optional or template.input.optional else template.min
            if template.prefix is not None:
                self.families.append(f"{flat}.{template.prefix}")
            return (name, flat, "autogrow", children, minimum)
        if isinstance(item, DynamicSlot.Input):
            slot = copy.copy(item.slot)
            if isinstance(slot, DynamicInput):
                raise NotBridged("io.DynamicSlot with dynamic selector")
            if isinstance(slot, WidgetInput):
                slot.force_input = True
            self._entry(slot, flat, optional=True)
            children = [self._add(sub, f"{flat}.{sub.id}", True, depth+1) for sub in item.inputs]
            self.groups.append((flat, "slot", self._keys(children)))
            return (name, flat, "slot", children, False)
        if isinstance(item, DynamicCombo.Input):
            keys = [option.key for option in item.combo]
            if not keys or len(set(keys)) != len(keys) or not all(isinstance(k, str) for k in keys):
                raise ValueError(f"Invalid DynamicCombo options for {flat}")
            options = {**item.options(), "default": item.default if item.default in keys else keys[0], "socketless": True}
            if flat in self.required or flat in self.optional:
                raise ValueError(f"Duplicate V3 input {flat}")
            (self.optional if conditional or item.optional else self.required)[flat] = (keys, options)
            occurrences = {}
            for index, option in enumerate(item.combo):
                seen = set()
                for sub in option.inputs:
                    if sub.id in seen:
                        raise ValueError(f"Duplicate DynamicCombo input {sub.id!r} in {option.key!r}")
                    seen.add(sub.id)
                    occurrences.setdefault(sub.id, []).append((index, option.key, sub))
            details = {key: [] for key in keys}
            for sub_id, members in occurrences.items():
                first = members[0][2]
                # Dynamic subtrees cannot share a flattened id unless they are
                # literally the same schema object; keep branch paths distinct.
                same = len(members) == 1 or (not isinstance(first, DynamicInput) and all(
                    type(sub) is type(first) and sub.get_io_type() == first.get_io_type()
                    and sub.options() == first.options() and sub.optional == first.optional
                    for _, _, sub in members))
                for group in ([members] if same else [[m] for m in members]):
                    index, _, sub = group[0]
                    key = f"{flat}.{sub_id}" if same else f"{flat}.__option{index}.{sub_id}"
                    child = self._add(sub, key, True, depth+1)
                    for _, owner, _ in group:
                        details[owner].append(child)
            self.groups.append((flat, "combo", {key: [(f, f, False) for f in self._keys(children)] for key, children in details.items()}))
            return (name, flat, "combo", details, item.optional)
        if isinstance(item, DynamicInput):
            raise NotBridged(f"V3 dynamic input {type(item).__qualname__}")
        self._entry(item, flat, optional=conditional or item.optional)
        return (name, flat, "leaf", None, item.optional)

    @classmethod
    def _keys(cls, children):
        keys = set()
        for _, flat, kind, details, _ in children:
            if kind == "autogrow":
                keys.update(member for _, member in details)
            else:
                keys.add(flat)
                if kind == "combo":
                    for branch in details.values():
                        keys.update(cls._keys(branch))
                elif kind == "slot":
                    keys.update(cls._keys(details))
        return sorted(keys)

    def input_types(self):
        result = {"required": dict(self.required)}
        if self.optional or self.open:
            result["optional"] = _OpenInputs(self.optional) if self.open else dict(self.optional)
        if self.hidden:
            result["hidden"] = dict(self.hidden)
        return result

    def flat_names(self):
        names = set()
        def walk(tree):
            for _, flat, kind, details, _ in tree:
                names.add(flat)
                if kind == "autogrow":
                    names.update(member for _, member in details)
                elif kind == "slot":
                    walk(details)
                elif kind not in ("leaf",) and isinstance(details, dict):
                    for option in details.values():
                        walk(option)
        walk(self.tree)
        return names

    def regroup(self, values, *, probing=False, input_is_list=False):
        missing = object()
        def read(flat):
            value = values.get(flat, missing)
            if input_is_list and isinstance(value, list) and all(v is None for v in value):
                return missing
            return missing if value is None else value
        def decode(tree):
            result = {}
            for name, flat, kind, details, optional in tree:
                value = read(flat)
                if kind == "leaf":
                    if value is missing and not optional:
                        if not probing:
                            raise ValueError(f"Connect or set {flat}")
                        result[name] = None
                    elif value is not missing:
                        result[name] = value
                elif kind == "autogrow":
                    nested = {key: read(member) for key, member in details if read(member) is not missing}
                    if not probing and len(nested) < optional:  # last tuple member is minimum
                        raise ValueError(f"Connect at least {optional} inputs for {flat}")
                    result[name] = nested
                elif kind == "slot":
                    if value is not missing:
                        result[name] = {name: value, **decode(details)}
                else:
                    selection = value
                    if input_is_list and isinstance(value, list):
                        if not value or any(v != value[0] for v in value):
                            raise NotBridged("V3 DynamicCombo with different options in INPUT_IS_LIST")
                        selection = value[0]
                    if selection is missing:
                        if not optional and not probing:
                            raise ValueError(f"Select an option for {flat}")
                    elif selection not in details:
                        raise ValueError(f"Invalid option {selection!r} for {flat}")
                    else:
                        result[name] = {name: value, **decode(details[selection])}
            return result
        return decode(self.tree)


class _V3Meta(ABCMeta):
    """Class-level V1 attributes computed from the V3 schema."""

    def _bridge_info(cls):
        cache = cls.__dict__.get("_bridge_cache")
        if cache is None:
            schema = cls.define_schema().finalize()
            try:
                projection = _Projection(schema)
            except NotBridged as error:
                # Keep the schema (node id, display name) so the rest of the pack still loads.
                projection = _FailedProjection(error)
            cache = (schema, projection)
            type.__setattr__(cls, "_bridge_cache", cache)
        return cache

    @property
    def SCHEMA(cls):  # noqa: N802
        return cls._bridge_info()[0]

    @property
    def RETURN_TYPES(cls):  # noqa: N802
        return tuple(output.get_io_type() for output in cls._bridge_info()[0].outputs)

    @property
    def RETURN_NAMES(cls):  # noqa: N802
        return tuple(output.display_name or output.get_io_type() for output in cls._bridge_info()[0].outputs)

    @property
    def OUTPUT_IS_LIST(cls):  # noqa: N802
        return tuple(output.is_output_list for output in cls._bridge_info()[0].outputs)

    @property
    def OUTPUT_TOOLTIPS(cls):  # noqa: N802
        return tuple(output.tooltip for output in cls._bridge_info()[0].outputs)

    @property
    def INPUT_IS_LIST(cls):  # noqa: N802
        return cls._bridge_info()[0].is_input_list

    @property
    def OUTPUT_NODE(cls):  # noqa: N802
        return cls._bridge_info()[0].is_output_node

    @property
    def CATEGORY(cls):  # noqa: N802
        return cls._bridge_info()[0].category

    @property
    def DESCRIPTION(cls):  # noqa: N802
        return cls._bridge_info()[0].description

    @property
    def NOT_IDEMPOTENT(cls):  # noqa: N802
        return cls._bridge_info()[0].not_idempotent

    @property
    def DISPLAY_NAME(cls):  # noqa: N802
        return cls._bridge_info()[0].display_name

    @property
    def NODE_ID(cls):  # noqa: N802
        return cls._bridge_info()[0].node_id

    @property
    def FUNCTION(cls):  # noqa: N802
        return "EXECUTE_NORMALIZED"

    @property
    def BRIDGE_PORT_FAMILIES(cls):  # noqa: N802
        return tuple(cls._bridge_info()[1].families)


class _NodeOutputBase:
    pass


class NodeOutput(_NodeOutputBase):
    def __init__(self, *args, ui=None, expand=None, block_execution=None):
        self.args = args
        self.ui = ui
        self.expand = expand
        self.block_execution = block_execution

    @property
    def result(self):
        return self.args if self.args else None

    @classmethod
    def from_dict(cls, data):
        return cls(*(data.get("result") or ()), ui=data.get("ui"), expand=data.get("expand"))

    def __getitem__(self, index):
        return self.args[index]


class _UIOutput:
    def as_dict(self):
        return {}


def _run_coroutine(coroutine):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    box = {}

    def runner():
        try:
            box["value"] = asyncio.run(coroutine)
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=runner, name="comfy-v3-execute")
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _default(function):
    function._bridge_default = True
    return function


class ComfyNode(metaclass=_V3Meta):
    """Base class of V3 nodes."""

    hidden = HiddenHolder()
    RELATIVE_PYTHON_MODULE = None

    @classmethod
    def define_schema(cls):
        raise NotImplementedError

    @classmethod
    def execute(cls, **kwargs):
        raise NotImplementedError

    @classmethod
    @_default
    def validate_inputs(cls, **kwargs):
        return True

    @classmethod
    @_default
    def fingerprint_inputs(cls, **kwargs):
        return None

    @classmethod
    @_default
    def check_lazy_status(cls, **kwargs):
        return [name for name, value in kwargs.items() if value is None]

    @classmethod
    def INPUT_TYPES(cls, *args, **kwargs):  # noqa: N802
        return cls._bridge_info()[1].input_types()

    @classmethod
    def GET_SCHEMA(cls):  # noqa: N802
        return cls._bridge_info()[0]

    @classmethod
    def EXECUTE_NORMALIZED(cls, **kwargs):  # noqa: N802
        schema, projection = cls._bridge_info()
        hidden = {}
        for name in projection.hidden:
            value = kwargs.pop(name, None)
            hidden[name] = value[0] if schema.is_input_list and isinstance(value, list) and value else value
        values = projection.regroup(kwargs, input_is_list=schema.is_input_list)
        if projection.open:
            # Sockets added by the node's scripts reach execute(**kwargs) as in ComfyUI.
            declared = projection.flat_names()
            for name, value in kwargs.items():
                if name not in declared and name not in values and value is not None:
                    values[name] = value
        clone = type(cls.__name__, (cls,), {"hidden": HiddenHolder(hidden), "__module__": cls.__module__,
                                            "_bridge_cache": cls._bridge_info()})
        result = clone.execute(**values)
        if inspect.isawaitable(result):
            from ....v3 import await_value
            result = await_value(result)
        if result is None:
            result = NodeOutput()
        elif isinstance(result, tuple):
            result = NodeOutput(*result)
        elif isinstance(result, dict):
            result = NodeOutput.from_dict(result)
        elif not isinstance(result, NodeOutput):
            blocker = getattr(result, "message", None)
            if type(result).__name__ == "ExecutionBlocker":
                result = NodeOutput(block_execution=blocker or "blocked")
            else:
                raise TypeError(f"{cls.__name__}.execute returned {type(result).__name__}.")
        if result.expand is not None and not schema.enable_expand:
            raise NotBridged("V3 expansion without Schema.enable_expand")
        if result.block_execution is not None:
            raise RuntimeError(f"{schema.display_name or schema.node_id}: {result.block_execution}")
        ui = result.ui.as_dict() if isinstance(result.ui, _UIOutput) else (result.ui or {})
        return {"result": tuple(result.args), "ui": ui, **({"expand": result.expand} if result.expand is not None else {})}


ComfyNodeV3 = ComfyNode


class ComfyNodeABC(ComfyNode):
    pass


def is_v3_node(cls):
    return isinstance(cls, type) and isinstance(cls, _V3Meta)


__all__ = [name for name in globals() if not name.startswith("_") and name not in ("annotations", "asyncio", "copy",
                                                                                    "inspect", "threading")]
