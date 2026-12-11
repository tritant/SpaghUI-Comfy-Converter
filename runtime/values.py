"""Conversions between native SpaghUI graph values and ComfyUI values.

Rule: convert when a native equivalent exists, otherwise pass the ComfyUI value
through unchanged. Values produced by converted nodes keep their original
ComfyUI object on the native value so that a chain of converted nodes never loses
precision (e.g. a float IMAGE batch is not re-quantized to 8-bit between them).
"""
from dataclasses import dataclass
import re
import hashlib

from PIL import Image

from graph_values import Series

NATIVE_TYPES = {
    "IMAGE": "image", "MASK": "image", "AUDIO": "audio", "VIDEO": "video", "LATENT": "latent",
    "CONDITIONING": "conditioning", "MODEL": "diffusion_model", "CLIP": "text_encoder", "VAE": "vae",
    "INT": "number", "FLOAT": "number", "STRING": "text", "BOOLEAN": "boolean", "*": "any",
}
_SIDECAR = "_spaghui_comfy_value_v1"


def port_type(comfy_type):
    """Native port type for a ComfyUI socket type (custom types stay distinct)."""
    if isinstance(comfy_type, (list, tuple)):
        return "text"
    comfy_type = str(comfy_type)
    if comfy_type in NATIVE_TYPES:
        return NATIVE_TYPES[comfy_type]
    if "," in comfy_type:
        return "any"
    return "comfy_" + re.sub(r"[^a-z0-9_]+", "_", comfy_type.lower()).strip("_")[:40]


def accepted_types(comfy_type):
    if isinstance(comfy_type, str) and "," in comfy_type:
        return tuple(dict.fromkeys(port_type(item.strip()) for item in comfy_type.split(",")))
    return ()


@dataclass(frozen=True)
class ComfySeries(Series):
    """A native sequence that also remembers the ComfyUI batch it came from."""
    original: object = None


def _image_stamp(value):
    if isinstance(value, Image.Image):
        return (value.mode, value.size, hashlib.blake2b(value.tobytes(), digest_size=16).digest())
    return None


def remember(native, original, comfy_type=None):
    """Store precision on the value itself, independent of the private pack module.

    The native object owns the lifetime; no global table pins model handles or GPU
    allocations. Media crossing the native boundary is stored on CPU. A PIL edit
    invalidates the remembered tensor rather than returning stale pixels.
    """
    if native is None or native is original:
        return native
    try:
        object.__setattr__(native, _SIDECAR, (comfy_type, original, _image_stamp(native)))
    except (AttributeError, TypeError):
        pass
    return native


def recall(native, comfy_type=None):
    entry = getattr(native, _SIDECAR, None)
    if isinstance(entry, tuple) and len(entry) == 3:
        kind, original, stamp = entry
        if (comfy_type is None or kind == comfy_type) and (stamp is None or stamp == _image_stamp(native)):
            return original
    # A legacy, same-pack series may not have a typed sidecar. Only use it when
    # the caller explicitly requests the generic recall helper.
    if comfy_type is None and isinstance(native, ComfySeries):
        return native.original
    return None


# ---------------------------------------------------------------- inputs

def to_comfy(value, comfy_type, engines):
    """Native value received on a port -> ComfyUI value for the source class."""
    if value is None:
        return None
    original = recall(value, comfy_type)
    if original is not None:
        if comfy_type == "LATENT" and isinstance(original, dict):
            from .shims.comfy.nested_tensor import NestedTensor
            samples = original.get("samples")
            if getattr(samples, "is_nested", False) and hasattr(samples, "tensors") and not isinstance(samples, NestedTensor):
                return {**original, "samples": NestedTensor(samples.tensors)}
        return original
    if _flexible(comfy_type):
        # Any-typed or multi-typed socket ("*", "IMAGE,MASK"): give a native value its natural
        # ComfyUI form, as a ComfyUI producer would.
        target = _target(comfy_type, _natural_type(value))
        if target is not None:
            return to_comfy(value, target, engines)
    if comfy_type in ("IMAGE", "MASK"):
        return _images_to_tensor(value, comfy_type)
    if comfy_type == "AUDIO":
        return _audio_to_comfy(value)
    if comfy_type == "VIDEO":
        return _video_to_comfy(value)
    if comfy_type == "INT" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(round(value))
    if comfy_type == "FLOAT" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if comfy_type == "STRING" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(value, ".15g") if isinstance(value, float) else str(value)
    if isinstance(value, Series) and comfy_type not in ("IMAGE", "MASK"):
        return [to_comfy(item, comfy_type, engines) for item in value]
    converted = engines.to_comfy(value, comfy_type)
    return value if converted is None else converted


def _flexible(comfy_type):
    return isinstance(comfy_type, str) and (comfy_type == "*" or "," in comfy_type)


def _target(comfy_type, natural):
    """The ComfyUI type to convert to on a flexible socket, or None to pass the value as is."""
    if natural is None:
        return None
    if comfy_type == "*":
        # A 3-D tensor is a mask only where the socket says so.
        return None if natural == "MASK" else natural
    allowed = {item.strip() for item in comfy_type.split(",")}
    if natural in allowed:
        return natural
    # An image on a socket that takes masks but not images: a mask.
    return "MASK" if natural == "IMAGE" and "MASK" in allowed else None


def _natural_type(value):
    """ComfyUI type of a native SpaghUI value, or None when it has no fixed ComfyUI form."""
    from graph_values import kind_of
    if isinstance(value, Series):
        if not value.length:
            return None
        value = value.item(0)
    try:
        kind = kind_of(value)
    except Exception:  # noqa: BLE001 - unknown values keep their native form
        return None
    return {"image": "IMAGE", "audio": "AUDIO", "video": "VIDEO", "latent": "LATENT",
            "conditioning": "CONDITIONING", "diffusion_model": "MODEL", "text_encoder": "CLIP",
            "vae": "VAE"}.get(kind)


def _comfy_natural_type(value):
    """ComfyUI type of a value by its shape (IMAGE tensor, LATENT / AUDIO dict, model wrappers)."""
    import torch
    if isinstance(value, torch.Tensor):
        if not value.is_floating_point():
            return None
        if value.ndim == 4 and value.shape[-1] in (1, 3, 4):
            return "IMAGE"
        return "MASK" if value.ndim == 3 else None
    if isinstance(value, dict):
        if isinstance(value.get("samples"), torch.Tensor) or getattr(value.get("samples"), "is_nested", False):
            return "LATENT"
        if "waveform" in value and "sample_rate" in value:
            return "AUDIO"
        return None
    from .shims.comfy.model_patcher import ModelPatcher
    from .shims.comfy.sd import CLIP, VAE
    for kind, name in ((ModelPatcher, "MODEL"), (CLIP, "CLIP"), (VAE, "VAE")):
        if isinstance(value, kind):
            return name
    return None


def _image_array(image, mask):
    import numpy as np
    if mask:
        if image.mode in ("RGBA", "LA"):
            image = image.getchannel("A")
        array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        return array
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGB")
    array = np.asarray(image, dtype=np.float32)[..., :3] / 255.0
    return array


def _images_to_tensor(value, comfy_type):
    import numpy as np
    import torch
    mask = comfy_type == "MASK"
    if isinstance(value, Image.Image):
        items = [value]
    elif isinstance(value, Series):
        items = list(value)
    elif isinstance(value, torch.Tensor):
        return value
    else:
        raise ValueError(f"Expected an image for a ComfyUI {comfy_type} input.")
    if not items:
        raise ValueError("A ComfyUI image batch cannot be empty without a known shape.")
    tensors = []
    for item in items:
        original = recall(item, comfy_type)
        tensors.append(original[0] if isinstance(original, torch.Tensor) else torch.from_numpy(_image_array(item, mask)))
    if len({tuple(t.shape) for t in tensors}) != 1:
        raise ValueError("A ComfyUI image batch needs frames of identical size.")
    return torch.stack(tensors)


def _audio_to_comfy(value):
    import torch
    from sound_values import Audio
    if isinstance(value, Audio):
        waveform = torch.from_numpy(value.samples.astype("float32", copy=True)).unsqueeze(0)
        return {"waveform": waveform, "sample_rate": int(value.rate)}
    return value


def _video_to_comfy(value):
    path = getattr(value, "path", None)
    if path is not None and hasattr(value, "include_audio"):
        from .shims.comfy_api.video import VideoFromFile
        return VideoFromFile(str(path))
    return value


# ---------------------------------------------------------------- outputs

def to_native(value, comfy_type, engines):
    """ComfyUI value returned by the source class -> native graph value (or pass-through)."""
    if value is None:
        return None
    if type(value).__name__ == "ExecutionBlocker":
        # ComfyUI stops the nodes downstream of a blocked output: SpaghUI's inactive output does
        # the same (an optional input receives nothing, a required one skips its node).
        from graph_values import InactiveOutput
        return InactiveOutput(getattr(value, "message", None) or "Blocked by a ComfyUI node.")
    if _flexible(comfy_type):
        # Any-typed or multi-typed output: a ComfyUI value with a recognisable form goes back to
        # its native type.
        target = _target(comfy_type, _comfy_natural_type(value))
        if target is not None:
            return to_native(value, target, engines)
    try:
        if comfy_type in ("IMAGE", "MASK"):
            return _tensor_to_images(value, comfy_type == "MASK")
        if comfy_type == "AUDIO":
            return _audio_to_native(value)
        if comfy_type == "VIDEO":
            return _video_to_native(value)
        if comfy_type == "INT" and not isinstance(value, bool):
            return int(value)
        if comfy_type == "FLOAT":
            return float(value)
        if comfy_type == "STRING":
            return str(value)
        if comfy_type == "BOOLEAN":
            return bool(value)
    except (TypeError, ValueError, OverflowError):
        return value
    converted = engines.to_native(value, comfy_type)
    if converted is None:
        return value
    # Native model handles can be wrapped locally without retaining a foreign
    # engine or allowing one wrapper to overwrite another's model options.
    if comfy_type in ("MODEL", "CLIP", "VAE"):
        return converted
    if comfy_type == "LATENT" and isinstance(value, dict):
        from .shims.comfy.nested_tensor import NestedTensor
        samples = value.get("samples")
        if getattr(samples, "is_nested", False) and hasattr(samples, "tensors"):
            value = {**value, "samples": NestedTensor(t.detach().cpu() for t in samples.tensors)}
        elif hasattr(samples, "detach"):
            value = {**value, "samples": samples.detach().cpu()}
    return remember(converted, value, comfy_type)


def _tensor_to_images(value, mask):
    import numpy as np
    import torch
    if not isinstance(value, torch.Tensor):
        return value
    tensor = value.detach().to(device="cpu", copy=True)
    if mask and tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim == 3 and not mask:
        tensor = tensor.unsqueeze(0)
    count = int(tensor.shape[0])

    def frame(index):
        item = tensor[index].to(device="cpu", dtype=torch.float32).clamp(0, 1)
        array = (item.numpy() * 255.0 + 0.5).astype(np.uint8)
        if mask:
            return Image.fromarray(array, "L")
        if array.shape[-1] == 1:
            return Image.fromarray(array[..., 0], "L")
        if array.shape[-1] == 4:
            return Image.fromarray(array, "RGBA")
        return Image.fromarray(np.ascontiguousarray(array[..., :3]), "RGB")

    kind = "MASK" if mask else "IMAGE"
    if count == 1:
        return remember(frame(0), tensor, kind)
    cache = {}

    def item(index):
        if index not in cache:
            if len(cache) > 8:
                cache.pop(next(iter(cache)))
            cache[index] = remember(frame(index), tensor[index:index+1].clone(), kind)
        return cache[index]

    return remember(ComfySeries(count, item, tensor), tensor, kind)


def _audio_to_native(value):
    import numpy as np
    from sound_values import Audio
    if not isinstance(value, dict) or "waveform" not in value:
        return value
    waveform = value["waveform"]
    samples = waveform.detach().to(device="cpu").float().numpy()
    if samples.ndim == 3:
        if samples.shape[0] != 1:
            return value
        samples = samples[0]
    try:
        return remember(Audio(np.ascontiguousarray(samples, dtype=np.float32), int(value["sample_rate"])), {**value, "waveform": waveform.detach().cpu()}, "AUDIO")
    except ValueError:
        return value


def _video_to_native(value):
    getter = getattr(value, "get_stream_source", None)
    source = getter() if getter is not None else None
    if isinstance(source, str):
        from pathlib import Path
        from diffusion.minimax_h3.reference_input import VideoReferenceFile
        return VideoReferenceFile(Path(source), True)
    return value
