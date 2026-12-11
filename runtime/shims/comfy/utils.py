"""``comfy.utils`` helpers used by custom nodes (independent implementation)."""
import math

import torch

from ... import context
from .nested_tensor import NestedTensor

PROGRESS_BAR_ENABLED = True
PROGRESS_BAR_HOOK = None


def set_progress_bar_enabled(enabled):
    global PROGRESS_BAR_ENABLED
    PROGRESS_BAR_ENABLED = bool(enabled)


def set_progress_bar_global_hook(function):
    global PROGRESS_BAR_HOOK
    PROGRESS_BAR_HOOK = function


class ProgressBar:
    """Reports into the running SpaghUI job (and the ComfyUI-style progress event)."""

    def __init__(self, total, node_id=None):
        self.total = max(1, int(total))
        self.current = 0
        execution = context.current()
        self.node_id = node_id if node_id is not None else (execution.node_id if execution else None)
        self.hook = PROGRESS_BAR_HOOK

    def update_absolute(self, value, total=None, preview=None):
        if total is not None:
            self.total = max(1, int(total))
        self.current = max(0, min(int(value), self.total))
        execution = context.current()
        if execution is not None:
            execution.progress(self.current / self.total)
            from ..._pack import pack
            pack().events.publish("progress", {"value": self.current, "max": self.total,
                                               "node": self.node_id, "prompt_id": execution.prompt_id})
            execution.check()
        hook = self.hook
        if callable(hook):
            hook(self.current, self.total, preview, node_id=self.node_id)

    def update(self, value):
        self.update_absolute(value + self.current)


class LoadedStateDict(dict):
    """State dict remembering its file, so native loaders (e.g. LoRA) can mount the file itself."""
    bridge_path = None


def load_torch_file(ckpt, safe_load=False, device=None, return_metadata=False):
    device = device or torch.device("cpu")
    path = str(ckpt)
    metadata = None
    if path.lower().endswith((".safetensors", ".sft")):
        from safetensors import safe_open
        result = {}
        with safe_open(path, framework="pt", device=str(device)) as file:
            metadata = file.metadata()
            for key in file.keys():
                result[key] = file.get_tensor(key)
    else:
        result = torch.load(path, map_location=device, weights_only=True)
        if isinstance(result, dict) and "state_dict" in result and isinstance(result["state_dict"], dict):
            result = result["state_dict"]
    if isinstance(result, dict):
        result = LoadedStateDict(result)
        result.bridge_path = path
    return (result, metadata) if return_metadata else result


def convert_old_quants(state_dict, model_prefix="", metadata=None):
    """Older quantized checkpoints describe their layers in metadata (``_quantization_metadata``)
    or with ``scaled_fp8``; current ones carry a ``<layer>.comfy_quant`` tensor per layer."""
    import json
    metadata = {} if metadata is None else metadata
    layers = None
    if "_quantization_metadata" in metadata:
        try:
            layers = json.loads(metadata["_quantization_metadata"]).get("layers") or {}
        except (TypeError, ValueError, AttributeError):
            layers = None
    elif f"{model_prefix}scaled_fp8" in state_dict:
        marker = state_dict.pop(f"{model_prefix}scaled_fp8")
        layers = {}
        for key in list(state_dict):
            if key.endswith(".scale_weight"):
                layer = key[:-len(".scale_weight")]
                state_dict[layer + ".weight_scale"] = state_dict.pop(key)
                scale_input = state_dict.pop(layer + ".scale_input", None)
                if scale_input is not None:
                    state_dict[layer + ".input_scale"] = scale_input
                fmt = "float8_e5m2" if getattr(marker, "dtype", None) == getattr(torch, "float8_e5m2", None) \
                    else "float8_e4m3fn"
                layers[layer] = {"format": fmt}
    for layer, config in (layers or {}).items():
        name = layer if f"{layer}.weight" in state_dict else f"{model_prefix}{layer}"
        state_dict[f"{name}.comfy_quant"] = torch.tensor(list(json.dumps(config).encode("utf-8")), dtype=torch.uint8)
    return state_dict, metadata


SAVED_FILES = {}  # id(state dict) -> path, for comfy.sd.load_diffusion_model_state_dict


def save_torch_file(sd, ckpt, metadata=None):
    from safetensors.torch import save_file
    save_file(sd, ckpt, metadata=metadata)
    SAVED_FILES[id(sd)] = (str(ckpt), len(sd))


def calculate_parameters(sd, prefix=""):
    return sum(value.nelement() for key, value in sd.items() if key.startswith(prefix))


def state_dict_prefix_replace(state_dict, replace_prefix, filter_keys=False):
    """Rename keys by prefix; with ``filter_keys`` return only the renamed entries."""
    result = {} if filter_keys else state_dict
    for old, new in replace_prefix.items():
        matching = [key for key in list(state_dict) if key.startswith(old)]
        for key in matching:
            result[new + key[len(old):]] = state_dict.pop(key)
    return result


def repeat_to_batch_size(tensor, batch_size, dim=0):
    """Cut or cyclically repeat ``tensor`` along ``dim`` to exactly ``batch_size`` items."""
    count = tensor.shape[dim]
    if count == batch_size:
        return tensor
    index = torch.arange(batch_size, device=tensor.device) % count
    return tensor.index_select(dim, index)


def resize_to_batch_size(tensor, batch_size):
    if tensor.shape[0] == batch_size:
        return tensor
    index = torch.linspace(0, tensor.shape[0] - 1, batch_size).round().long()
    return tensor[index]


def _lanczos(samples, width, height):
    from PIL import Image
    import numpy as np
    images = []
    for item in samples.movedim(1, -1):
        array = (item.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        channels = array.shape[-1]
        image = Image.fromarray(array[..., 0] if channels == 1 else array)
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        out = torch.from_numpy(np.asarray(image).astype("float32") / 255.0)
        images.append(out.unsqueeze(-1) if out.ndim == 2 else out)
    return torch.stack(images).movedim(-1, 1).to(samples.device, samples.dtype)


def bislerp(samples, width, height):
    return torch.nn.functional.interpolate(samples, size=(height, width), mode="bilinear", align_corners=False)


def _center_crop(images, width, height):
    """Crop NCHW images to the target aspect ratio around their centre."""
    in_h, in_w = images.shape[-2], images.shape[-1]
    if in_w * height > width * in_h:
        keep = max(1, round(in_h * width / height))
        left = (in_w - keep) // 2
        return images[..., left:left + keep]
    if in_w * height < width * in_h:
        keep = max(1, round(in_w * height / width))
        top = (in_h - keep) // 2
        return images[..., top:top + keep, :]
    return images


_MODES = {"nearest-exact": "nearest-exact", "nearest": "nearest", "bilinear": "bilinear",
          "bicubic": "bicubic", "area": "area"}


def common_upscale(samples, width, height, upscale_method, crop):
    """Resize NCHW (or NCTHW, frame by frame) tensors; ``crop="center"`` keeps the target aspect."""
    if samples.ndim == 5:
        n, c, t, h, w = samples.shape
        flat = samples.permute(0, 2, 1, 3, 4).reshape(n * t, c, h, w)
        out = common_upscale(flat, width, height, upscale_method, crop)
        return out.reshape(n, t, c, height, width).permute(0, 2, 1, 3, 4)
    if crop == "center":
        samples = _center_crop(samples, width, height)
    if upscale_method == "lanczos":
        return _lanczos(samples, width, height)
    if upscale_method == "bislerp":
        return bislerp(samples, width, height)
    mode = _MODES.get(upscale_method, "bilinear")
    extra = {"align_corners": False} if mode in ("bilinear", "bicubic") else {}
    return torch.nn.functional.interpolate(samples, size=(height, width), mode=mode, **extra)


def get_tiled_scale_steps(width, height, tile_x, tile_y, overlap):
    """Number of overlapping tiles needed to cover a width x height image."""
    def tiles(size, tile):
        return 1 if size <= tile else -(-(size - overlap) // (tile - overlap))
    return tiles(height, tile_y) * tiles(width, tile_x)


def pack_latents(latents):
    """Flatten several latents into one tensor plus the shapes to restore them."""
    shapes = [tuple(item.shape) for item in latents]
    flat = torch.cat([item.reshape(item.shape[0], -1) for item in latents], dim=1)
    return flat, shapes


def unpack_latents(combined, shapes):
    if isinstance(combined, NestedTensor):
        return list(combined.tensors)
    out, offset = [], 0
    for shape in shapes:
        count = math.prod(shape[1:])
        out.append(combined[:, offset:offset + count].reshape(combined.shape[0], *shape[1:]))
        offset += count
    return out


def copy_to_param(obj, attr, value):
    parts = attr.split(".")
    for name in parts[:-1]:
        obj = getattr(obj, name)
    getattr(obj, parts[-1]).data.copy_(value)


def set_attr(obj, attr, value):
    parts = attr.split(".")
    for name in parts[:-1]:
        obj = getattr(obj, name)
    previous = getattr(obj, parts[-1])
    setattr(obj, parts[-1], value)
    return previous


def get_attr(obj, attr):
    for name in attr.split("."):
        obj = getattr(obj, name)
    return obj


def lanczos(samples, width, height):
    return _lanczos(samples, width, height)
