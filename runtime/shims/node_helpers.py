"""``node_helpers`` (conditioning list helpers and image loading)."""
import hashlib

from PIL import Image, ImageFile, UnidentifiedImageError


def conditioning_set_values(conditioning, values=None, append=False):
    values = values or {}
    result = []
    for embedding, options in conditioning:
        options = dict(options)
        for key, value in values.items():
            if append and options.get(key) is not None:
                value = options[key] + value
            options[key] = value
        result.append([embedding, options])
    return result


def conditioning_set_values_with_timestep_range(conditioning, values=None, start_percent=0.0, end_percent=1.0):
    values = values or {}
    result = []
    for embedding, options in conditioning:
        start = max(start_percent, options.get("start_percent", 0.0))
        end = min(end_percent, options.get("end_percent", 1.0))
        if start >= end:
            result.append([embedding, options])
            continue
        result.append([embedding, {**options, **values, "start_percent": start, "end_percent": end}])
    return result


def pillow(function, argument):
    previous = ImageFile.LOAD_TRUNCATED_IMAGES
    try:
        return function(argument)
    except (OSError, UnidentifiedImageError, ValueError):
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        return function(argument)
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous


def hasher():
    return hashlib.sha256


def string_to_torch_dtype(name):
    import torch
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(name)


def image_alpha_fix(destination, source):
    """Give two NHWC images the same channel count (drop the extra alpha channel)."""
    channels = min(destination.shape[-1], source.shape[-1])
    return destination[..., :channels], source[..., :channels]
