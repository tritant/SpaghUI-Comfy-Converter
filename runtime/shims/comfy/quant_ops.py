"""``comfy.quant_ops``: quantized weight layouts, taken from ``comfy_kitchen`` (Apache-2.0).

comfy_kitchen is already a SpaghUI dependency and is where ComfyUI's layouts come
from too. ``QUANT_ALGOS`` maps the ``comfy_quant`` format names stored in
checkpoints to those layouts.
"""
import torch

from ...bridge_errors import NotBridged

try:
    from comfy_kitchen.tensor import (  # noqa: F401
        AsymW4A8Int8Layout, QuantizedLayout, TensorCoreConvRotW4A4Layout, TensorCoreFP8Layout,
        TensorCoreMXFP8Layout, TensorCoreNVFP4Layout, TensorWiseINT8Layout, get_layout_class,
        register_layout_class,
    )
    try:
        from comfy_kitchen.tensor import QuantizedTensor  # noqa: F401
    except ImportError:
        from comfy_kitchen.tensor.base import QuantizedTensor  # noqa: F401
except ImportError as exc:  # pragma: no cover - comfy_kitchen ships with SpaghUI
    _ERROR = str(exc)

    def get_layout_class(name):
        return None

    def __getattr__(name):
        raise NotBridged(f"comfy.quant_ops.{name}", f"comfy_kitchen is not available ({_ERROR})")

    QUANT_ALGOS = {}
else:
    def _algo(layout, storage):
        return {"comfy_tensor_layout": layout, "storage_t": storage}

    QUANT_ALGOS = {
        "int8_tensorwise": _algo("TensorWiseINT8Layout", torch.int8),
        "float8_e4m3fn": _algo("TensorCoreFP8Layout", getattr(torch, "float8_e4m3fn", None)),
        "w6a8_int8": _algo("AsymW4A8Int8Layout", torch.int8),
        "asym_w4a8_int8": _algo("AsymW4A8Int8Layout", torch.int8),
        "convrot_w4a4": _algo("TensorCoreConvRotW4A4Layout", torch.uint8),
        "nvfp4": _algo("TensorCoreNVFP4Layout", torch.uint8),
        "mxfp8": _algo("TensorCoreMXFP8Layout", getattr(torch, "float8_e4m3fn", None)),
    }
