"""Native model engines: wrap SpaghUI model handles as ComfyUI MODEL/CLIP/VAE values.

An engine implements the ComfyUI operations of one model family (sampling,
text encoding, VAE coding) with SpaghUI's own runtime. Families without an
engine still convert: their values wrap the native handle and every
unsupported operation raises an explicit ``NotBridged`` error.
"""
import logging

LOG = logging.getLogger("spaghui.comfy_bridge")
_ENGINES = {}


def register(family, engine):
    _ENGINES[family] = engine


def engine_for(native):
    family = getattr(native, "family", None)
    if family is None:
        try:
            from diffusion.values import checkpoint_family  # noqa: F401
            family = _family_of(native)
        except Exception:  # pragma: no cover - defensive
            family = None
    return _ENGINES.get(family)


def _family_of(native):
    path = getattr(native, "path", None)
    signature = getattr(native, "signature", None)
    kind = getattr(native, "kind", None)
    if path is None or signature is None or kind is None:
        return None
    from diffusion.values import checkpoint_family
    try:
        return checkpoint_family(str(path), signature, kind)
    except Exception:
        return None


class Engines:
    """Facade used by the value converters."""

    def to_comfy(self, value, comfy_type):
        from ..shims.comfy.model_patcher import ModelPatcher
        from ..shims.comfy.sd import CLIP, VAE
        kind = getattr(value, "kind", None)
        if comfy_type == "MODEL" and kind == "diffusion_model":
            engine = engine_for(value)
            return engine.wrap_model(value) if engine else ModelPatcher(native=value)
        if comfy_type == "CLIP" and kind == "text_encoder":
            engine = engine_for(value)
            return engine.wrap_clip(value) if engine else CLIP(native=value)
        if comfy_type == "VAE" and kind == "vae":
            engine = engine_for(value)
            return engine.wrap_vae(value) if engine else VAE(native=value)
        for engine in dict.fromkeys(_ENGINES.values()):
            converted = engine.to_comfy(value, comfy_type) if hasattr(engine, "to_comfy") else None
            if converted is not None:
                return converted
        return None

    def to_native(self, value, comfy_type):
        if comfy_type == "MODEL" and getattr(value, "native", None) is not None:
            from ..shims.comfy.model_patcher import ModelPatcher
            from ..bridge_errors import NotBridged
            ModelPatcher.assert_supported(value)
            if value.object_patches:
                raise NotBridged("MODEL output with object patches", "native model handles cannot transport sampling callbacks")
            if any(key != 'transformer_options' or item for key,item in value.model_options.items()):
                # Preserve the wrapper for converted consumers. A native sampler
                # will reject this non-native handle rather than ignore callbacks.
                return value
        if comfy_type == "CLIP" and getattr(value, "layer_idx", None) is not None:
            from ..bridge_errors import NotBridged
            raise NotBridged("CLIP output with modified layer")
        for engine in dict.fromkeys(_ENGINES.values()):
            converted = engine.to_native(value, comfy_type) if hasattr(engine, "to_native") else None
            if converted is not None:
                return converted
        native = getattr(value, "native", None)
        if native is not None and not getattr(value, "patches", None) and not getattr(value, "object_patches", None):
            return native
        return None


ENGINES = Engines()
