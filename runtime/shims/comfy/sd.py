"""``comfy.sd`` facade: CLIP / VAE values wrapping native SpaghUI components."""
from ...bridge_errors import NotBridged


class CLIP:
    def __init__(self, target=None, embedding_directory=None, no_init=False, native=None, engine=None):
        self.native = native
        self.bridge_engine = engine
        self.patcher = None
        self.layer_idx = None

    def clone(self):
        import copy
        return copy.copy(self)

    def tokenize(self, text, return_word_ids=False, **kwargs):
        if self.bridge_engine is None:
            raise NotBridged("CLIP.tokenize", "the connected text encoder has no native engine.")
        return self.bridge_engine.tokenize(self, text, **kwargs)

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        if self.bridge_engine is None:
            raise NotBridged("CLIP.encode_from_tokens")
        return self.bridge_engine.encode_from_tokens(self, tokens, return_pooled=return_pooled, return_dict=return_dict)

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict=None, show_pbar=True):
        if self.bridge_engine is None:
            raise NotBridged("CLIP.encode_from_tokens_scheduled")
        return self.bridge_engine.encode_from_tokens_scheduled(self, tokens, add_dict=add_dict or {})

    def clip_layer(self, layer_idx):
        raise NotBridged("CLIP.clip_layer", "native text encoder does not expose layer selection")

    def load_model(self, *_, **__):
        return None

    def get_sd(self):
        raise NotBridged("CLIP.get_sd")


class VAE:
    def __init__(self, sd=None, device=None, config=None, dtype=None, metadata=None, native=None, engine=None):
        self.native = native
        self.bridge_engine = engine
        self.first_stage_model = None
        self.patcher = None

    def _engine(self, api):
        if self.bridge_engine is None:
            raise NotBridged(f"VAE.{api}", "the connected VAE has no native engine.")
        return self.bridge_engine

    def encode(self, pixel_samples):
        return self._engine("encode").encode(self, pixel_samples)

    def decode(self, samples_in, vae_options=None):
        if vae_options:
            raise NotBridged('VAE.decode options', 'the native decoder does not implement these options')
        return self._engine("decode").decode(self, samples_in)

    def encode_tiled(self, pixel_samples, *args, **kwargs):
        raise NotBridged('VAE.encode_tiled', 'native explicit encode tiling is not exposed')

    def decode_tiled(self, samples, *args, **kwargs):
        engine = self._engine('decode_tiled')
        if not getattr(engine,'native_decode_tiling',False) or args or kwargs:
            raise NotBridged('VAE.decode_tiled', 'explicit tile geometry is not exposed')
        return engine.decode(self,samples,tiled=True)

    def spacial_compression_encode(self):
        return getattr(self, "downscale_ratio", getattr(self.bridge_engine, "spatial_compression", 16))

    def spacial_compression_decode(self):
        return getattr(self, "downscale_ratio", getattr(self.bridge_engine, "spatial_compression", 16))

    def temporal_compression_decode(self):
        return getattr(self.bridge_engine, "temporal_compression", None)

    def throw_exception_if_invalid(self):
        if self.native is None:
            raise RuntimeError("Invalid VAE.")

    def get_sd(self):
        raise NotBridged("VAE.get_sd")


def load_lora_for_models(model, clip, lora, strength_model, strength_clip):
    engine = getattr(model, "bridge_engine", None)
    if engine is None or not hasattr(engine, "load_lora"):
        raise NotBridged("comfy.sd.load_lora_for_models")
    return engine.load_lora(model, clip, lora, strength_model, strength_clip)


_SAFETENSORS_DTYPES = {
    "float32": "F32", "float16": "F16", "bfloat16": "BF16", "float64": "F64", "int8": "I8", "uint8": "U8",
    "int16": "I16", "int32": "I32", "int64": "I64", "bool": "BOOL", "float8_e4m3fn": "F8_E4M3",
    "float8_e5m2": "F8_E5M2",
}


def _write_safetensors(state_dict, path, metadata):
    """Stream a state dict to ``path`` one tensor at a time (no full in-memory copy)."""
    import json
    import struct
    import torch
    header, offset, order = {}, 0, []
    for key in sorted(state_dict):
        tensor = state_dict[key]
        if not isinstance(tensor, torch.Tensor):
            continue
        dtype = _SAFETENSORS_DTYPES.get(str(tensor.dtype).replace("torch.", ""))
        if dtype is None:
            raise NotBridged("comfy.sd.load_diffusion_model_state_dict", f"tensor dtype {tensor.dtype} ({key})")
        size = tensor.numel() * tensor.element_size()
        header[key] = {"dtype": dtype, "shape": list(tensor.shape), "data_offsets": [offset, offset + size]}
        offset += size
        order.append(key)
    if metadata:
        header["__metadata__"] = {str(key): str(value) for key, value in metadata.items()}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    partial = path.with_name(path.name + ".part")
    with open(partial, "wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        for key in order:
            tensor = state_dict[key].detach().to("cpu").contiguous().reshape(-1)
            handle.write(tensor.view(torch.uint8).numpy().tobytes())
    partial.replace(path)


def _same_checkpoint(path, state_dict, metadata):
    """The file holds exactly these tensor names and this metadata."""
    from safetensors import safe_open
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != set(state_dict.keys()):
                return False
            stored = handle.metadata() or {}
    except Exception:
        return False
    wanted = {str(key): str(value) for key, value in (metadata or {}).items()}
    return not wanted or stored == wanted


def _saved_copy(state_dict, metadata):
    """The file this node wrote from this state dict during this execution (save enabled).

    Only files written since the node started count: an older file with the same recipe
    could come from inputs that changed on disk since."""
    from pathlib import Path
    from . import utils
    from ... import context
    from .. import folder_paths
    execution = context.current()
    started = getattr(execution, "started", None)
    if started is None:
        return None
    horizon = started - 2  # file systems with coarse timestamps

    def fresh(path):
        try:
            return path.is_file() and path.stat().st_mtime >= horizon
        except OSError:
            return False

    saved = utils.SAVED_FILES.get(id(state_dict))
    if saved and saved[1] == len(state_dict) and fresh(Path(saved[0])) \
            and _same_checkpoint(Path(saved[0]), state_dict, metadata):
        return Path(saved[0])
    # Packs that write the file with their own code: same tensors and metadata, written now.
    root = Path(folder_paths.get_output_directory())
    candidates = []
    for path in root.rglob("*.safetensors"):
        if fresh(path):
            candidates.append((path.stat().st_mtime, path))
    for _, path in sorted(candidates, reverse=True)[:20]:
        if _same_checkpoint(path, state_dict, metadata):
            return path
    return None


_PURGED = False


def _temporary_folder():
    """Temporary models live as long as a result references them; leftovers of a previous
    SpaghUI process (whose result cache is gone) are removed on first use."""
    global _PURGED
    from pathlib import Path
    from .. import folder_paths
    folder = Path(folder_paths.get_temp_directory()) / "bridge_models"
    folder.mkdir(parents=True, exist_ok=True)
    if not _PURGED:
        _PURGED = True
        for stale in [*folder.glob("*.safetensors"), *folder.glob("*.part")]:
            stale.unlink(missing_ok=True)
    return folder


def _temporary_copy(state_dict, metadata):
    import logging
    import uuid
    folder = _temporary_folder()
    path = folder / f"model_{uuid.uuid4().hex[:12]}.safetensors"
    logging.getLogger("spaghui.comfy_bridge").info(
        "comfy.sd.load_diffusion_model_state_dict: writing the model to %s for SpaghUI's loader.", path)
    _write_safetensors(state_dict, path, metadata)
    return path


def _delete_when_unused(native, path):
    """Delete a temporary model once no result (SpaghUI's cache included) references it."""
    import weakref

    def remove(target=str(path)):
        from pathlib import Path
        try:
            Path(target).unlink(missing_ok=True)
        except OSError:  # still open (Windows): removed with the leftovers next start
            pass

    try:
        weakref.finalize(native, remove)
    except TypeError:  # not weak-referenceable: the next start removes it
        pass


def load_diffusion_model_state_dict(sd, model_options=None, metadata=None, **_options):
    """MODEL from a state dict: SpaghUI's loaders read files, so the weights come from the
    file the node just saved, or from a temporary copy (``tmp/comfy_bridge/bridge_models``)
    kept while a result references it. An unchanged node is not run again (SpaghUI's
    result cache), so the copy is only written when the merge itself runs."""
    if model_options:
        raise NotBridged("comfy.sd.load_diffusion_model_state_dict model_options", str(sorted(model_options)))
    if not sd:
        return None
    path = _saved_copy(sd, metadata)
    temporary = path is None
    if temporary:
        path = _temporary_copy(sd, metadata)
    from diffusion.values import QwenCheckpoint
    native = QwenCheckpoint.from_path("diffusion_model", str(path), 0, 0)
    if temporary:
        _delete_when_unused(native, path)
    from ...engines import ENGINES, engine_for
    if engine_for(native) is None:
        raise NotBridged("comfy.sd.load_diffusion_model_state_dict",
                         f"no bridge engine for this model family ({getattr(native, 'family', None)})")
    model = ENGINES.to_comfy(native, "MODEL")
    model.bridge_path = str(path)
    return model


def load_diffusion_model(unet_path, model_options=None, **_options):
    raise NotBridged("comfy.sd.load_diffusion_model", "use SpaghUI's native Load Diffusion Model node.")


def load_checkpoint_guess_config(*_, **__):
    raise NotBridged("comfy.sd.load_checkpoint_guess_config", "use SpaghUI's native loaders.")


def load_clip(*_, **__):
    raise NotBridged("comfy.sd.load_clip", "use SpaghUI's native text encoder loader.")
