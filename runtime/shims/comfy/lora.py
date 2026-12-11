"""``comfy.lora``: LoRA patches read from a state dict and applied to weights.

Written for the bridge (not ComfyUI code). Supported patch kinds: LoRA (with alpha,
LoCon mid weight and DoRA scale), LoHa, LoKr (without Tucker cores), ``diff``,
``diff_b`` and ``set``. Data structures follow ComfyUI's: a patch dictionary maps
a model key (or ``(key, offset)``) to an adapter object with ``name`` and
``weights``, or to a ``("diff", (tensor,))`` / ``("set", (tensor,))`` tuple; a
patch list holds ``(strength, adapter, strength_model, offset, function)``.
"""
import logging

import torch

from ...bridge_errors import NotBridged

LOG = logging.getLogger("spaghui.comfy_bridge")

# (up, down) key suffix pairs used by the common LoRA trainers.
_LORA_NAMES = (
    (".lora_up.weight", ".lora_down.weight"),          # kohya
    ("_lora.up.weight", "_lora.down.weight"),          # diffusers (old)
    (".lora_B.weight", ".lora_A.weight"),              # PEFT
    (".lora.up.weight", ".lora.down.weight"),          # diffusers
    (".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"),
    (".lora_B", ".lora_A"),
)


class _Adapter:
    """A loaded patch: ``name`` and ``weights`` like ComfyUI's adapters."""

    def __init__(self, name, loaded_keys, weights):
        self.name = name
        self.loaded_keys = loaded_keys
        self.weights = weights

    def calculate_weight(self, weight, key, strength, strength_model, offset, function,
                         intermediate_dtype=torch.float32, original_weight=None):
        if self.name == "lora":
            return _apply_lora(weight, self.weights, strength, function, intermediate_dtype)
        if self.name == "loha":
            return _apply_loha(weight, self.weights, strength, function, intermediate_dtype)
        if self.name == "lokr":
            return _apply_lokr(weight, self.weights, strength, function, intermediate_dtype)
        raise NotBridged(f"comfy.lora {self.name} patch")


class LoRAAdapter(_Adapter):
    def __init__(self, loaded_keys, weights):
        super().__init__("lora", loaded_keys, weights)


def _get(lora, key, loaded):
    value = lora.get(key)
    if value is not None:
        loaded.add(key)
    return value


def load_lora(lora, to_load, log_missing=True):
    """``to_load`` maps LoRA module names to model keys (or ``(key, offset)``)."""
    patches = {}
    loaded = set()
    for name, target in to_load.items():
        alpha = _get(lora, f"{name}.alpha", loaded)
        alpha = float(alpha.item()) if isinstance(alpha, torch.Tensor) else alpha
        dora = _get(lora, f"{name}.dora_scale", loaded)

        for up_suffix, down_suffix in _LORA_NAMES:
            up = lora.get(name + up_suffix)
            down = lora.get(name + down_suffix)
            if up is not None and down is not None:
                loaded.update((name + up_suffix, name + down_suffix))
                mid = _get(lora, f"{name}.lora_mid.weight", loaded)
                reshape = _get(lora, f"{name}.reshape_weight", loaded)
                reshape = reshape.tolist() if isinstance(reshape, torch.Tensor) else reshape
                patches[target] = LoRAAdapter(loaded, (up, down, alpha, mid, dora, reshape))
                break
        else:
            w1_a = lora.get(f"{name}.hada_w1_a")
            w1_b = lora.get(f"{name}.hada_w1_b")
            w2_a = lora.get(f"{name}.hada_w2_a")
            w2_b = lora.get(f"{name}.hada_w2_b")
            if None not in (w1_a, w1_b, w2_a, w2_b):
                loaded.update(f"{name}.{part}" for part in ("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"))
                t1 = _get(lora, f"{name}.hada_t1", loaded)
                t2 = _get(lora, f"{name}.hada_t2", loaded)
                patches[target] = _Adapter("loha", loaded, (w1_a, w1_b, alpha, w2_a, w2_b, t1, t2, dora))
            else:
                parts = {part: _get(lora, f"{name}.{part}", loaded)
                         for part in ("lokr_w1", "lokr_w2", "lokr_w1_a", "lokr_w1_b", "lokr_w2_a", "lokr_w2_b", "lokr_t2")}
                if any(value is not None for value in parts.values()):
                    patches[target] = _Adapter("lokr", loaded, (
                        parts["lokr_w1"], parts["lokr_w2"], alpha, parts["lokr_w1_a"], parts["lokr_w1_b"],
                        parts["lokr_w2_a"], parts["lokr_w2_b"], parts["lokr_t2"], dora))

        diff = _get(lora, f"{name}.diff", loaded)
        if diff is not None:
            patches[target] = ("diff", (diff,))
        diff_bias = _get(lora, f"{name}.diff_b", loaded)
        if diff_bias is not None:
            key = target[0] if isinstance(target, tuple) else target
            if isinstance(key, str) and key.endswith(".weight"):
                patches[key[:-len(".weight")] + ".bias"] = ("diff", (diff_bias,))
        replacement = _get(lora, f"{name}.set_weight", loaded)
        if replacement is not None:
            patches[target] = ("set", (replacement,))
    if log_missing:
        for key in lora:
            if key not in loaded:
                LOG.warning("lora key not loaded: %s", key)
    return patches


def model_lora_keys_unet(model, key_map=None):
    """LoRA module names for a model's diffusion weights (common naming conventions)."""
    key_map = {} if key_map is None else key_map
    state = model.state_dict() if hasattr(model, "state_dict") else dict(model)
    for key in state:
        if key.startswith("diffusion_model.") and key.endswith(".weight"):
            base = key[len("diffusion_model."):-len(".weight")]
            key_map[f"diffusion_model.{base}"] = key
            key_map[base] = key
            key_map[f"lora_unet_{base.replace('.', '_')}"] = key
            key_map[f"transformer.{base}"] = key
    return key_map


def model_lora_keys_clip(model, key_map=None):
    raise NotBridged("comfy.lora.model_lora_keys_clip", "text encoder LoRA keys are handled by SpaghUI natively")


def _scale(alpha, rank):
    return alpha / rank if alpha is not None and rank else 1.0


def _finish(weight, delta, strength, function, dora, intermediate_dtype):
    """Add ``strength * delta`` to ``weight`` (DoRA: rescale to the learned magnitude)."""
    function = function or (lambda value: value)
    if dora is None:
        weight += function(strength * delta).to(weight.dtype)
        return weight
    dora = dora.to(device=weight.device, dtype=intermediate_dtype)
    # Unscaled update, then per-column (or per-row) magnitude from the DoRA scale.
    original = weight.to(intermediate_dtype)
    updated = original + function(delta).to(intermediate_dtype)
    if dora.shape[0] == updated.shape[0]:
        # Magnitude per output row: normalized by the rows of the weight before the update.
        norm = original.reshape(original.shape[0], -1).norm(dim=1, keepdim=True)
        norm = norm.reshape(original.shape[0], *[1] * (original.dim() - 1))
    else:
        flipped = updated.transpose(0, 1)
        norm = flipped.reshape(flipped.shape[0], -1).norm(dim=1, keepdim=True)
        norm = norm.reshape(flipped.shape[0], *[1] * (flipped.dim() - 1)).transpose(0, 1)
    updated = updated * (dora / (norm + torch.finfo(intermediate_dtype).eps))
    if strength == 1.0:
        weight.copy_(updated.to(weight.dtype))
    else:
        weight += (strength * (updated - original)).to(weight.dtype)
    return weight


def _apply_lora(weight, weights, strength, function, intermediate_dtype):
    up, down, alpha, mid, dora, reshape = weights
    if reshape is not None:
        raise NotBridged("comfy.lora reshape_weight")
    device = weight.device
    up = up.to(device=device, dtype=intermediate_dtype)
    down = down.to(device=device, dtype=intermediate_dtype)
    scale = _scale(alpha, down.shape[0])
    if mid is not None:
        # LoCon with a Tucker core: fold the core into the down projection.
        mid = mid.to(device=device, dtype=intermediate_dtype)
        shape = [down.shape[1], down.shape[0], mid.shape[2], mid.shape[3]]
        down = torch.mm(down.transpose(0, 1).flatten(start_dim=1), mid.transpose(0, 1).flatten(start_dim=1))
        down = down.reshape(shape).transpose(0, 1)
    delta = torch.mm(up.flatten(start_dim=1), down.flatten(start_dim=1)).reshape(weight.shape)
    return _finish(weight, delta * scale, strength, function, dora, intermediate_dtype)


def _apply_loha(weight, weights, strength, function, intermediate_dtype):
    w1_a, w1_b, alpha, w2_a, w2_b, t1, t2, dora = weights
    if t1 is not None or t2 is not None:
        raise NotBridged("comfy.lora LoHa with Tucker cores")
    device = weight.device
    cast = lambda value: value.to(device=device, dtype=intermediate_dtype)  # noqa: E731
    scale = _scale(alpha, w1_b.shape[0])
    delta = (torch.mm(cast(w1_a), cast(w1_b)) * torch.mm(cast(w2_a), cast(w2_b))).reshape(weight.shape)
    return _finish(weight, delta * scale, strength, function, dora, intermediate_dtype)


def _apply_lokr(weight, weights, strength, function, intermediate_dtype):
    w1, w2, alpha, w1_a, w1_b, w2_a, w2_b, t2, dora = weights
    if t2 is not None:
        raise NotBridged("comfy.lora LoKr with a Tucker core")
    device = weight.device
    cast = lambda value: value.to(device=device, dtype=intermediate_dtype)  # noqa: E731
    rank = None
    if w1 is None:
        rank = w1_b.shape[0]
        w1 = torch.mm(cast(w1_a), cast(w1_b))
    if w2 is None:
        rank = w2_b.shape[0]
        w2 = torch.mm(cast(w2_a), cast(w2_b).flatten(start_dim=1))
    w2 = cast(w2)
    if w2.dim() == 4:
        w1 = cast(w1).unsqueeze(2).unsqueeze(2)
    delta = torch.kron(cast(w1), w2).reshape(weight.shape)
    scale = _scale(alpha, rank) if rank else 1.0
    return _finish(weight, delta * scale, strength, function, dora, intermediate_dtype)


def calculate_weight(patches, weight, key, intermediate_dtype=torch.float32, original_weights=None):
    """Apply ``patches`` (strength, adapter, strength_model, offset, function) to ``weight``."""
    for strength, value, strength_model, offset, function in (tuple(patch) + (None,) * (5 - len(patch))
                                                              for patch in patches):
        target = weight
        if offset is not None:
            target = weight.narrow(offset[0], offset[1], offset[2])
        if strength_model not in (None, 1.0):
            target *= strength_model
        if isinstance(value, list):
            raise NotBridged("comfy.lora nested patch lists")
        if isinstance(value, tuple):
            kind, payload = value[0], value[1]
            if kind == "diff":
                diff = payload[0].to(device=target.device, dtype=intermediate_dtype)
                if tuple(diff.shape) != tuple(target.shape):
                    LOG.warning("WARNING SHAPE MISMATCH %s WEIGHT NOT MERGED %s != %s", key, tuple(diff.shape),
                                tuple(target.shape))
                    continue
                target += (function or (lambda item: item))(strength * diff).to(target.dtype)
            elif kind == "set":
                target.copy_(payload[0].to(device=target.device, dtype=target.dtype))
            else:
                raise NotBridged(f"comfy.lora {kind} patch")
            continue
        value.calculate_weight(target, key, strength, strength_model, offset, function, intermediate_dtype)
    return weight
