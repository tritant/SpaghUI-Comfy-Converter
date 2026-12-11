"""Native MiniMax H3 engine: ComfyUI MODEL/CLIP/VAE/LATENT/CONDITIONING on SpaghUI's own H3 runtime.

Everything heavy is SpaghUI code: checkpoint readers, Qwen3-VL tower and vision,
video/audio encoders and decoders, the DiT blocks, LoRA mounting and DynamicVRAM
residency. This module only adapts ComfyUI's data contracts:

- LATENT: ``{"samples": NestedTensor((video [1,24,T,H/16,W/16], audio [1,32,2,T40]))}``
- CONDITIONING: ``[[qwen_states [1,L,5120], {"minimax_text_tags", "minimax_keyframes",
  "minimax_refs", ...}]]``
- CLIP.tokenize(prompt, images=..., minimax_ref_items=...) -> multimodal Qwen request
- VAE.encode(frames [N,H,W,3]) / VAE.decode(latent) and the audio VAE equivalents
- CFGGuider sampling: Euler on explicit sigmas, AV flow shifts 12/3, any denoise,
  keyframes at arbitrary frames together with references (ComfyUI packed layout).
"""
from dataclasses import dataclass, field, replace
import logging
import math

import torch

from .. import context
from ..bridge_errors import NotBridged
from . import register

LOG = logging.getLogger("spaghui.comfy_bridge")
FAMILY = "minimax_h3"
SHIFT_VIDEO = 12.0
SHIFT_AUDIO = 3.0
MIB = 2 ** 20
# Modulation row = 3 * time-bank index + modality (0 visual, 1 text, 2 audio), as in the native DiT.
MODALITY = {"text": 1, "video": 0, "cond": 0, "ref_img": 0, "audio": 2, "cond_audio": 2, "ref_audio": 2}


def _check():
    execution = context.current()
    return execution.check if execution is not None else (lambda: None)


def _runtime():
    from diffusion import qwen_runtime
    return qwen_runtime()


def _drop_allocator_cache():
    """Return PyTorch's cached CUDA blocks to the driver before the next H3 component loads.

    SpaghUI's DynamicVRAM counts cached-but-unused blocks as free memory. After a
    large component (e.g. the 13 GB Qwen tower), those blocks rarely fit the next
    model's layers, so new allocations go to the driver; on Windows with the
    sysmem fallback they silently land in shared memory instead of failing.
    The native H3 paths empty the cache at the same points.
    """
    if torch.cuda.is_available():
        import gc
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- model sampling

class ModelSamplingH3:
    """Discrete flow sampling (shift 12) as ComfyUI's ``model_sampling`` object."""

    def __init__(self, shift=SHIFT_VIDEO, timesteps=1000, audio_shift=SHIFT_AUDIO):
        self.shift = float(shift)
        self.audio_shift = float(audio_shift)
        self.multiplier = 1000
        t = torch.arange(1, timesteps + 1, dtype=torch.float32) / timesteps
        self.sigmas = self.time_shift(t)

    def time_shift(self, t):
        return self.shift * t / (1 + (self.shift - 1) * t)

    @property
    def sigma_min(self):
        return self.sigmas[0]

    @property
    def sigma_max(self):
        return self.sigmas[-1]

    @property
    def audio_scale(self):
        return self.shift / self.audio_shift

    def timestep(self, sigma):
        return sigma * self.multiplier

    def sigma(self, timestep):
        return self.time_shift(torch.as_tensor(timestep, dtype=torch.float32) / self.multiplier)

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return float(self.time_shift(torch.tensor(1.0 - percent)))

    def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
        return sigma * noise + (1.0 - sigma) * latent_image

    def inverse_noise_scaling(self, sigma, latent):
        return latent


def _streams(value, shapes=None):
    """NestedTensor / packed flat tensor / list -> [video, audio]."""
    tensors = getattr(value, "tensors", None)
    if tensors is not None:
        return list(tensors)
    if isinstance(value, (list, tuple)):
        return list(value)
    if shapes is None:
        raise ValueError("A packed MiniMax H3 latent needs its stream shapes.")
    from ..shims.comfy.utils import unpack_latents
    return unpack_latents(value, shapes)


class H3BaseModel:
    """``ModelPatcher.model`` of an H3 model: the hooks packs read or patch during masked sampling.

    ``scale_latent_inpaint`` gives the content injected into held regions at each step;
    ``_denoise_mask_conds`` turns the sampling mask into the per-row strength the DiT
    receives. Both can be replaced through ``ModelPatcher.add_object_patch``.
    """

    def __init__(self):
        from types import SimpleNamespace
        self.latent_format = SimpleNamespace(latent_channels=24)
        self.model_type = "flow"
        self.diffusion_model = None
        self.model_sampling = ModelSamplingH3()
        self.latent_shapes = None

    def audio_scale(self):
        if self.latent_shapes is None or len(self.latent_shapes) < 2:
            return 1.0
        return self.model_sampling.audio_scale

    def _token_grid(self, masks):
        """Per-element masks -> the strength grid the DiT can express, rounded up to 1/256."""
        video = masks[0].float()
        lead, (t, h, w) = video.shape[:-3], video.shape[-3:]
        flat = torch.nn.functional.pad(video.reshape(-1, t, h, w), (0, w % 2, 0, h % 2), mode="replicate")
        pooled = flat.reshape(-1, t, flat.shape[-2] // 2, 2, flat.shape[-1] // 2, 2).amax(dim=(3, 5))
        video = pooled.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)[..., :h, :w].reshape(*lead, t, h, w)
        grids = [video]
        if len(masks) > 1:
            audio = masks[1].float()
            grids.append(audio.amax(dim=1, keepdim=True).expand_as(audio).contiguous())
        return [torch.ceil(grid * 256.0) / 256.0 for grid in grids]

    def _denoise_mask_conds(self, denoise_mask, latent_shapes):
        if latent_shapes is None or len(latent_shapes) < 2:
            return {}
        video, audio = self._token_grid(_streams(denoise_mask, latent_shapes))
        result = {}
        if float(video.min()) < 1.0 - 1e-3:
            result["denoise_mask"] = video[:1, :1].clone()
        if float(audio.min()) < 1.0 - 1e-3:
            result["audio_denoise_mask"] = audio[:1].amax(dim=1, keepdim=True)
        return result

    def denoise_mask_conds(self, denoise_mask, latent_shapes):
        return self._denoise_mask_conds(denoise_mask, latent_shapes)

    def scale_latent_inpaint(self, sigma, noise, latent_image, x=None, denoise_mask=None, **kwargs):
        """Held regions enter at condition strength (video 0.999 clean), audio in the sampler's scale."""
        from ..shims.comfy.ldm.minimax.model import VISUAL_COND_TIMESTEP, time_shift_sigma
        from ..shims.comfy.nested_tensor import NestedTensor
        shapes = self.latent_shapes
        if shapes is None or len(shapes) < 2:
            return self.model_sampling.noise_scaling(sigma.reshape(-1, *([1] * (noise.ndim - 1))), noise, latent_image)
        clean = _streams(latent_image, shapes)
        noises = _streams(noise, shapes)
        clean[0] = VISUAL_COND_TIMESTEP * clean[0] + (1.0 - VISUAL_COND_TIMESTEP) * noises[0]
        scale = self.audio_scale()
        if scale != 1.0:
            sampling = self.model_sampling
            sigma_v = sigma.clamp(min=1e-6)
            sigma_a = time_shift_sigma(sigma_v, sampling.shift, sampling.audio_shift)
            factor = (sigma_v / sigma_a) / scale
            clean[1] = clean[1] * factor.reshape(-1, *([1] * (clean[1].ndim - 1))).to(clean[1].dtype)
        if x is None or denoise_mask is None:
            return NestedTensor(clean)
        masks = _streams(denoise_mask, shapes)
        grids = self._token_grid(masks)
        current = _streams(x, shapes)
        result = []
        for inject, now, mask, grid in zip(clean, current, masks, grids):
            weight = ((grid - mask) / (1.0 - mask).clamp(min=1e-6)).clamp(0.0, 1.0)
            weight = torch.where(mask < 1.0, weight, torch.zeros_like(weight))
            result.append(inject + weight.to(inject.dtype) * (now - inject))
        return NestedTensor(result)


@dataclass
class H3Tokens:
    prompt: str
    images: tuple = ()
    ref_items: tuple = ()
    options: dict = field(default_factory=dict)


# ---------------------------------------------------------------- engine

class H3Engine:
    family = FAMILY
    spatial_compression = 16
    temporal_compression = 4

    # --- value wrapping
    supported_object_patches = frozenset({"scale_latent_inpaint", "_denoise_mask_conds"})

    def wrap_model(self, native):
        from ..shims.comfy.model_patcher import ModelPatcher
        patcher = ModelPatcher(native=native, engine=self)
        patcher.model = H3BaseModel()
        return patcher

    def wrap_clip(self, native):
        from ..shims.comfy.sd import CLIP
        return CLIP(native=native, engine=self)

    def wrap_vae(self, native):
        from ..shims.comfy.sd import VAE
        vae = VAE(native=native, engine=self)
        vae.bridge_kind = _vae_kind(native)
        vae.audio_sample_rate = 32000
        vae.audio_sample_rate_output = 32000
        vae.latent_channels = 32 if vae.bridge_kind == "audio" else 24
        vae.downscale_ratio = 16
        vae.upscale_ratio = 16
        return vae

    def model_object(self, patcher, name):
        if name == "model_sampling":
            return patcher.model.model_sampling
        if name == "latent_format":
            return patcher.model.latent_format
        if hasattr(patcher.model, name):
            return getattr(patcher.model, name)
        raise NotBridged(f"ModelPatcher.get_model_object({name!r})", "MiniMax H3 engine")

    def to_comfy(self, value, comfy_type):
        from diffusion.minimax_h3.values import AVLatent
        if comfy_type == "LATENT" and isinstance(value, AVLatent):
            return latent_to_comfy(value)
        if comfy_type == "CONDITIONING":
            from diffusion.values import QwenConditioning
            if (type(value) is QwenConditioning and value.family == FAMILY
                    and isinstance(value.embeddings, torch.Tensor)):
                return [[value.embeddings, {}]]
        return None

    def to_native(self, value, comfy_type):
        if comfy_type == "LATENT" and isinstance(value, dict):
            return latent_to_native(value)
        if comfy_type == "MODEL" and getattr(value, "bridge_engine", None) is self:
            if value.object_patches or value.patches:
                return None
            return value.native
        return None

    # --- LoRA
    def load_lora(self, model, clip, lora, strength_model, strength_clip, **_):
        from diffusion.values import LoraAdapter
        from pathlib import Path
        path = getattr(lora, "bridge_path", None)
        if path is None:
            raise NotBridged("comfy.sd.load_lora_for_models", "only LoRA files loaded with comfy.utils.load_torch_file "
                             "can be mounted by SpaghUI (in-memory edited LoRA dictionaries are not supported).")
        new_model = model
        if strength_model:
            path = Path(path)
            stamp = path.stat()
            adapter = LoraAdapter(path, (stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_size), float(strength_model))
            new_model = model.clone()
            new_model.native = replace(model.native, loras=(*model.native.loras, adapter))
        if strength_clip:
            raise NotBridged("LoRA on the H3 text encoder")
        return new_model, clip

    # --- text encoder
    def tokenize(self, clip, text, images=None, minimax_ref_items=None, **options):
        images = tuple(images) if images is not None else ()
        items = tuple(minimax_ref_items) if minimax_ref_items is not None else ()
        return H3Tokens(str(text), images, items, options)

    def encode_from_tokens(self, clip, tokens, return_pooled=False, return_dict=False):
        states, tags = self._encode(clip, tokens)
        if return_dict:
            return {"cond": states, "pooled_output": None, "minimax_text_tags": tags}
        return (states, None) if return_pooled else states

    def encode_from_tokens_scheduled(self, clip, tokens, add_dict=None):
        states, tags = self._encode(clip, tokens)
        options = {"pooled_output": None, **(add_dict or {})}
        if tags is not None:
            options["minimax_text_tags"] = tags
        return [[states, options]]

    def _encode(self, clip, tokens):
        if not isinstance(tokens, H3Tokens):
            raise NotBridged("CLIP.encode_from_tokens", "tokens must come from the same CLIP.tokenize")
        encoder = clip.native
        if tokens.images:
            return _encode_multimodal(encoder, tokens.prompt, [("image", image) for image in tokens.images],
                                      labelled_images=True)
        if tokens.ref_items:
            return _encode_multimodal(encoder, tokens.prompt, [(item.get("type"), item) for item in tokens.ref_items])
        _clear_execution_dit()
        runtime = _runtime()
        conditioning = runtime.encode(encoder, tokens.prompt, _check())
        return conditioning.embeddings.float().clone(), None

    # --- VAE
    def encode(self, vae, pixels):
        if vae.bridge_kind == "audio":
            return _audio_encode(vae.native, pixels)
        return _video_encode(vae.native, pixels)

    def decode(self, vae, latent):
        if vae.bridge_kind == "audio":
            return _audio_decode(vae.native, latent)
        return _video_decode(vae.native, latent)

    # --- sampling
    def predict(self, guider, x, timestep, model_options, seed):
        raise NotBridged("CFGGuider.predict_noise", "use guider.sample(); single predictions are not exposed")

    def sample(self, guider, noise, latent_image, sampler, sigmas, *, denoise_mask=None, callback=None, seed=None):
        from .k_samplers import SAMPLERS
        sampler_name = getattr(sampler, "name", "euler")
        if sampler_name not in SAMPLERS:
            raise NotBridged(f"sampler {sampler_name!r}", "available with MiniMax H3: " + ", ".join(SAMPLERS))
        model = guider.model_patcher
        from ..shims.comfy.model_patcher import ModelPatcher
        # Foreign pack wrappers implement the same contract; validate even if
        # their local shim predates this guard.
        ModelPatcher.assert_supported(model)
        if any(key != "transformer_options" or value for key, value in getattr(guider, "model_options", {}).items()):
            raise NotBridged("CFGGuider.model_options", "custom sampling options are not applied")
        unsupported = sorted(set(model.object_patches) - MASK_HOOKS)
        if unsupported:
            raise NotBridged("ModelPatcher.add_object_patch(" + ", ".join(unsupported) + ")")
        positive = guider.original_conds.get("positive")
        negative = guider.original_conds.get("negative")
        cfg = float(getattr(guider, "cfg", 1.0))
        hooks = None
        if model.object_patches and denoise_mask is None:
            raise NotBridged("H3 mask hooks without a denoise mask", "the requested hooks would not be applied")
        if denoise_mask is not None:
            base = model.model
            hooks = _MaskHooks(
                model.object_patches.get("scale_latent_inpaint", base.scale_latent_inpaint),
                model.object_patches.get("_denoise_mask_conds", base._denoise_mask_conds),
                base, denoise_mask)
        return sample_av(model.native, positive, negative if cfg != 1.0 else None, cfg, noise, latent_image,
                         sigmas, seed=int(seed or 0), callback=callback, hooks=hooks, sampler=sampler_name)


MASK_HOOKS = frozenset({"scale_latent_inpaint", "_denoise_mask_conds"})


class _MaskHooks:
    def __init__(self, inpaint, conds, base, mask):
        self.inpaint, self.conds, self.base, self.mask = inpaint, conds, base, mask


ENGINE = H3Engine()
register(FAMILY, ENGINE)


def _vae_kind(native):
    from diffusion.minimax_h3.backend import vae_kind
    from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
    with open_h3_checkpoint(native.path) as checkpoint:
        kind = vae_kind(set(checkpoint.keys()))
    if kind is None:
        raise ValueError("This VAE is neither the MiniMax H3 video VAE nor its audio VAE.")
    return kind


# ---------------------------------------------------------------- latents

def latent_to_comfy(value):
    from ..shims.comfy.nested_tensor import NestedTensor
    g = value.geometry
    if value.video is None:
        video = torch.zeros(g.video_shape, dtype=torch.float32)
        audio = torch.zeros(g.audio_shape, dtype=torch.float32)
    else:
        video, audio = value.video.float(), value.audio.float()
    return {"samples": NestedTensor((video, audio))}


def latent_to_native(value):
    from diffusion.minimax_h3.values import AVGeometry, AVLatent
    samples = value.get("samples")
    tensors = getattr(samples, "tensors", None)
    if tensors is None or len(tensors) != 2 or value.get("noise_mask") is not None:
        return None
    video, audio = tensors
    if video.ndim != 5 or video.shape[:2] != (1, 24) or audio.ndim != 4 or audio.shape[:3] != (1, 32, 2):
        return None
    t = int(video.shape[2])
    if t < 2 or (t - 2) % 5:
        return None
    frames = 5 + 17 * ((t - 2) // 5)
    try:
        geometry = AVGeometry(int(video.shape[4]) * 16, int(video.shape[3]) * 16, frames)
        if geometry.audio_shape != tuple(audio.shape):
            return None
        return AVLatent(geometry, video.detach().float().cpu(), audio.detach().float().cpu())
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------- VAE

def _clear_execution_dit():
    execution = context.current()
    if execution is not None:
        execution.extras.pop('h3_cpu_dit', None)


def _operation(native):
    _clear_execution_dit()
    runtime = _runtime()
    return runtime, runtime.operation(native, _check())


def _video_encode(native, pixels):
    from diffusion.minimax_h3.backend import clear_other_models, residency, vae_kind
    from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
    from diffusion.minimax_h3.video_encoder import load_video_encoder
    if pixels.ndim == 5:
        pixels = pixels.reshape(-1, *pixels.shape[-3:])
    if pixels.ndim != 4 or pixels.shape[-1] < 3:
        raise ValueError("MiniMax H3 VAE encode expects frames [N,H,W,3].")
    x = pixels[..., :3].detach().float().cpu().clamp(0, 1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    runtime, operation = _operation(native)
    with operation as check:
        clear_other_models(runtime)
        _drop_allocator_cache()
        with open_h3_checkpoint(native.path) as checkpoint:
            if vae_kind(set(checkpoint.keys())) != "video":
                raise ValueError("Connect the MiniMax H3 video VAE.")
            model = load_video_encoder(checkpoint, check=check)
        with residency(runtime, native, model, "h3_video_encoder", 512 * MIB, check):
            latent = model.encode(x if x.shape[2] > 1 else x[:, :, 0], check=check).float().cpu()
        del model
    return latent


def _video_decode(native, latent):
    from diffusion.minimax_h3.backend import clear_other_models, residency, vae_kind
    from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
    from diffusion.minimax_h3.video_vae import load_video_decoder
    if getattr(latent, "is_nested", False):
        latent = latent.tensors[0]
    if latent.ndim != 5:
        raise ValueError("MiniMax H3 VAE decode expects a video latent [B,24,T,H,W].")
    runtime, operation = _operation(native)
    outputs = []
    with operation as check:
        clear_other_models(runtime)
        _drop_allocator_cache()
        with open_h3_checkpoint(native.path) as checkpoint:
            if vae_kind(set(checkpoint.keys())) != "video":
                raise ValueError("Connect the MiniMax H3 video VAE.")
            model = load_video_decoder(checkpoint, check=check)
        with residency(runtime, native, model, "h3_video_decoder", 1024 * MIB, check):
            for item in latent:
                chunks = [chunk.float().cpu() for chunk in model.iter_decode(item.unsqueeze(0).float(), check=check)]
                outputs.append(torch.cat(chunks, dim=2)[0])
        del model
    _drop_allocator_cache()
    # ComfyUI returns [B, T, H, W, 3] for video VAEs.
    return torch.stack(outputs).permute(0, 2, 3, 4, 1).contiguous()


def _audio_encode(native, waveform):
    from diffusion.minimax_h3.audio_encoder import load_audio_encoder
    from diffusion.minimax_h3.backend import clear_other_models, residency, vae_kind
    from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
    # ComfyUI audio VAEs take [B, L, C] at the VAE sample rate.
    x = waveform.detach().float().cpu()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    x = x.movedim(-1, 1)
    if x.shape[1] == 1:
        x = x.repeat(1, 2, 1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    x = x.clamp(-1, 1).contiguous()
    runtime, operation = _operation(native)
    with operation as check:
        clear_other_models(runtime)
        _drop_allocator_cache()
        with open_h3_checkpoint(native.path) as checkpoint:
            if vae_kind(set(checkpoint.keys())) != "audio":
                raise ValueError("Connect the MiniMax H3 audio VAE.")
            model = load_audio_encoder(checkpoint, check=check)
        with residency(runtime, native, model, "h3_audio_encoder", 512 * MIB, check):
            latent = model.encode(x.to(runtime.memory.device), check=check).float().cpu()
        del model
    return latent


def _audio_decode(native, latent):
    from diffusion.minimax_h3.audio_vae import load_audio_decoder
    from diffusion.minimax_h3.backend import clear_other_models, residency, vae_kind
    from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
    if getattr(latent, "is_nested", False):
        latent = latent.tensors[1]
    runtime, operation = _operation(native)
    with operation as check:
        clear_other_models(runtime)
        _drop_allocator_cache()
        with open_h3_checkpoint(native.path) as checkpoint:
            if vae_kind(set(checkpoint.keys())) != "audio":
                raise ValueError("Connect the MiniMax H3 audio VAE.")
            model = load_audio_decoder(checkpoint, check=check)
        with residency(runtime, native, model, "h3_audio_decoder", 512 * MIB, check):
            waveform = model.decode(latent.float().to(runtime.memory.device), check=check).float().cpu()
        del model
    _drop_allocator_cache()
    # ComfyUI audio VAEs return [B, L, C].
    return waveform.movedim(1, -1).contiguous()


# ---------------------------------------------------------------- multimodal Qwen

def _frames(value):
    """ComfyUI IMAGE tensor -> float frames [N,H,W,3] on CPU."""
    tensor = value.detach().float().cpu()
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    return tensor[..., :3].clamp(0, 1)


def _encode_multimodal(encoder, prompt, items, labelled_images=False):
    _clear_execution_dit()
    from diffusion.minimax_h3.backend import clear_other_models, residency
    from diffusion.minimax_h3.multimodal import encode_images, image_layout
    from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
    from diffusion.minimax_h3.text_encoder import load_text_tower
    from diffusion.minimax_h3.vision import load_vision, patchify
    visual_units = 0
    for kind, item in items:
        if kind == "image":
            visual_units += 1
        elif kind == "video":
            visual_units += max(1, (len(item.get("data", ())) + 1) // 2)
    max_pixels = min(1024 * 1024, max(1024, (3000 // max(1, visual_units)) * 1024))
    runtime = _runtime()
    with runtime.operation(encoder, _check()) as check:
        clear_other_models(runtime)
        _drop_allocator_cache()
        device = runtime.memory.device
        cuda = torch.device(device).type == "cuda"
        dtype = torch.bfloat16 if cuda else torch.float32
        if cuda:
            torch.cuda.empty_cache()
        with open_h3_checkpoint(encoder.path) as checkpoint:
            media = []
            images = []
            if visual_units:
                vision = load_vision(checkpoint, dtype=dtype)
                with residency(runtime, encoder, vision, "h3_vision", 512 * MIB, check):
                    def feature(frames):
                        check()
                        patches, grid = patchify(frames, max_pixels=max_pixels)
                        merged, deep = vision(patches.to(device), grid)
                        return merged.cpu(), tuple(z.cpu() for z in deep), grid
                    for kind, item in items:
                        if kind == "image":
                            data = item if labelled_images else item.get("data")
                            result = feature(_frames(data)[:1])
                            images.append(result)
                            media.append(("image", result))
                        elif kind == "video":
                            frames = _frames(item["data"])
                            stamps = [float(value) for value in item.get("timestamps") or
                                      [index / 2.0 for index in range(len(frames))]]
                            if len(frames) % 2:
                                frames = torch.cat((frames, frames[-1:]))
                                stamps.append(stamps[-1])
                            pairs = [((stamps[i] + stamps[i + 1]) / 2, feature(frames[i:i + 2]))
                                     for i in range(0, len(frames), 2)]
                            media.append(("video", pairs))
                        elif kind == "audio":
                            media.append(("audio", None))
                        else:
                            raise NotBridged(f"MiniMax H3 reference item type {kind!r}")
                del vision
                if cuda:
                    torch.cuda.empty_cache()
            else:
                media = [("audio", None) for kind, _ in items if kind == "audio"]
            tower = load_text_tower(checkpoint, dtype=dtype, check=check)
        layout = image_layout(prompt, images, media=None if labelled_images else media)
        with residency(runtime, encoder, tower, "h3_text", 512 * MIB, check):
            states, tags = encode_images(tower, layout, device, progress=lambda i, n: check())
            if not torch.isfinite(states).all():
                raise ValueError("Nonfinite MiniMax H3 multimodal conditioning.")
            states, tags = states.unsqueeze(0).float().cpu().contiguous(), tags.cpu().long()
        del tower
    return states, tags


# ---------------------------------------------------------------- sampling

def _conditioning(conditioning, name):
    if not conditioning:
        raise ValueError(f"MiniMax H3: {name} conditioning is empty.")
    if len(conditioning) != 1:
        raise NotBridged("MiniMax H3 conditioning lists with several entries (area/timestep combine)")
    states, options = conditioning[0]
    if not isinstance(states, torch.Tensor) or states.ndim != 3 or states.shape[0] != 1:
        raise ValueError("MiniMax H3 needs conditioning from its Qwen3-VL text encoder.")
    return states, options


def _patchify(latent):
    from diffusion.minimax_h3.packing import video_to_rows
    return video_to_rows(latent.detach().float().cpu())


def _augmented(rows, seed, strength):
    if strength >= 1.0:
        return rows
    noise = torch.randn(rows.shape, generator=torch.Generator(device="cpu").manual_seed(int(seed)), dtype=torch.float32)
    return strength * rows + (1.0 - strength) * noise


class _Prepared:
    """Static parts of one conditioning: text states, tags, and clean condition rows."""

    def __init__(self, dit, conditioning, device, seed, geometry):
        from diffusion.minimax_h3.packing import audio_to_rows
        from ..shims.comfy.ldm.minimax.model import AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP, PackedLayout
        states, options = conditioning
        self.text = dit.refine_text(states[0].to(device))
        tags = options.get("minimax_text_tags")
        self.tags = None if tags is None else torch.as_tensor(tags, dtype=torch.long).reshape(-1)
        if self.tags is not None and len(self.tags) != len(self.text):
            raise ValueError("MiniMax H3 text tags do not match the conditioning length.")
        keyframes = list(options.get("minimax_keyframes") or [])
        refs = list(options.get("minimax_refs") or [])
        visual_aug = float(options.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        audio_aug = float(options.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
        latent_t, latent_h, latent_w, audio_t = geometry
        for keyframe in keyframes:
            latent = keyframe.get("latent")
            if latent is not None and tuple(latent.shape[-2:]) != (latent_h, latent_w):
                raise ValueError("MiniMax H3 keyframe latents must match the target latent size.")
        self.layout = PackedLayout(len(self.text), latent_t, latent_h, latent_w, audio_t, keyframes=keyframes,
                                   refs=refs)
        self.rows = []
        for (start, stop, kind), source in zip(self.layout.segments, self.layout.sources):
            if source is None:
                continue
            owner = keyframes[source[1]] if source[0] == "keyframe" else refs[source[1]]
            if kind in ("cond", "ref_img"):
                rows = _augmented(_patchify(owner["latent"]), seed, visual_aug)
            else:
                rows = _augmented(audio_to_rows(owner["audio_latent"].detach().float().cpu()), seed + 1, audio_aug)
            if len(rows) != stop - start:
                raise ValueError(f"MiniMax H3 {kind} condition has {len(rows)} rows; layout expects {stop - start}.")
            self.rows.append((start, stop, kind, rows))
        self.visual_time = visual_aug
        self.audio_time = audio_aug


def _row_mask(mask, latent_t, latent_h, latent_w):
    """Video mask [.., T, H, W] -> one value per 2x2 patch row (max of the patch), row order (t, h, w)."""
    m = mask.reshape(-1, *mask.shape[-3:])[0].float()
    m = torch.nn.functional.pad(m, (0, latent_w - m.shape[-1], 0, latent_h - m.shape[-2]), mode="replicate")
    return m.reshape(latent_t, latent_h // 2, 2, latent_w // 2, 2).amax(dim=(2, 4)).reshape(-1)


def forward_packed(dit, prepared, video, audio, sigma_v, sigma_a, *, check=lambda: None,
                   progress=lambda i, n: None, video_mask=None, audio_mask=None):
    """One DiT evaluation on a ComfyUI-style packed sequence, using the native H3 modules.

    Returns noise-directed derivatives (video, audio) like the native predictor.
    ``video_mask`` [1,1,T,H,W] / ``audio_mask`` [1,1,2,T] (values in [0,1], 1 = generate)
    put each target row at its own strength: a row with mask m is denoised at m*sigma,
    held rows at most at the condition timestep, and their derivatives are scaled by m.
    """
    from diffusion.minimax_h3.layers import interpolate_curve, token_spans
    from diffusion.minimax_h3.packing import audio_to_rows, rows_to_audio, rows_to_video, video_to_rows
    from ..shims.comfy.ldm.minimax.model import AUDIO_COND_TIMESTEP, VISUAL_COND_TIMESTEP
    device = video.device
    layout = prepared.layout
    text = prepared.text.to(dit.compute_dtype)
    t_v, t_a = 1.0 - float(sigma_v), 1.0 - float(sigma_a)
    times = [t_v, t_a]
    bank = {"text": 0, "video": 0, "audio": 1}
    if any(kind in ("cond", "ref_img") for _, _, kind in layout.segments):
        bank["cond"] = bank["ref_img"] = len(times)
        times.append(max(t_v, prepared.visual_time))
    if any(kind in ("cond_audio", "ref_audio") for _, _, kind in layout.segments):
        bank["cond_audio"] = bank["ref_audio"] = len(times)
        times.append(max(t_a, prepared.audio_time))
    _, _, latent_t, latent_h, latent_w = video.shape
    row_banks = {}

    def per_row(values, pin, sigma):
        if values is None:
            return None
        values = values.to(device=device, dtype=torch.float32).reshape(-1)
        if bool((values >= 1.0 - 1e-3).all()):
            return None
        row_t = (1.0 - values * float(sigma)).clamp(max=pin)
        levels, inverse = torch.unique(row_t, return_inverse=True)
        offset = len(times)
        times.extend(float(level) for level in levels.tolist())
        return inverse + offset

    if video_mask is not None:
        row_banks["video"] = per_row(_row_mask(video_mask, latent_t, latent_h, latent_w),
                                     max(t_v, VISUAL_COND_TIMESTEP), sigma_v)
    if audio_mask is not None:
        row_banks["audio"] = per_row(audio_mask.reshape(-1, *audio_mask.shape[-2:])[0],
                                     max(t_a, AUDIO_COND_TIMESTEP), sigma_a)
    target_video = video_to_rows(video.float())
    target_audio = audio_to_rows(audio.float())
    rows = text.new_empty((layout.seq_len, dit.config.hidden))
    ids = torch.empty(layout.seq_len, device=device, dtype=torch.long)
    sources = {start: data for start, _, _, data in prepared.rows}
    for start, stop, kind in layout.segments:
        if kind == "text":
            rows[start:stop].copy_(text)
            if prepared.tags is None:
                ids[start:stop] = 3 * bank["text"] + MODALITY["text"]
            else:
                ids[start:stop] = 3 * bank["text"] + prepared.tags.to(device)
            continue
        data = target_video if kind == "video" else target_audio if kind == "audio" else sources[start]
        head = dit.audio_in if kind in ("audio", "cond_audio", "ref_audio") else dit.video_in
        for a, b in token_spans(stop - start):
            projected = head(data[a:b].to(device=device, dtype=torch.float32))
            rows[start + a:start + b].copy_(projected)
            del projected
        if row_banks.get(kind) is not None:
            ids[start:stop] = 3 * row_banks[kind] + MODALITY[kind]
        else:
            ids[start:stop] = 3 * bank[kind] + MODALITY[kind]
    positions = layout.position_ids.to(device=device).float()
    angles = (positions.unsqueeze(-1) * dit.inv_freq.float()).flatten(1)
    del positions
    times_tensor = torch.tensor(times, device=device, dtype=torch.float32)
    hidden = dit.stack(rows, times_tensor, ids, angles, check=check, progress=progress)
    del rows, ids, angles
    check()
    if row_banks.get("video") is None and row_banks.get("audio") is None:
        mod = dit.final_mod(interpolate_curve(dit.stack.time_table, times_tensor[:2])).reshape(2, 2, dit.config.hidden)
    else:
        mod = dit.final_mod(interpolate_curve(dit.stack.time_table, times_tensor)).reshape(-1, 2, dit.config.hidden)

    def output(segment, index, head, per_row_bank=None):
        result = segment.new_empty((len(segment), head.out_features), dtype=torch.float32)
        for a, b in token_spans(len(segment)):
            x = dit.final_norm(segment[a:b]).float()
            if per_row_bank is None:
                shift, scale = mod[index].unbind(0)
            else:
                picked = mod[per_row_bank[a:b]]
                shift, scale = picked[:, 0], picked[:, 1]
            x.mul_(1 + scale.float()).add_(shift.float())
            result[a:b].copy_(head(x))
        return result

    va, vb, _ = next(item for item in layout.segments if item[2] == "video")
    aa, ab, _ = next(item for item in layout.segments if item[2] == "audio")
    dv = output(hidden[va:vb], 0, dit.video_out, row_banks.get("video"))
    da = output(hidden[aa:ab], 1, dit.audio_out, row_banks.get("audio"))
    dv, da = -rows_to_video(dv, video.shape), -rows_to_audio(da)
    if video_mask is not None:
        dv = dv * video_mask.to(dv.device, dv.dtype)
    if audio_mask is not None:
        da = da * audio_mask.to(da.device, da.dtype)
    return dv, da


def _validate_sigmas(sigmas):
    values = [float(item) for item in torch.as_tensor(sigmas).flatten().tolist()]
    if len(values) < 2:
        raise ValueError("MiniMax H3 needs at least two sigmas.")
    if any(not math.isfinite(item) or not 0.0 <= item <= 1.0 for item in values):
        raise ValueError("MiniMax H3 sigmas must be finite values in [0, 1].")
    if any(a < b for a, b in zip(values, values[1:])):
        raise ValueError("MiniMax H3 sigmas must not increase.")
    return values


def euler_av(latent_video, latent_audio, noise_video, noise_audio, sigmas, predict, *, checkpoint=lambda: None,
             callback=None, video_shift=SHIFT_VIDEO, audio_shift=SHIFT_AUDIO):
    """AV Euler with the explicit audio coordinate of SpaghUI's native sampler, with given noise.

    With r = shift_v/shift_a the integrated audio variable is y = (r + (1-r)*sigma_v) * x_audio.
    The start is the flow interpolation of the latent and the noise at the first sigma.
    """
    from ..shims.comfy.ldm.minimax.model import time_shift_sigma
    ratio = video_shift / audio_shift
    start = sigmas[0]
    v = torch.lerp(latent_video.float(), noise_video.float().to(latent_video.device), start)
    a = torch.lerp(latent_audio.float(), noise_audio.float().to(latent_audio.device),
                   time_shift_sigma(start, video_shift, audio_shift))
    a = a * (ratio + (1 - ratio) * start)
    total = len(sigmas) - 1
    for step, (now, later) in enumerate(zip(sigmas, sigmas[1:])):
        checkpoint()
        if now == later:
            continue
        physical = a / (ratio + (1 - ratio) * now)
        sigma_a = time_shift_sigma(now, video_shift, audio_shift)
        dv, da = predict(v, physical, now, sigma_a)
        if dv.shape != v.shape or da.shape != physical.shape:
            raise ValueError("The H3 predictor returned incompatible velocities.")
        a = a + (later - now) * ((1 - ratio) * physical + (1 + (ratio - 1) * sigma_a) * da.float())
        v = v + (later - now) * dv.float()
        if callback is not None:
            from ..shims.comfy.nested_tensor import NestedTensor
            current = NestedTensor((v, a / (ratio + (1 - ratio) * later)))
            callback(step, current, current, total)
    checkpoint()
    return v, a / (ratio + (1 - ratio) * sigmas[-1])


def _prepare_masks(mask, shapes):
    """Sampling mask (NestedTensor, list or single video mask) -> one float mask per stream, at latent shape."""
    tensors = getattr(mask, "tensors", None)
    items = list(tensors) if tensors is not None else list(mask) if isinstance(mask, (list, tuple)) else [mask]
    items = items[:len(shapes)]
    result = []
    for index, shape in enumerate(shapes):
        if index >= len(items) or items[index] is None:
            result.append(torch.ones(shape))
            continue
        item = torch.as_tensor(items[index]).float().cpu()
        if tuple(item.shape) != tuple(shape):
            spatial = tuple(shape[2:])
            while item.ndim < len(shape):
                item = item.unsqueeze(0)
            item = item.reshape(-1, 1, *item.shape[-len(spatial):]) if item.shape[1] != shape[1] else item
            if tuple(item.shape[2:]) != spatial:
                mode = "trilinear" if len(spatial) == 3 else "bilinear" if len(spatial) == 2 else "linear"
                item = torch.nn.functional.interpolate(item, size=spatial, mode=mode, align_corners=False) \
                    if mode != "linear" else torch.nn.functional.interpolate(item, size=spatial, mode="linear")
            item = item.expand(-1, shape[1], *spatial)
            item = item[:1].expand(shape[0], *item.shape[1:]) if item.shape[0] != shape[0] else item
        result.append(item.clamp(0.0, 1.0).contiguous())
    return result


def euler_av_masked(latent_video, latent_audio, noise_video, noise_audio, sigmas, predict, hooks, *,
                    checkpoint=lambda: None, callback=None, video_shift=SHIFT_VIDEO, audio_shift=SHIFT_AUDIO):
    """Masked AV Euler in x0 space (held regions follow ``scale_latent_inpaint``).

    Sampler space: video as is, audio z = y / r where y is the native explicit audio carry,
    so z is a rectified flow between the clean audio latent and noise / r. Each model call
    sees x*m + inpaint*(1-m); the prediction is blended back to the clean latent by (1-m).
    """
    from ..shims.comfy.ldm.minimax.model import time_shift_sigma
    from ..shims.comfy.utils import pack_latents
    from ..shims.comfy.nested_tensor import NestedTensor
    ratio = video_shift / audio_shift
    device = latent_video.device
    clean = [latent_video.float(), latent_audio.float()]
    noises = [noise_video.float().to(device), noise_audio.float().to(device)]
    shapes = [tuple(item.shape) for item in clean]
    masks = [item.to(device) for item in _prepare_masks(hooks.mask, shapes)]
    packed_mask = pack_latents(masks)[0]
    packed_clean = pack_latents(clean)[0]
    packed_noise = pack_latents(noises)[0]
    hooks.base.latent_shapes = shapes
    conds = hooks.conds(packed_mask, shapes) or {}
    video_mask = conds.get("denoise_mask")
    audio_mask = conds.get("audio_denoise_mask")
    if video_mask is not None:
        video_mask = _streams(video_mask, shapes)[0] if getattr(video_mask, "tensors", None) is not None else video_mask
        video_mask = video_mask.float().to(device)
    if audio_mask is not None:
        audio_mask = audio_mask.float().to(device)
    start = sigmas[0]
    x = [start * noises[0] + (1 - start) * clean[0], start * (noises[1] / ratio) + (1 - start) * clean[1]]
    total = len(sigmas) - 1
    try:
        for step, (now, later) in enumerate(zip(sigmas, sigmas[1:])):
            checkpoint()
            if now == later:
                continue
            sigma = torch.tensor([float(now)], device=device)
            injected = hooks.inpaint(sigma=sigma, noise=packed_noise, latent_image=packed_clean,
                                     x=pack_latents(x)[0], denoise_mask=packed_mask)
            injected = [item.float().to(device) for item in _streams(injected, shapes)]
            x_in = [x[i] * masks[i] + injected[i] * (1 - masks[i]) for i in range(2)]
            sigma_a = time_shift_sigma(now, video_shift, audio_shift)
            carry = ratio + (1 - ratio) * now
            physical = x_in[1] * ratio / carry
            dv, da = predict(x_in[0], physical, now, sigma_a, video_mask, audio_mask)
            if dv.shape != x_in[0].shape or da.shape != physical.shape:
                raise ValueError("The H3 predictor returned incompatible velocities.")
            dz = ((1 - ratio) * physical + (1 + (ratio - 1) * sigma_a) * da.float()) / ratio
            denoised = [x_in[0] - now * dv.float(), x_in[1] - now * dz]
            denoised = [denoised[i] * masks[i] + clean[i] * (1 - masks[i]) for i in range(2)]
            if callback is not None:
                callback(step, NestedTensor(tuple(denoised)), NestedTensor(tuple(x)), total)
            if later == 0:
                x = denoised
            else:
                x = [x[i] + (later - now) * (x[i] - denoised[i]) / now for i in range(2)]
    finally:
        hooks.base.latent_shapes = None
    checkpoint()
    return x[0], x[1] * ratio / (ratio + (1 - ratio) * sigmas[-1])



def sample_av_generic(latent_video, latent_audio, noise_video, noise_audio, sigmas, predict, *, hooks=None,
                      sampler="euler", seed=None, checkpoint=lambda: None, callback=None,
                      video_shift=SHIFT_VIDEO, audio_shift=SHIFT_AUDIO):
    """Any sampler of ``k_samplers`` on the AV latent, optionally masked (held regions via ``hooks``).

    Sampler space is ComfyUI's: the video latent, and the audio carried as
    y = (r + (1-r)*sigma) * audio with r = shift_v / shift_a, which turns the AV pair into a
    single rectified flow between (video, r*audio) and noise. The denoiser returns x0 in
    that space; masked runs follow ``x*m + inpaint*(1-m)`` in and ``x0*m + clean*(1-m)`` out.
    """
    from ..shims.comfy.ldm.minimax.model import time_shift_sigma
    from ..shims.comfy.utils import pack_latents, unpack_latents
    from ..shims.comfy.nested_tensor import NestedTensor
    from .k_samplers import SAMPLERS
    loop = SAMPLERS.get(str(sampler))
    if loop is None:
        raise NotBridged(f"sampler {sampler!r}", "available with MiniMax H3: " + ", ".join(SAMPLERS))
    ratio = video_shift / audio_shift
    device = latent_video.device
    clean = [latent_video.float(), latent_audio.float().to(device) * ratio]
    shapes = [tuple(item.shape) for item in clean]
    packed_clean = pack_latents(clean)[0]
    packed_noise = pack_latents([noise_video.float().to(device), noise_audio.float().to(device)])[0]
    masks = packed_mask = video_mask = audio_mask = None
    if hooks is not None:
        masks = [item.to(device) for item in _prepare_masks(hooks.mask, shapes)]
        packed_mask = pack_latents(masks)[0]
        hooks.base.latent_shapes = shapes
        conds = hooks.conds(packed_mask, shapes) or {}
        video_mask = conds.get("denoise_mask")
        if video_mask is not None:
            video_mask = (_streams(video_mask, shapes)[0] if getattr(video_mask, "tensors", None) is not None
                          else video_mask).float().to(device)
        audio_mask = conds.get("audio_denoise_mask")
        if audio_mask is not None:
            audio_mask = audio_mask.float().to(device)
    total = len(sigmas) - 1

    def denoise(x, sigma, step):
        checkpoint()
        sigma = float(sigma)
        streams = unpack_latents(x, shapes)
        if masks is not None:
            injected = hooks.inpaint(sigma=torch.tensor([sigma], device=device), noise=packed_noise,
                                     latent_image=packed_clean, x=x, denoise_mask=packed_mask)
            injected = [item.float().to(device) for item in _streams(injected, shapes)]
            streams = [streams[i] * masks[i] + injected[i] * (1 - masks[i]) for i in range(2)]
        sigma_a = time_shift_sigma(sigma, video_shift, audio_shift)
        physical = streams[1] / (ratio + (1 - ratio) * sigma)
        dv, da = predict(streams[0], physical, sigma, sigma_a, video_mask, audio_mask)
        if dv.shape != streams[0].shape or da.shape != physical.shape:
            raise ValueError("The H3 predictor returned incompatible velocities.")
        dy = (1 - ratio) * physical + (1 + (ratio - 1) * sigma_a) * da.float()
        denoised = [streams[0] - sigma * dv.float(), streams[1] - sigma * dy]
        if masks is not None:
            denoised = [denoised[i] * masks[i] + clean[i] * (1 - masks[i]) for i in range(2)]
        if callback is not None:
            current = unpack_latents(x, shapes)
            callback(step, NestedTensor((denoised[0], denoised[1] / ratio)),
                     NestedTensor((current[0], current[1] / (ratio + (1 - ratio) * sigma))), total)
        return pack_latents(denoised)[0]

    start = float(sigmas[0])
    x = start * packed_noise + (1 - start) * packed_clean
    try:
        x = loop(denoise, x, [float(item) for item in sigmas], seed=seed)
    finally:
        if hooks is not None:
            hooks.base.latent_shapes = None
    checkpoint()
    video, carried = unpack_latents(x, shapes)
    return video, carried / (ratio + (1 - ratio) * float(sigmas[-1]))


def sample_av(native, positive, negative, cfg, noise, latent_image, sigmas, *, seed, callback=None, hooks=None,
              sampler="euler"):
    from diffusion.minimax_h3.backend import clear_other_models, residency
    from diffusion.minimax_h3.lora import mounted_loras
    from diffusion.minimax_h3.model import load_target_dit
    from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
    from studio_log import log
    from ..shims.comfy.nested_tensor import NestedTensor
    if cfg < 1.0 or not math.isfinite(cfg):
        raise ValueError("MiniMax H3 needs a finite CFG >= 1.")
    tensors = getattr(latent_image, "tensors", None)
    noises = getattr(noise, "tensors", None)
    if tensors is None or noises is None or len(tensors) != 2 or len(noises) != 2:
        raise ValueError("MiniMax H3 sampling expects an audiovisual NestedTensor latent.")
    video, audio = tensors
    if video.shape[0] != 1:
        raise NotBridged("MiniMax H3 batch size > 1")
    sigma_values = _validate_sigmas(sigmas)
    positive = _conditioning(positive, "positive")
    if negative is not None:
        negative = _conditioning(negative, "negative")
    geometry = (int(video.shape[2]), int(video.shape[3]), int(video.shape[4]), int(audio.shape[-1]))
    runtime = _runtime()
    with runtime.operation(native, _check()) as check:
        clear_other_models(runtime)
        _drop_allocator_cache()
        execution = context.current()
        # Only the unmounted CPU weights may survive between calls within one
        # node execution. Do not retain GPU hooks, LoRAs or another model.
        saved = execution.extras.pop('h3_cpu_dit', None) if execution is not None else None
        if saved is not None and saved[0] == native.identity:
            dit = saved[1]
        else:
            del saved
            with open_h3_checkpoint(native.path) as checkpoint:
                dit = load_target_dit(checkpoint, check=check)
        device = runtime.memory.device
        _drop_allocator_cache()
        execution = context.current()
        with mounted_loras(dit, native.loras, progress=log.info, check=check), residency(
                runtime, native, dit, "h3_dit", 0, check):
            prepared_positive = _Prepared(dit, positive, device, seed, geometry)
            prepared_negative = _Prepared(dit, negative, device, seed, geometry) if negative is not None else None
            count = len(sigma_values) - 1

            def predict(v, a, sigma_v, sigma_a, video_mask=None, audio_mask=None):
                masks = dict(video_mask=video_mask, audio_mask=audio_mask)
                result = forward_packed(dit, prepared_positive, v, a, sigma_v, sigma_a, check=check, **masks)
                if prepared_negative is None:
                    return result
                other = forward_packed(dit, prepared_negative, v, a, sigma_v, sigma_a, check=check, **masks)
                return tuple(n.float() + cfg * (p.float() - n.float()) for p, n in zip(result, other))

            step = {"index": 0}

            def counted(v, a, sigma_v, sigma_a, *masks):
                step["index"] += 1
                log.info("MiniMax H3 · Step %d/%d · sigma %.6f", step["index"], count, sigma_v)
                if execution is not None:
                    execution.progress((step["index"] - 1) / max(1, count))
                return predict(v, a, sigma_v, sigma_a, *masks)

            if hooks is None and sampler == "euler":
                out_video, out_audio = euler_av(video.to(device), audio.to(device), noises[0], noises[1],
                                                sigma_values, counted, checkpoint=check, callback=callback)
            elif sampler == "euler":
                out_video, out_audio = euler_av_masked(video.to(device), audio.to(device), noises[0], noises[1],
                                                       sigma_values, counted, hooks, checkpoint=check, callback=callback)
            else:
                out_video, out_audio = sample_av_generic(video.to(device), audio.to(device), noises[0], noises[1],
                                                         sigma_values, counted, hooks=hooks, sampler=sampler,
                                                         seed=seed, checkpoint=check, callback=callback)
        # No persistence between native nodes, and only retain if RAM permits.
        # Residency's finally restores CPU parameters; mounted_loras removes hooks.
        if execution is not None and native.memory_mode == 'dynamic':
            import psutil
            free = psutil.virtual_memory().available
            budget = int(native.ram_gib * 2**30)
            rss = psutil.Process().memory_info().rss
            if free >= 2**30 and (not budget or budget-rss >= 2**30):
                execution.extras['h3_cpu_dit'] = (native.identity, dit)
        del dit
    _drop_allocator_cache()
    if not (torch.isfinite(out_video).all() and torch.isfinite(out_audio).all()):
        raise ValueError("Nonfinite MiniMax H3 sampled latent.")
    return NestedTensor((out_video.float().cpu(), out_audio.float().cpu()))
