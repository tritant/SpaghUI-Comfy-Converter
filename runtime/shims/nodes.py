"""``nodes`` module of ComfyUI: a subset of core node classes, implemented for the bridge."""
import os
from .comfy import model_management  # noqa: F401
from .comfy.samplers import KSampler as _KSampler  # noqa: F401

MAX_RESOLUTION = 16384
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
EXTENSION_WEB_DIRS = {}


def before_node_execution():
    from .comfy.model_management import throw_exception_if_processing_interrupted
    throw_exception_if_processing_interrupted()


def interrupt_processing(value=True):
    return None


class KSampler:
    """ComfyUI's KSampler node, delegated to the native engine of the model."""

    FUNCTION = "sample"
    RETURN_TYPES = ("LATENT",)

    def sample(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=1.0):
        return common_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise)


def common_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0,
                    disable_noise=False, start_step=None, last_step=None, force_full_denoise=False):
    import torch
    from .comfy import sample as comfy_sample
    from .comfy.nested_tensor import NestedTensor
    samples = comfy_sample.fix_empty_latent_channels(model, latent['samples'], latent.get('downscale_ratio_spacial'))
    if disable_noise:
        noise = NestedTensor([torch.zeros_like(x, device='cpu') for x in samples.tensors]) if getattr(samples, 'is_nested', False) else torch.zeros_like(samples, device='cpu')
    else:
        noise = comfy_sample.prepare_noise(samples, seed, latent.get('batch_index'))
    result = comfy_sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, samples,
                                 denoise=denoise, noise_mask=latent.get('noise_mask'), seed=seed,
                                 start_step=start_step, last_step=last_step, force_full_denoise=force_full_denoise)
    output = {key: value for key, value in latent.items() if key != 'downscale_ratio_spacial'}
    output['samples'] = result
    return (output,)


# --- Core nodes that packs import and call directly (written for the bridge, not copied from ComfyUI).

def _upscale_methods():
    return ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]


class LoraLoader:
    """Loads a LoRA file by name and mounts it through the model's native engine."""

    FUNCTION = "load_lora"
    RETURN_TYPES = ("MODEL", "CLIP")
    CATEGORY = "loaders"

    @classmethod
    def INPUT_TYPES(cls):
        from . import folder_paths
        return {"required": {
            "model": ("MODEL",), "clip": ("CLIP",),
            "lora_name": (folder_paths.get_filename_list("loras"),),
            "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
            "strength_clip": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
        }}

    def load_lora(self, model, clip, lora_name, strength_model, strength_clip):
        if not strength_model and not strength_clip:
            return model, clip
        from . import folder_paths
        from .comfy import sd, utils
        lora = utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_name), safe_load=True)
        return sd.load_lora_for_models(model, clip, lora, strength_model, strength_clip)


class LoraLoaderModelOnly(LoraLoader):
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_lora_model_only"

    def load_lora_model_only(self, model, lora_name, strength_model):
        return (self.load_lora(model, None, lora_name, strength_model, 0)[0],)


class CLIPTextEncode:
    """Encodes a prompt with the text encoder's own engine."""

    FUNCTION = "encode"
    RETURN_TYPES = ("CONDITIONING",)
    CATEGORY = "conditioning"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"multiline": True, "dynamicPrompts": True}), "clip": ("CLIP",)}}

    def encode(self, clip, text):
        if clip is None:
            raise RuntimeError("CLIPTextEncode received no text encoder (clip input is empty).")
        return (clip.encode_from_tokens_scheduled(clip.tokenize(text)),)


class EmptyLatentImage:
    FUNCTION = "generate"
    RETURN_TYPES = ("LATENT",)
    CATEGORY = "latent"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 1024, "min": 16, "max": MAX_RESOLUTION, "step": 8}),
            "height": ("INT", {"default": 1024, "min": 16, "max": MAX_RESOLUTION, "step": 8}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
        }}

    def generate(self, width, height, batch_size=1):
        import torch
        latent = torch.zeros([batch_size, 4, height // 8, width // 8])
        return ({"samples": latent, "downscale_ratio_spacial": 8},)


class ImageScale:
    FUNCTION = "upscale"
    RETURN_TYPES = ("IMAGE",)
    CATEGORY = "image/upscaling"
    upscale_methods = _upscale_methods()
    crop_methods = ["disabled", "center"]

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",), "upscale_method": (cls.upscale_methods,),
            "width": ("INT", {"default": 512, "min": 0, "max": MAX_RESOLUTION, "step": 1}),
            "height": ("INT", {"default": 512, "min": 0, "max": MAX_RESOLUTION, "step": 1}),
            "crop": (cls.crop_methods,),
        }}

    def upscale(self, image, upscale_method, width, height, crop):
        if not width and not height:
            return (image,)
        source_h, source_w = image.shape[1], image.shape[2]
        width = width or max(1, round(source_w * height / source_h))
        height = height or max(1, round(source_h * width / source_w))
        from .comfy.utils import common_upscale
        scaled = common_upscale(image.movedim(-1, 1), width, height, upscale_method, crop)
        return (scaled.movedim(1, -1),)


class ImageBatch:
    FUNCTION = "batch"
    RETURN_TYPES = ("IMAGE",)
    CATEGORY = "image"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image1": ("IMAGE",), "image2": ("IMAGE",)}}

    def batch(self, image1, image2):
        import torch
        if image2.shape[1:3] != image1.shape[1:3]:
            from .comfy.utils import common_upscale
            image2 = common_upscale(image2.movedim(-1, 1), image1.shape[2], image1.shape[1],
                                    "bilinear", "center").movedim(1, -1)
        channels = min(image1.shape[-1], image2.shape[-1])
        return (torch.cat((image1[..., :channels], image2[..., :channels]), dim=0),)


class SaveImage:
    """Writes PNG files and reports them in the node's UI result, like ComfyUI's image outputs."""

    FUNCTION = "save_images"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    CATEGORY = "image"

    def __init__(self):
        from . import folder_paths
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "filename_prefix": ("STRING", {"default": "ComfyUI"})},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    def save_images(self, images, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None):
        import numpy as np
        from PIL import Image
        from . import folder_paths
        filename_prefix += self.prefix_append
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, self.output_dir, images[0].shape[1], images[0].shape[0])
        saved = []
        for index, image in enumerate(images):
            pixels = np.clip(image.detach().float().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            name = f"{filename.replace('%batch_num%', str(index))}_{counter:05}_.png"
            Image.fromarray(pixels.squeeze(-1) if pixels.shape[-1] == 1 else pixels).save(
                os.path.join(folder, name), compress_level=self.compress_level)
            saved.append({"filename": name, "subfolder": subfolder, "type": self.type})
            counter += 1
        return {"ui": {"images": saved}}


class PreviewImage(SaveImage):
    def __init__(self):
        import random
        from . import folder_paths
        self.output_dir = folder_paths.get_temp_directory()
        self.type = "temp"
        self.prefix_append = "_temp_" + "".join(random.choice("abcdefghijklmnopqrstupvxyz") for _ in range(5))
        self.compress_level = 1

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}


class ConditioningCombine:
    FUNCTION = "combine"
    RETURN_TYPES = ("CONDITIONING",)
    CATEGORY = "conditioning"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning_1": ("CONDITIONING",), "conditioning_2": ("CONDITIONING",)}}

    def combine(self, conditioning_1, conditioning_2):
        return (list(conditioning_1) + list(conditioning_2),)


class ConditioningConcat:
    """Appends the first entry of ``conditioning_from`` to every entry's tokens."""

    FUNCTION = "concat"
    RETURN_TYPES = ("CONDITIONING",)
    CATEGORY = "conditioning"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning_to": ("CONDITIONING",), "conditioning_from": ("CONDITIONING",)}}

    def concat(self, conditioning_to, conditioning_from):
        import torch
        if not conditioning_from:
            return (conditioning_to,)
        appended = conditioning_from[0][0]
        return ([[torch.cat((entry[0], appended), 1), dict(entry[1])] for entry in conditioning_to],)


class ConditioningZeroOut:
    FUNCTION = "zero_out"
    RETURN_TYPES = ("CONDITIONING",)
    CATEGORY = "advanced/conditioning"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",)}}

    def zero_out(self, conditioning):
        import torch
        result = []
        for tokens, options in conditioning:
            options = dict(options)
            for key in ("pooled_output", "conditioning_lyrics"):
                if isinstance(options.get(key), torch.Tensor):
                    options[key] = torch.zeros_like(options[key])
            result.append([torch.zeros_like(tokens), options])
        return (result,)


class ConditioningSetTimestepRange:
    FUNCTION = "set_range"
    RETURN_TYPES = ("CONDITIONING",)
    CATEGORY = "advanced/conditioning"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",),
                             "start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                             "end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001})}}

    def set_range(self, conditioning, start, end):
        return ([[tokens, {**options, "start_percent": start, "end_percent": end}] for tokens, options in conditioning],)
