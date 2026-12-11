"""``comfy.model_management`` on top of SpaghUI's device policy and job control.

Interruption uses the running SpaghUI job checkpoint (stop *and* pause). Model
residency stays owned by SpaghUI's native runtime: load/unload calls are
accepted and translated to cache releases, never to a second memory manager.
"""
from enum import Enum
import gc

import psutil
import sys
import logging
import torch

from ... import context

InterruptProcessingException = context.InterruptProcessingException


class VRAMState(Enum):
    DISABLED = 0
    NO_VRAM = 1
    LOW_VRAM = 2
    NORMAL_VRAM = 3
    HIGH_VRAM = 4
    SHARED = 5


class CPUState(Enum):
    GPU = 0
    CPU = 1
    MPS = 2


cpu_state = CPUState.GPU if torch.cuda.is_available() else CPUState.CPU
vram_state = VRAMState.NORMAL_VRAM if torch.cuda.is_available() else VRAMState.DISABLED
set_vram_to = VRAMState.NORMAL_VRAM
DISABLE_SMART_MEMORY = False
current_loaded_models = []


def _total_ram_mib():
    try:
        import psutil
        return psutil.virtual_memory().total / (1024 * 1024)
    except Exception:  # pragma: no cover - psutil ships with SpaghUI
        return 0.0


total_ram = _total_ram_mib()


def get_torch_device():
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


def intermediate_device():
    return torch.device("cpu")


def unet_offload_device():
    return torch.device("cpu")


def text_encoder_offload_device():
    return torch.device("cpu")


def vae_offload_device():
    return torch.device("cpu")


def text_encoder_device():
    return get_torch_device()


def vae_device():
    return get_torch_device()


def unet_inital_load_device(parameters=0, dtype=None):
    return torch.device("cpu")


def is_device_cuda(device):
    return getattr(device, "type", str(device)).startswith("cuda")


def is_device_cpu(device):
    return getattr(device, "type", str(device)) == "cpu"


def is_device_mps(device):
    return getattr(device, "type", str(device)) == "mps"


def is_nvidia():
    return torch.cuda.is_available() and torch.version.cuda is not None


def is_amd():
    return torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None


def is_intel_xpu():
    return False


def should_use_bf16(device=None, model_params=0, prioritize_performance=True, manual_cast=False):
    return is_device_cuda(device or get_torch_device()) and torch.cuda.is_bf16_supported()


def should_use_fp16(device=None, model_params=0, prioritize_performance=True, manual_cast=False):
    return False


def unet_dtype(device=None, model_params=0, supported_dtypes=(torch.bfloat16, torch.float32), weight_dtype=None):
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def vae_dtype(device=None, allowed_dtypes=()):
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def text_encoder_dtype(device=None):
    return vae_dtype(device)


def get_autocast_device(device):
    return getattr(device, "type", "cuda")


def supports_dtype(device, dtype):
    return dtype in (torch.float32, torch.bfloat16, torch.float16)


def device_supports_non_blocking(device):
    return is_device_cuda(device)


def cast_to_device(tensor, device, dtype, copy=False):
    return tensor.to(device=device, dtype=dtype, copy=copy)


def get_total_memory(dev=None, torch_total_too=False):
    dev = dev or get_torch_device()
    if is_device_cuda(dev):
        total = torch.cuda.get_device_properties(dev).total_memory
        return (total, total) if torch_total_too else total
    total = psutil.virtual_memory().total
    return (total, total) if torch_total_too else total


def get_free_memory(dev=None, torch_free_too=False):
    dev = dev or get_torch_device()
    if is_device_cuda(dev):
        free, _ = torch.cuda.mem_get_info(dev)
        reserved = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        total = free + max(0, reserved)
        return (total, max(0, reserved)) if torch_free_too else total
    free = psutil.virtual_memory().available
    return (free, free) if torch_free_too else free


def minimum_inference_memory():
    return 1024 * 1024 * 1024


def extra_reserved_memory():
    return 400 * 1024 * 1024


def soft_empty_cache(force=False):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def empty_cache():
    soft_empty_cache(True)


def free_memory(memory_required, device, keep_loaded=()):
    soft_empty_cache()
    try:
        short = get_free_memory(device) < memory_required
    except Exception:
        short = False
    if short:
        # Not enough room: SpaghUI's resident models leave the device, as ComfyUI's would.
        if getattr(device, "type", str(device)) == "cpu":
            release_host_models()
        else:
            offload_host_models()
        soft_empty_cache(True)
        try:
            if get_free_memory(device) < memory_required:
                release_host_models()
                soft_empty_cache(True)
        except Exception:
            pass
    return []


def load_models_gpu(models, memory_required=0, force_patch_weights=False, minimum_memory_required=None,
                    force_full_load=False):
    # Native SpaghUI components load themselves with their own residency policy;
    # a pack's own torch modules are moved to the GPU here, after freeing cached blocks.
    soft_empty_cache()
    for model in models or ():
        loader = getattr(model, "bridge_prepare", None)
        if loader is not None:
            loader()


def load_model_gpu(model):
    load_models_gpu([model])


def loaded_models(only_currently_used=False):
    return []


def release_host_models():
    """Unload the models SpaghUI keeps resident between runs (transformer, text encoder, VAEs).

    They are reloaded from disk the next time a node needs them. Only an already
    started runtime is touched: nothing is imported or created here."""
    module = sys.modules.get("diffusion.qwen21")
    runtime = getattr(module, "runtime", None)
    if runtime is None:
        return False
    names = ("transformer", "text_encoder", "vae", "vae_encoder")
    loaded = any(getattr(runtime, name, None) is not None for name in names)
    try:
        runtime.release(*names)
    except Exception:  # never let a cleanup request break the pack
        logging.getLogger("spaghui.comfy_bridge").exception("Could not release SpaghUI's models.")
        return False
    return loaded


def offload_host_models():
    """Move SpaghUI's resident models out of VRAM, keeping their RAM copy when SpaghUI has one
    (ComfyUI's unload_all_models offloads to RAM too). SpaghUI's own policy decides: weights
    under its dynamic VRAM manager are offloaded, models it only keeps on the GPU are released."""
    module = sys.modules.get("diffusion.qwen21")
    runtime = getattr(module, "runtime", None)
    if runtime is None or not torch.cuda.is_available():
        return False
    park = getattr(runtime, "park_inactive", None)
    try:
        if park is not None:
            park("")  # no component is reserved: every inactive one is parked
        else:
            return release_host_models()
    except Exception:
        logging.getLogger("spaghui.comfy_bridge").exception("Could not offload SpaghUI's models.")
        return False
    return True


def unload_all_models():
    offload_host_models()
    soft_empty_cache(True)


def unload_model_and_clones(model, unload_additional_models=True, all_devices=False):
    release = getattr(model, "bridge_release", None)
    if release is not None:
        release()
    soft_empty_cache()
    return True


def unload_model_clones(model, unload_weights_only=True, force_unload=True):
    return None


def cleanup_models(keep_clone_weights_loaded=False):
    gc.collect()


def cleanup_models_gc():
    gc.collect()


def reset_cast_buffers():
    return None


def module_size(module):
    return sum(item.numel() * item.element_size() for item in module.state_dict().values())


def maximum_vram_for_weights(device=None):
    return get_total_memory(device) * 0.88


def pin_memory(tensor):
    return False


def unpin_memory(tensor):
    return False


def sync_stream(device, stream):
    return None


def get_offload_stream(device):
    return None


def interrupt_current_processing(value=True):
    # The browser uses SpaghUI's native stop button; this request is a no-op here.
    return None


def processing_interrupted():
    return context.interrupted()


def throw_exception_if_processing_interrupted():
    context.throw_if_interrupted()


def archive_model_dtypes(model):
    return None


OOM_EXCEPTION = getattr(torch.cuda, "OutOfMemoryError", MemoryError)


def intermediate_dtype():
    """dtype of intermediate tensors (images, masks) between nodes."""
    return torch.float32


def in_training():
    return False


def cast_to(weight, dtype=None, device=None, non_blocking=False, copy=False, stream=None, r=None):
    if r is not None:
        r.copy_(weight, non_blocking=non_blocking)
        return r
    return weight.to(device=device if device is not None else weight.device,
                     dtype=dtype if dtype is not None else weight.dtype, non_blocking=non_blocking, copy=copy)


def is_oom(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def raise_non_oom(error):
    """Re-raise an exception unless it is an out-of-memory error (callers then retry smaller)."""
    if not is_oom(error):
        raise error


def get_torch_device_name(device):
    """Readable device name, as shown in ComfyUI's logs."""
    if getattr(device, "type", None) == "cuda":
        try:
            return f"{device} : {torch.cuda.get_device_name(device)}"
        except Exception:  # noqa: BLE001 - a name is only informative
            return str(device)
    return str(getattr(device, "type", device))
