"""``comfy.memory_management``: RAM release requests.

ComfyUI keeps model weights in a RAM cache that packs can trim. SpaghUI's equivalent
is the set of models it keeps resident between runs: a release request unloads them from
RAM and VRAM (they are reloaded from disk when needed) and reports the RAM returned.
``comfy.model_management.unload_all_models`` only empties the VRAM, like in ComfyUI.
"""
import gc


def _rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except Exception:  # pragma: no cover - psutil ships with SpaghUI
        return 0


def extra_ram_release(target):
    from . import model_management
    before = _rss()
    model_management.release_host_models()
    gc.collect()
    model_management.soft_empty_cache(True)
    return max(0, before - _rss())
