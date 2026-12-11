"""``comfy.model_detection``: what the bridge can tell from a diffusion state dict.

Architecture configs (``model_config_from_unet``) belong to ComfyUI's model classes,
which SpaghUI does not use: that lookup answers ``None`` (unknown), as ComfyUI does
for an unrecognized model.
"""

_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.model.", "net.", "model.")


def unet_prefix_from_state_dict(state_dict):
    """Common prefix of the diffusion weights ("" when the keys are not prefixed)."""
    keys = list(state_dict.keys())
    if not keys:
        return ""
    best, count = "", 0
    for prefix in _PREFIXES:
        found = sum(1 for key in keys if key.startswith(prefix))
        if found > count:
            best, count = prefix, found
    return best if count * 2 > len(keys) else ""


def model_config_from_unet(state_dict, unet_key_prefix, use_base_if_no_match=False, metadata=None):
    return None


def detect_unet_config(state_dict, key_prefix, metadata=None):
    return None
