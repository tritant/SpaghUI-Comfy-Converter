"""Latent helper nodes, implemented for the bridge."""


class LatentBatch:
    FUNCTION = "batch"
    RETURN_TYPES = ("LATENT",)
    CATEGORY = "latent/batch"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples1": ("LATENT",), "samples2": ("LATENT",)}}

    def batch(self, samples1, samples2):
        import torch
        first, second = samples1["samples"], samples2["samples"]
        if first.shape[1:] != second.shape[1:]:
            from ..comfy.utils import common_upscale
            second = common_upscale(second, first.shape[-1], first.shape[-2], "bilinear", "center")
        result = dict(samples1)
        result["samples"] = torch.cat((first, second), dim=0)
        indexes = samples1.get("batch_index", list(range(first.shape[0])))
        following = samples2.get("batch_index", list(range(second.shape[0])))
        offset = max(indexes) + 1 - min(following)
        result["batch_index"] = list(indexes) + [index + offset for index in following]
        result.pop("noise_mask", None)
        return (result,)
