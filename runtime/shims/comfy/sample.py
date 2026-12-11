"""``comfy.sample`` noise helpers and the KSampler entry point."""
import torch

from .nested_tensor import NestedTensor


def prepare_noise(latent_image, seed, noise_inds=None):
    """Deterministic CPU noise from a seed, one stream per nested tensor."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if getattr(latent_image, "is_nested", False) and hasattr(latent_image, "tensors"):
        return NestedTensor([_noise(item, generator, noise_inds) for item in latent_image.tensors])
    return _noise(latent_image, generator, noise_inds)


def _noise(latent, generator, noise_inds):
    if noise_inds is None:
        return torch.randn(latent.size(), dtype=latent.dtype, layout=latent.layout, generator=generator, device="cpu")
    indices = torch.as_tensor(noise_inds)
    if indices.ndim != 1 or len(indices) != latent.shape[0] or indices.is_floating_point():
        raise ValueError('Invalid noise batch indices')
    if not len(indices):
        return torch.empty_like(latent, device='cpu')
    if int(indices.min()) < 0 or int(indices.max()) > 100000:
        raise ValueError('Noise batch index outside supported range 0..100000')
    unique, inverse = torch.unique(indices, return_inverse=True)
    noises = []
    for index in range(int(unique[-1]) + 1):
        noise = torch.randn([1] + list(latent.size())[1:], dtype=latent.dtype, layout=latent.layout,
                            generator=generator, device="cpu")
        if index in unique:
            noises.append(noise)
    return torch.cat([noises[i] for i in inverse], dim=0)


def fix_empty_latent_channels(model, latent_image, downscale_ratio_spacial=None, downscale_ratio_temporal=None):
    fixer = getattr(model, "bridge_fix_empty_latent", None)
    return fixer(latent_image) if fixer is not None else latent_image


def prepare_mask(noise_mask, shape, device):
    from . import utils
    if noise_mask is None:
        return None
    mask = torch.nn.functional.interpolate(noise_mask.reshape((-1, 1, noise_mask.shape[-2], noise_mask.shape[-1])),
                                           size=(shape[-2], shape[-1]), mode="bilinear")
    mask = torch.cat([mask] * shape[1], dim=1)
    return utils.repeat_to_batch_size(mask, shape[0]).to(device)


def sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=1.0,
           disable_noise=False, start_step=None, last_step=None, force_full_denoise=False, noise_mask=None,
           sigmas=None, callback=None, disable_pbar=False, seed=None):
    if disable_noise:
        noise = NestedTensor([torch.zeros_like(x, device='cpu') for x in latent_image.tensors]) if getattr(latent_image, 'is_nested', False) else torch.zeros_like(latent_image, device='cpu')
    from . import samplers
    sampler = samplers.KSampler(model, steps=steps, device=None, sampler=sampler_name, scheduler=scheduler,
                                denoise=denoise, model_options=getattr(model, "model_options", {}))
    return sampler.sample(noise, positive, negative, cfg=cfg, latent_image=latent_image, start_step=start_step,
                          last_step=last_step, force_full_denoise=force_full_denoise, denoise_mask=noise_mask,
                          sigmas=sigmas, callback=callback, disable_pbar=disable_pbar, seed=seed)


def sample_custom(model, noise, cfg, sampler, sigmas, positive, negative, latent_image, noise_mask=None,
                  callback=None, disable_pbar=False, seed=None):
    from . import samplers
    guider = samplers.CFGGuider(model)
    guider.set_conds(positive, negative)
    guider.set_cfg(cfg)
    return guider.sample(noise, latent_image, sampler, sigmas, denoise_mask=noise_mask, callback=callback,
                         disable_pbar=disable_pbar, seed=seed)
