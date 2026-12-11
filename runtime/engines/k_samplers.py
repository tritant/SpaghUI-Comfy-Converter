"""Sampling loops on a denoiser ``x0 = denoise(x, sigma)`` for flow (rectified) models.

Each loop follows the published method; the variants are the ones ComfyUI uses for flow
models (e.g. the rectified-flow form of Euler ancestral), so a converted pack that picks
one by name gets the same schedule of model calls and noise.
"""
import math

import torch


def noise_source(x, seed):
    """One Gaussian stream for the whole run, seeded like ComfyUI's default noise sampler."""
    generator = None
    if seed is not None:
        generator = torch.Generator(device=x.device)
        generator.manual_seed((int(seed) + (1 if x.device.type == "cpu" else 0)) % (1 << 64))
    return lambda: torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)


def _ancestral(sigma, following, eta=1.0):
    if not eta:
        return following, 0.0
    up = min(following, eta * (following ** 2 * (sigma ** 2 - following ** 2) / sigma ** 2) ** 0.5)
    return (following ** 2 - up ** 2) ** 0.5, up


def euler(denoise, x, sigmas, **_):
    for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
        denoised = denoise(x, sigma, index)
        x = x + (x - denoised) / sigma * (following - sigma)
    return x


def euler_ancestral(denoise, x, sigmas, seed=None, eta=1.0, **_):
    """Rectified-flow ancestral Euler: step to a lower sigma, then re-noise to the next one."""
    noise = noise_source(x, seed)
    for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
        denoised = denoise(x, sigma, index)
        if following == 0:
            x = denoised
            continue
        down = following * (1 + (following / sigma - 1) * eta)
        alpha_next, alpha_down = 1 - following, 1 - down
        renoise = (following ** 2 - down ** 2 * alpha_next ** 2 / alpha_down ** 2) ** 0.5
        ratio = down / sigma
        x = ratio * x + (1 - ratio) * denoised
        if eta > 0:
            x = (alpha_next / alpha_down) * x + noise() * renoise
    return x


def heun(denoise, x, sigmas, **_):
    for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
        denoised = denoise(x, sigma, index)
        slope = (x - denoised) / sigma
        step = following - sigma
        if following == 0:
            x = x + slope * step
            continue
        guess = x + slope * step
        slope_2 = (guess - denoise(guess, following, index)) / following
        x = x + (slope + slope_2) / 2 * step
    return x


def dpmpp_2m(denoise, x, sigmas, **_):
    previous = None
    for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
        denoised = denoise(x, sigma, index)
        t, t_next = -math.log(sigma), (-math.log(following) if following > 0 else math.inf)
        h = t_next - t
        decay = following / sigma
        if previous is None or following == 0:
            x = decay * x - math.expm1(-h) * denoised
        else:
            r = (t - (-math.log(sigmas[index - 1]))) / h
            corrected = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * previous
            x = decay * x - math.expm1(-h) * corrected
        previous = denoised
    return x


def lcm(denoise, x, sigmas, seed=None, **_):
    noise = noise_source(x, seed)
    for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
        x = denoise(x, sigma, index)
        if following > 0:
            x = following * noise() + (1.0 - following) * x
    return x


def res_multistep(denoise, x, sigmas, seed=None, eta=0.0, **_):
    """Second-order exponential multistep (arXiv 2308.02157), ancestral when eta > 0."""
    noise = noise_source(x, seed)
    previous, previous_down = None, None
    for index, (sigma, following) in enumerate(zip(sigmas, sigmas[1:])):
        denoised = denoise(x, sigma, index)
        down, up = _ancestral(sigma, following, eta)
        if down == 0 or previous is None:
            x = x + (x - denoised) / sigma * (down - sigma)
        else:
            t, t_old = -math.log(sigma), -math.log(previous_down)
            t_next, t_prev = -math.log(down), -math.log(sigmas[index - 1])
            h = t_next - t
            c2 = (t_prev - t_old) / h
            phi1 = math.expm1(-h) / -h
            phi2 = (phi1 - 1.0) / -h
            b1 = phi1 - phi2 / c2 if c2 else 0.0
            b2 = phi2 / c2 if c2 else 0.0
            b1, b2 = (0.0 if math.isnan(b1) else b1), (0.0 if math.isnan(b2) else b2)
            x = math.exp(-h) * x + h * (b1 * denoised + b2 * previous)
        if up > 0:
            x = x + noise() * up
        previous, previous_down = denoised, down
    return x


def res_multistep_ancestral(denoise, x, sigmas, seed=None, **_):
    return res_multistep(denoise, x, sigmas, seed=seed, eta=1.0)


SAMPLERS = {
    "euler": euler,
    "ddim": euler,
    "euler_ancestral": euler_ancestral,
    "heun": heun,
    "dpmpp_2m": dpmpp_2m,
    "lcm": lcm,
    "res_multistep": res_multistep,
    "res_multistep_ancestral": res_multistep_ancestral,
}
