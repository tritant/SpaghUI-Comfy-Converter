"""``comfy.samplers`` front end. Sampling is delegated to the native engine of the model."""
import math

import torch

from ...bridge_errors import NotBridged

# Only samplers/schedulers with a native SpaghUI implementation are listed, so
# schemas never offer a choice that would silently run a different algorithm.
KSAMPLER_NAMES = ["euler", "euler_ancestral", "heun", "dpmpp_2m", "lcm", "res_multistep", "res_multistep_ancestral"]
SAMPLER_NAMES = KSAMPLER_NAMES + ["ddim"]
SCHEDULER_NAMES = ["simple", "normal", "sgm_uniform", "beta", "karras", "exponential",
                   "ddim_uniform", "linear_quadratic", "kl_optimal"]


class KSAMPLER:
    def __init__(self, sampler_function=None, extra_options=None, inpaint_options=None, name=None):
        self.sampler_function = sampler_function
        self.extra_options = dict(extra_options or {})
        self.inpaint_options = dict(inpaint_options or {})
        self.name = name


def ksampler(sampler_name, extra_options=None, inpaint_options=None):
    if sampler_name not in SAMPLER_NAMES:
        raise NotBridged(f"comfy.samplers.ksampler({sampler_name!r})",
                         "bridged samplers: " + ", ".join(SAMPLER_NAMES))
    return KSAMPLER(None, extra_options, inpaint_options, name=sampler_name)


def sampler_object(name):
    return ksampler(name)


def _model_sampling(source):
    getter = getattr(source, "get_model_object", None)
    return getter("model_sampling") if getter is not None else source


def _with_zero(values):
    return torch.tensor([float(item) for item in values] + [0.0], dtype=torch.float32)


# Schedulers, written from their definitions. ``model_sampling.sigmas`` is the
# ascending table of the model's discrete noise levels.

def _simple(model_sampling, steps):
    """Evenly spaced picks from the table, from the noisiest level down."""
    table = model_sampling.sigmas
    size = len(table)
    picks = [size - 1 - (index * size) // steps for index in range(steps)]
    return _with_zero(table[pick] for pick in picks)


def _uniform_in_time(model_sampling, steps, include_end):
    """Uniform in model timestep between the largest and the smallest noise level."""
    high = float(model_sampling.timestep(model_sampling.sigma_max))
    low = float(model_sampling.timestep(model_sampling.sigma_min))
    count = steps if include_end else steps + 1
    times = torch.linspace(high, low, count)
    if not include_end:
        times = times[:-1]
    return _with_zero(model_sampling.sigma(time) for time in times)


def _beta(model_sampling, steps, alpha=0.6, beta=0.6):
    """Table levels at the quantiles of a Beta(alpha, beta) law (dense at both ends)."""
    from scipy.stats import beta as law
    table = model_sampling.sigmas
    last = len(table) - 1
    quantiles = law.ppf([1.0 - index / steps for index in range(steps)], alpha, beta)
    picks = []
    for value in quantiles:
        pick = int(round(float(value) * last))
        if not picks or picks[-1] != pick:
            picks.append(pick)
    return _with_zero(table[pick] for pick in picks)


def _karras(low, high, steps, rho=7.0):
    """Karras et al. (2022): uniform steps in sigma^(1/rho)."""
    ramp = torch.linspace(0, 1, steps)
    values = (high ** (1 / rho) + ramp * (low ** (1 / rho) - high ** (1 / rho))) ** rho
    return torch.cat((values, values.new_zeros(1)))


def _exponential(low, high, steps):
    """Uniform steps in log sigma."""
    values = torch.linspace(math.log(high), math.log(low), steps).exp()
    return torch.cat((values, values.new_zeros(1)))


def _ddim_uniform(model_sampling, steps):
    """Every k-th level of the table, from the lowest up, then reversed."""
    table = model_sampling.sigmas
    first = 1
    values = [] if math.isclose(float(table[first]), 0, abs_tol=1e-5) else [0.0]
    if not values:
        steps += 1
    stride = max(len(table) // steps, 1)
    for index in range(first, len(table), stride):
        values.append(float(table[index]))
    return torch.tensor(values[::-1], dtype=torch.float32)


def _linear_quadratic(model_sampling, steps, threshold=0.025):
    """Linear in noise for the first half, quadratic after (from the Mochi schedule)."""
    if steps == 1:
        schedule = [1.0, 0.0]
    else:
        linear = steps // 2
        head = [index * threshold / linear for index in range(linear)]
        difference = linear - threshold * steps
        quadratic = steps - linear
        a = difference / (linear * quadratic ** 2)
        b = threshold / linear - 2 * difference / quadratic ** 2
        c = a * linear ** 2
        tail = [a * index ** 2 + b * index + c for index in range(linear, steps)]
        schedule = [1.0 - value for value in head + tail + [1.0]]
    return torch.tensor(schedule, dtype=torch.float32) * float(model_sampling.sigma_max)


def _kl_optimal(low, high, steps):
    """Uniform in arctan(sigma) between the extremes."""
    ramp = torch.arange(steps, dtype=torch.float32) / (steps - 1) if steps > 1 else torch.zeros(1)
    values = (ramp * math.atan(low) + (1 - ramp) * math.atan(high)).tan()
    return torch.cat((values, values.new_zeros(1)))


def calculate_sigmas(model_sampling, scheduler_name, steps):
    model_sampling = _model_sampling(model_sampling)
    steps = int(steps)
    if steps < 1:
        return torch.zeros(0)
    if scheduler_name == "simple":
        return _simple(model_sampling, steps)
    if scheduler_name == "normal":
        return _uniform_in_time(model_sampling, steps, include_end=True)
    if scheduler_name == "sgm_uniform":
        return _uniform_in_time(model_sampling, steps, include_end=False)
    if scheduler_name == "beta":
        return _beta(model_sampling, steps)
    low, high = float(model_sampling.sigma_min), float(model_sampling.sigma_max)
    if scheduler_name == "karras":
        return _karras(low, high, steps)
    if scheduler_name == "exponential":
        return _exponential(low, high, steps)
    if scheduler_name == "kl_optimal":
        return _kl_optimal(low, high, steps)
    if scheduler_name == "ddim_uniform":
        return _ddim_uniform(model_sampling, steps)
    if scheduler_name == "linear_quadratic":
        return _linear_quadratic(model_sampling, steps)
    raise NotBridged(f"comfy.samplers.calculate_sigmas({scheduler_name!r})")


def _engine(model):
    engine = getattr(model, "bridge_engine", None)
    if engine is None:
        raise NotBridged("comfy.samplers sampling", f"the connected model ({type(model).__name__}) "
                         "has no native SpaghUI sampling engine.")
    return engine


class CFGGuider:
    def __init__(self, model_patcher):
        self.model_patcher = model_patcher
        self.model_options = getattr(model_patcher, "model_options", {})
        self.original_conds = {}
        self.cfg = 1.0

    def set_conds(self, positive, negative):
        self.inner_set_conds(dict(positive=positive, negative=negative))

    def set_cfg(self, cfg):
        self.cfg = cfg

    def inner_set_conds(self, conds):
        for key, value in conds.items():
            self.original_conds[key] = value

    def __call__(self, *args, **kwargs):
        return self.predict_noise(*args, **kwargs)

    def predict_noise(self, x, timestep, model_options=None, seed=None):
        return _engine(self.model_patcher).predict(self, x, timestep, model_options or self.model_options, seed)

    def outer_sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                     disable_pbar=False, seed=None, latent_shapes=None):
        return self.sample(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed)

    def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False,
               seed=None, latent_shapes=None):
        if sigmas.shape[-1] <= 1:
            return latent_image
        if getattr(sampler, 'sampler_function', None) is not None or getattr(sampler, 'extra_options', None) or getattr(sampler, 'inpaint_options', None):
            raise NotBridged('Custom sampler options', 'not applied by the native engine')
        return _engine(self.model_patcher).sample(self, noise, latent_image, sampler, sigmas,
                                                   denoise_mask=denoise_mask, callback=callback, seed=seed)


class KSampler:
    """ComfyUI's KSampler object: a sigma schedule plus a CFG guider run on the model's native engine."""

    SCHEDULERS = SCHEDULER_NAMES
    SAMPLERS = SAMPLER_NAMES
    DISCARD_PENULTIMATE_SIGMA_SAMPLERS = set()

    def __init__(self, model, steps, device, sampler=None, scheduler=None, denoise=None, model_options=None):
        self.model = model
        self.device = device
        if sampler is not None and sampler not in SAMPLER_NAMES:
            raise NotBridged(f"Sampler {sampler!r}", "Supported samplers: Euler, Euler ancestral, Heun, DPM++ 2M, LCM, RES multistep, RES multistep ancestral, DDIM.")
        if scheduler is not None and scheduler not in SCHEDULER_NAMES:
            raise NotBridged(f"Scheduler {scheduler!r}")
        self.sampler = sampler or SAMPLER_NAMES[0]
        self.scheduler = scheduler or SCHEDULER_NAMES[0]
        self.denoise = denoise
        self.model_options = model_options or {}
        supported = getattr(getattr(model,'bridge_engine',None),'supported_model_options',())
        if any(key not in supported and (key != "transformer_options" or value) for key, value in self.model_options.items()):
            raise NotBridged("KSampler.model_options", "custom sampling options are not applied")
        self.set_steps(steps, denoise)

    def calculate_sigmas(self, steps):
        return calculate_sigmas(self.model, self.scheduler, steps)

    def set_steps(self, steps, denoise=None):
        """Partial denoise keeps the last ``steps`` intervals of a longer schedule."""
        self.steps = steps
        strength = 1.0 if denoise is None else float(denoise)
        if strength <= 0.0:
            self.sigmas = torch.zeros(0)
            return
        if strength >= 0.9999:
            self.sigmas = self.calculate_sigmas(steps)
            return
        full = self.calculate_sigmas(int(steps / strength))
        self.sigmas = full[len(full) - (steps + 1):]

    def sample(self, noise, positive, negative, cfg, latent_image=None, start_step=None, last_step=None,
               force_full_denoise=False, denoise_mask=None, sigmas=None, callback=None, disable_pbar=False,
               seed=None):
        schedule = (self.sigmas if sigmas is None else sigmas).clone()
        if last_step is not None and last_step + 1 < len(schedule):
            schedule = schedule[:last_step + 1].clone()
            if force_full_denoise:
                schedule[-1] = 0.0
        if start_step is not None:
            if start_step + 1 >= len(schedule):
                return latent_image if latent_image is not None else torch.zeros_like(noise)
            schedule = schedule[start_step:]
        guider = CFGGuider(self.model)
        guider.set_conds(positive, negative)
        guider.set_cfg(cfg)
        return guider.sample(noise, latent_image, sampler_object(self.sampler), schedule, denoise_mask, callback,
                             disable_pbar, seed)
