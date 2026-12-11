"""``latent_preview``: sampler callbacks report progress to the SpaghUI job."""
from . import comfy


def prepare_callback(model, steps, x0_output_dict=None):
    bar = comfy.utils.ProgressBar(steps)

    def callback(step, x0, x, total_steps):
        if x0_output_dict is not None:
            x0_output_dict["x0"] = x0
        bar.update_absolute(step + 1, total_steps, None)

    return callback


def get_previewer(device, latent_format):
    return None


def set_preview_method(method):
    return None
