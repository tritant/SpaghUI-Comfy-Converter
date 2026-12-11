"""``torchaudio.functional.resample`` fallback using SciPy's polyphase filter (SciPy ships with SpaghUI)."""
from math import gcd

import torch


def resample(waveform, orig_freq, new_freq, lowpass_filter_width=6, rolloff=0.99, resampling_method="sinc_interp_hann",
             beta=None):
    orig_freq, new_freq = int(orig_freq), int(new_freq)
    if orig_freq == new_freq:
        return waveform
    from scipy.signal import resample_poly
    factor = gcd(orig_freq, new_freq)
    data = waveform.detach().to("cpu", torch.float64).numpy()
    out = resample_poly(data, new_freq // factor, orig_freq // factor, axis=-1)
    return torch.from_numpy(out.copy()).to(device=waveform.device, dtype=waveform.dtype)
