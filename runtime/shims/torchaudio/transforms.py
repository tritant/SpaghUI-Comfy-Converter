"""``torchaudio.transforms.Resample`` module wrapper."""
import torch

from .functional import resample


class Resample(torch.nn.Module):
    def __init__(self, orig_freq=16000, new_freq=16000, **kwargs):
        super().__init__()
        self.orig_freq, self.new_freq, self.kwargs = orig_freq, new_freq, kwargs

    def forward(self, waveform):
        return resample(waveform, self.orig_freq, self.new_freq)
