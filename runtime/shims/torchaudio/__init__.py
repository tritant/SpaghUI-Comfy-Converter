"""Small ``torchaudio`` fallback (used only when torchaudio is not installed)."""
import torch

from . import functional, transforms  # noqa: F401

__version__ = "0.0-spaghui-bridge"


def load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, format=None, **_):
    import soundfile
    stop = None if num_frames is None or num_frames < 0 else frame_offset + num_frames
    try:
        data, rate = soundfile.read(str(uri), start=frame_offset, stop=stop, dtype="float32", always_2d=True)
    except RuntimeError:
        data, rate = _ffmpeg_load(uri)
        data = data[frame_offset:stop]
    tensor = torch.from_numpy(data.T.copy() if channels_first else data.copy())
    return tensor, int(rate)


def _ffmpeg_load(uri):
    import json
    import shutil
    import subprocess
    import numpy as np
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("Loading this audio format requires FFmpeg on PATH.")
    info = json.loads(subprocess.run([ffprobe, "-v", "error", "-print_format", "json", "-show_streams", str(uri)],
                                     capture_output=True, check=True).stdout)
    stream = next(item for item in info["streams"] if item.get("codec_type") == "audio")
    channels, rate = int(stream.get("channels") or 2), int(stream.get("sample_rate") or 48000)
    pcm = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(uri), "-vn", "-f", "f32le", "-ac",
                          str(channels), "-ar", str(rate), "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(pcm, dtype=np.float32).reshape(-1, channels), rate


def save(uri, src, sample_rate, channels_first=True, format=None, **_):
    import soundfile
    data = src.detach().cpu().float().numpy()
    soundfile.write(str(uri), data.T if channels_first else data, int(sample_rate), format=format)


def info(uri):
    import soundfile
    meta = soundfile.info(str(uri))
    return type("AudioMetaData", (), {"sample_rate": meta.samplerate, "num_frames": meta.frames,
                                      "num_channels": meta.channels})()
