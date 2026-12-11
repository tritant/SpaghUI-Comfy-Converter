"""ComfyUI VIDEO values backed by files, decoded with FFmpeg on PATH (as SpaghUI does)."""
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess


def _tool(name):
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} is required on PATH for VIDEO values.")
    return path


def _probe(path):
    result = subprocess.run([_tool("ffprobe"), "-v", "error", "-print_format", "json", "-show_streams",
                             "-show_format", str(path)], capture_output=True, check=True, timeout=120)
    return json.loads(result.stdout.decode("utf-8", "replace"))


@dataclass
class VideoComponents:
    images: object
    audio: object = None
    frame_rate: Fraction = Fraction(24)
    metadata: dict | None = None
    alpha: object = None


class VideoInput:
    def get_components(self):
        raise NotImplementedError

    def save_to(self, path, format="auto", codec="auto", metadata=None):
        raise NotImplementedError

    def get_dimensions(self):
        images = self.get_components().images
        return int(images.shape[2]), int(images.shape[1])

    def get_duration(self):
        components = self.get_components()
        return float(components.images.shape[0] / components.frame_rate)


class VideoFromFile(VideoInput):
    def __init__(self, file):
        self.__file = file
        self.path = Path(file) if not hasattr(file, "read") else None

    def get_stream_source(self):
        return str(self.path) if self.path is not None else self.__file

    def _video_stream(self):
        info = _probe(self.path)
        stream = next((item for item in info.get("streams", []) if item.get("codec_type") == "video"), None)
        if stream is None:
            raise ValueError(f"No video stream in {self.path.name}.")
        return info, stream

    def get_dimensions(self):
        _, stream = self._video_stream()
        return int(stream["width"]), int(stream["height"])

    def get_frame_rate(self):
        _, stream = self._video_stream()
        return Fraction(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "24/1")

    def get_duration(self):
        info, stream = self._video_stream()
        return float(stream.get("duration") or info.get("format", {}).get("duration") or 0.0)

    def get_frame_count(self):
        _, stream = self._video_stream()
        if stream.get("nb_frames", "").isdigit():
            return int(stream["nb_frames"])
        return round(self.get_duration() * float(self.get_frame_rate()))

    def get_container_format(self):
        info, _ = self._video_stream()
        return info.get("format", {}).get("format_name", "")

    def get_components(self):
        import numpy as np
        import torch
        width, height = self.get_dimensions()
        rate = self.get_frame_rate()
        raw = subprocess.run([_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(self.path), "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
        images = torch.from_numpy(frames.astype(np.float32) / 255.0)
        audio = None
        info = _probe(self.path)
        stream = next((item for item in info.get("streams", []) if item.get("codec_type") == "audio"), None)
        if stream is not None:
            channels = int(stream.get("channels") or 2)
            rate_hz = int(stream.get("sample_rate") or 48000)
            pcm = subprocess.run([_tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(self.path), "-vn", "-f",
                                  "f32le", "-acodec", "pcm_f32le", "-ac", str(channels), "-ar", str(rate_hz),
                                  "pipe:1"], capture_output=True, check=True).stdout
            samples = np.frombuffer(pcm, dtype=np.float32).reshape(-1, channels).T.copy()
            audio = {"waveform": torch.from_numpy(samples).unsqueeze(0), "sample_rate": rate_hz}
        return VideoComponents(images=images, audio=audio, frame_rate=rate)

    def save_to(self, path, format="auto", codec="auto", metadata=None):
        if self.path is None:
            Path(path).write_bytes(self.__file.read())
            return
        shutil.copyfile(self.path, path)


class VideoFromComponents(VideoInput):
    def __init__(self, components):
        self.__components = components

    def get_components(self):
        return self.__components

    def get_frame_rate(self):
        return self.__components.frame_rate

    def save_to(self, path, format="auto", codec="auto", metadata=None):
        import numpy as np
        components = self.__components
        frames = (components.images.clamp(0, 1) * 255).round().to(dtype=__import__("torch").uint8).cpu().numpy()
        _, height, width, _ = frames.shape
        command = [_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{width}x{height}", "-r", str(components.frame_rate), "-i", "pipe:0"]
        audio_file = None
        if components.audio is not None:
            import tempfile
            import soundfile
            waveform = components.audio["waveform"][0].cpu().numpy().T
            audio_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            audio_file.close()
            soundfile.write(audio_file.name, waveform, int(components.audio["sample_rate"]))
            command += ["-i", audio_file.name, "-c:a", "aac", "-shortest"]
        command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
        try:
            subprocess.run(command, input=np.ascontiguousarray(frames).tobytes(), check=True)
        finally:
            if audio_file is not None:
                Path(audio_file.name).unlink(missing_ok=True)
