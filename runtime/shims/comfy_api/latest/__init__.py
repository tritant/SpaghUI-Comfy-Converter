"""``comfy_api.latest``: V3 node API (io, ui, extensions) and media input types."""
import torch

from ..video import VideoInput, VideoFromFile, VideoFromComponents, VideoComponents  # noqa: F401
from . import _io as io  # noqa: F401
from . import _ui as ui  # noqa: F401
IO = io
UI = ui


class ComfyExtension:
    async def on_load(self):
        return None

    async def get_node_list(self):
        return []


class _Proxy:
    async def register(self, *args, **kwargs):
        from ....bridge_errors import NotBridged
        raise NotBridged("V3 node replacement")


class _Execution:
    async def set_progress(self, value, max_value, node_id=None, preview_image=None, ignore_size_limit=False):
        from ...comfy.utils import ProgressBar
        bar = ProgressBar(max(1, int(max_value)))
        bar.update_absolute(int(value), int(max_value))


class _Caching:
    async def register_provider(self, provider):
        from ....bridge_errors import NotBridged
        raise NotBridged("V3 cache provider registration")

    async def unregister_provider(self, provider):
        from ....bridge_errors import NotBridged
        raise NotBridged("V3 cache provider unregistration")


class ComfyAPI:
    """Host services of ComfyUI's ``ComfyAPI`` that make sense in SpaghUI (progress); others are no-ops."""
    VERSION = "latest"
    STABLE = False

    def __init__(self):
        self.node_replacement = _Proxy()
        self.execution = _Execution()
        self.caching = _Caching()


ComfyAPI_latest = ComfyAPI
ComfyAPISync = ComfyAPI
Caching = _Caching


class Input:
    Image = torch.Tensor
    Audio = dict
    Mask = torch.Tensor
    Latent = dict
    Video = VideoInput


class InputImpl:
    VideoFromFile = VideoFromFile
    VideoFromComponents = VideoFromComponents


class _VideoChoice(str, __import__("enum").Enum):
    @classmethod
    def as_input(cls):
        return [item.value for item in cls]


class VideoContainer(_VideoChoice):
    AUTO = "auto"
    MP4 = "mp4"

    @classmethod
    def get_extension(cls, value):
        value = cls(value)
        return "mp4" if value in (cls.AUTO, cls.MP4) else str(value.value)


class VideoCodec(_VideoChoice):
    AUTO = "auto"
    H264 = "h264"


class Types:
    VideoComponents = VideoComponents
    VideoContainer = VideoContainer
    VideoCodec = VideoCodec
