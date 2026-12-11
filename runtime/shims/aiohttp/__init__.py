"""Minimal ``aiohttp`` facade for converted ComfyUI route handlers."""
from . import web  # noqa: F401


class ClientSession:  # pragma: no cover - explicit unsupported surface
    def __init__(self, *_, **__):
        raise RuntimeError("aiohttp.ClientSession is not available in the SpaghUI Comfy bridge; use requests/urllib.")


class TCPConnector:  # pragma: no cover - explicit unsupported surface
    def __init__(self, *_, **__):
        raise RuntimeError("aiohttp.TCPConnector is not available in the SpaghUI Comfy bridge; use requests/urllib.")
