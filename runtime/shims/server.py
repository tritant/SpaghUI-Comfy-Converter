"""ComfyUI ``server.PromptServer`` bridged to native SpaghUI routes and polling events."""
import asyncio

from .. import context
from .._pack import pack
from .aiohttp import web


class _Router:
    # Routes can always be added: the bridge registers them in its own table.
    frozen = False

    def __init__(self, sink):
        self._sink = sink

    def add_route(self, method, path, handler, **_):
        self._sink(method.upper(), path, handler)

    def add_get(self, path, handler, **_):
        self._sink("GET", path, handler)

    def add_post(self, path, handler, **_):
        self._sink("POST", path, handler)

    def add_put(self, path, handler, **_):
        self._sink("PUT", path, handler)

    def add_patch(self, path, handler, **_):
        self._sink("PATCH", path, handler)

    def add_delete(self, path, handler, **_):
        self._sink("DELETE", path, handler)

    def add_static(self, prefix, path, **_):
        self._sink("STATIC", prefix, path)

    def add_routes(self, routes):
        for route in routes:
            self._sink(route.method, route.path, route.handler)


class _App(dict):
    def __init__(self, sink):
        super().__init__()
        self.router = _Router(sink)

    def add_routes(self, routes):
        self.router.add_routes(routes)


class _Queue:
    def get_current_queue(self):
        return [], []

    def get_tasks_remaining(self):
        return 0


class PromptServer:
    instance = None

    def __init__(self):
        sink = pack().routes.add
        self.routes = web.RouteTableDef(sink)
        self.app = _App(sink)
        self.client_id = None
        self.sockets = {}
        self.prompt_queue = _Queue()
        self.number = 0
        self.supports = ["custom_nodes_from_web"]
        self.user_manager = None
        self._loop = None

    @property
    def last_node_id(self):
        return context.last_node_id()

    @property
    def loop(self):
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
            return self._loop

    def send_sync(self, event, data, sid=None):
        pack().events.publish(event, data)

    async def send(self, event, data, sid=None):
        pack().events.publish(event, data)

    async def send_json(self, event, data, sid=None):
        pack().events.publish(event, data)

    def queue_updated(self):
        return None

    def add_on_prompt_handler(self, handler):
        return None

    def send_progress_text(self, text, node_id=None, sid=None):
        pack().events.publish("progress_text", {"node": node_id or context.last_node_id(), "text": str(text)})


PromptServer.instance = PromptServer()
BinaryEventTypes = type("BinaryEventTypes", (), {"PREVIEW_IMAGE": 1, "UNENCODED_PREVIEW_IMAGE": 2, "TEXT": 3})
