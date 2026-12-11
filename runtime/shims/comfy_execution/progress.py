"""``comfy_execution.progress`` registry forwarding to the SpaghUI job progress."""
from ... import context
from ..._pack import pack


class _Registry:
    def __init__(self):
        self.nodes = {}

    def start_progress(self, node_id):
        self.nodes[str(node_id)] = {"value": 0.0, "max": 1.0, "state": "running"}

    def update_progress(self, node_id, value, max_value, image=None):
        node_id = str(node_id)
        self.nodes[node_id] = {"value": float(value), "max": float(max_value or 1.0), "state": "running"}
        execution = context.current()
        if execution is not None and str(execution.node_id) == node_id:
            execution.progress(float(value) / float(max_value or 1.0))
        pack().events.publish("progress", {"node": node_id, "value": value, "max": max_value,
                                           "prompt_id": execution.prompt_id if execution else ""})

    def finish_progress(self, node_id):
        self.nodes.setdefault(str(node_id), {})["state"] = "finished"

    def ensure_entry(self, node_id):
        return self.nodes.setdefault(str(node_id), {"value": 0.0, "max": 1.0, "state": "pending"})


_REGISTRY = _Registry()


def get_progress_state():
    return _REGISTRY


def reset_progress_state(prompt_id=None, dynprompt=None):
    _REGISTRY.nodes.clear()


def add_progress_handler(handler):
    return None
