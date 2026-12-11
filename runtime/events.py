"""Bounded server-to-browser event log replacing ComfyUI's websocket."""
import json
import threading
import time

MAX_EVENTS = 512
MAX_EVENT_BYTES = 2 * 1024 * 1024
MAX_LOG_BYTES = 16 * 1024 * 1024


class EventLog:
    def __init__(self):
        self.lock = threading.Condition()
        self.events = []
        self.sizes = []
        self.total_bytes = 0
        self.sequence = 0
        self.session = "%x" % time.time_ns()

    def publish(self, event, data):
        from .context import current
        execution = current()
        if isinstance(data, dict) and execution is not None and execution.workflow_id:
            data = {**data, 'spaghui_workflow_id': execution.workflow_id}
        try:
            payload = json.loads(json.dumps(data, default=_jsonable))
        except (TypeError, ValueError):
            payload = {"unserializable": True}
        size = len(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
        if size > MAX_EVENT_BYTES:
            identity = {k:payload[k] for k in ('node','node_id','display_node','prompt_id','spaghui_workflow_id') if isinstance(payload,dict) and k in payload}
            payload = {**identity, "truncated": True, "bytes": size}
            size = len(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
        with self.lock:
            self.sequence += 1
            self.events.append({"seq": self.sequence, "type": str(event), "detail": payload})
            self.sizes.append(size)
            self.total_bytes += size
            while len(self.events) > MAX_EVENTS or self.total_bytes > MAX_LOG_BYTES:
                self.events.pop(0)
                self.total_bytes -= self.sizes.pop(0)
            self.lock.notify_all()

    def read(self, after, timeout=0.0):
        deadline = time.monotonic() + max(0.0, min(float(timeout), 20.0))
        with self.lock:
            while self.sequence <= after:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.lock.wait(remaining)
            first = self.events[0]["seq"] if self.events else self.sequence + 1
            events = [item for item in self.events if item["seq"] > after]
            return {"session": self.session, "sequence": self.sequence,
                    "lost": after + 1 < first and after < self.sequence and after != -1,
                    "events": events if after >= 0 else []}


def _jsonable(value):
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist() if value.numel() <= 4096 else f"<tensor {tuple(value.shape)}>"
    except ImportError:
        pass
    try:
        import numpy as np
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist() if value.size <= 4096 else f"<array {value.shape}>"
    except ImportError:
        pass
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)
