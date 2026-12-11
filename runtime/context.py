"""Execution context shared by the shims while one converted node runs."""
from contextvars import ContextVar
import time
from dataclasses import dataclass, field
import threading

_CURRENT = ContextVar("spaghui_comfy_bridge_execution", default=None)
_LAST = threading.local()


class InterruptProcessingException(Exception):
    """Raised by the comfy.model_management shim; mapped to SpaghUI's stop."""


@dataclass
class Execution:
    pack: object
    node_id: str
    class_type: str
    checkpoint: object = None
    workflow: object = None
    prompt_id: str = ""
    extras: dict = field(default_factory=dict)
    workflow_id: str | None = None
    started: float = field(default_factory=time.time)  # wall clock, comparable to file mtimes

    def check(self):
        if self.checkpoint is not None:
            self.checkpoint()

    def progress(self, fraction):
        report = getattr(self.checkpoint, "report", None)
        if report is not None:
            report(max(0.0, min(1.0, float(fraction))))


def current():
    return _CURRENT.get()


def last_node_id():
    return getattr(_LAST, "node_id", None)


def enter(execution):
    _LAST.node_id = execution.node_id
    return _CURRENT.set(execution)


def leave(token):
    _CURRENT.reset(token)


def interrupted():
    execution = current()
    if execution is None:
        return False
    try:
        execution.check()
    except Exception:
        return True
    return False


def throw_if_interrupted():
    execution = current()
    if execution is not None:
        # SpaghUI's checkpoint raises RunStopped itself and also honours pause.
        execution.check()
