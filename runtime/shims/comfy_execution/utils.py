"""Current node execution context, as in ``comfy_execution.utils``."""
from dataclasses import dataclass

from ... import context


@dataclass(frozen=True)
class ExecutionContext:
    prompt_id: str
    node_id: str
    list_index: int | None = None


def get_executing_context():
    execution = context.current()
    if execution is None:
        return None
    return ExecutionContext(execution.prompt_id, execution.node_id, None)


class CurrentNodeContext:
    def __init__(self, prompt_id, node_id, list_index=None):
        self.value = ExecutionContext(prompt_id, node_id, list_index)

    def __enter__(self):
        return self.value

    def __exit__(self, *exc):
        return False
