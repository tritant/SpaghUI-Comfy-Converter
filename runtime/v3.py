"""Adapt static V3 declarations to the existing, tested V1 execution path."""
import asyncio
import inspect
import threading
from contextvars import copy_context
from .shims.comfy_api.latest import io


def await_value(value):
    if not inspect.isawaitable(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)
    # The native server may already own the current event loop.
    result = []
    error = []
    def run():
        try:
            import torch
            with torch.inference_mode():
                result.append(asyncio.run(value))
        except BaseException as exc:
            error.append(exc)
    ctx = copy_context()
    worker = threading.Thread(target=lambda: ctx.run(run))
    worker.start()
    worker.join()
    if error:
        raise error[0]
    return result[0]


def discover(source):
    entry = getattr(source, 'comfy_entrypoint', None)
    if not callable(entry):
        return []
    extension = await_value(entry())
    on_load = getattr(extension, 'on_load', None)
    if callable(on_load):
        await_value(on_load())
    return list(await_value(extension.get_node_list()))


def adapt(cls):
    if not io.is_v3_node(cls):
        raise TypeError("Expected a supported V3 ComfyNode.")
    schema, projection = cls._bridge_info()
    return schema.node_id, cls, schema.display_name
