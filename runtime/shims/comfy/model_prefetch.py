"""``comfy.model_prefetch``: SpaghUI manages weight streaming itself; the queues are no-ops."""


def cleanup_prefetch_queues(*_args, **_kwargs):
    return None


def make_prefetch_queue(*_args, **_kwargs):
    return None


def prefetch_queue_pop(*_args, **_kwargs):
    return None


def malloc_graph_begin(*_args, **_kwargs):
    return None


def malloc_graph_end(*_args, **_kwargs):
    return None


def malloc_graph_enabled(*_args, **_kwargs):
    return False
