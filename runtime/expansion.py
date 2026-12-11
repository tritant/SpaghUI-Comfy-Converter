"""Execute a bounded, pack-local acyclic expansion using the existing adapter.

This does not insert native graph nodes or replace the host workflow scheduler.
External/raw links and ambiguous foreign class ids fail explicitly. Expanded
instances are ephemeral and share the parent's cancellation/progress context.
"""
from dataclasses import replace
from uuid import uuid4
from . import context
from .bridge_errors import NotBridged
from .shims.comfy_execution.graph_utils import is_link

MAX_NODES = 256
MAX_DEPTH = 16
MAX_LIST = 4096


def resolve_expansion(spec, result):
    if not isinstance(result, dict) or result.get('expand') is None:
        return result
    parent = context.current()
    if parent is None:
        raise NotBridged('expansion outside native execution context')
    graph = result['expand']
    if not isinstance(graph, dict) or not all(isinstance(k, str) and isinstance(v, dict) for k,v in graph.items()):
        raise ValueError('Invalid expansion graph')
    budget = parent.extras.get('expansion_budget')
    if budget is None:
        budget = {'remaining': MAX_NODES}
    depth = parent.extras.get('expansion_depth', 0) + 1
    if depth > MAX_DEPTH or len(graph) > budget['remaining']:
        raise ValueError('Expansion exceeds node/depth budget')
    budget['remaining'] -= len(graph)
    memo, visiting = {}, set()
    # Child UI belongs to the expanding native node, not an imaginary native ID.
    merged_ui = {}
    def add_ui(ui):
        for key, value in (ui or {}).items():
            merged_ui.setdefault(key, []).extend(value if isinstance(value, (tuple,list)) else [value])
    add_ui(result.get('ui'))
    namespace = uuid4().hex[:12]
    from .adapter import _call
    def link(value):
        if not is_link(value):
            return value, False, None
        identifier, index = value
        if identifier not in graph:
            raise NotBridged('external/raw expansion link', identifier)
        outputs, flags, types = run(identifier)
        if not 0 <= index < len(outputs):
            raise ValueError(f'Invalid output index for {identifier}')
        return outputs[index], flags[index], types[index]
    def run(identifier):
        if identifier in memo:
            return memo[identifier]
        if identifier in visiting:
            raise ValueError('Cycle in expansion graph')
        visiting.add(identifier)
        parent.check()
        entry = graph[identifier]
        child = spec.pack.specs.get(entry.get('class_type'))
        if child is None:
            raise NotBridged('expansion class', str(entry.get('class_type')) + ' is not registered in this pack')
        if not isinstance(entry.get('inputs', {}), dict):
            raise ValueError('Invalid expansion inputs')
        inputs = entry.get('inputs', {})
        names = {field.name for field in child.inputs}
        if set(inputs) - names:
            raise NotBridged('expansion undeclared inputs', str(set(inputs)-names))
        values, series, linked_widgets, types, lazy = {}, set(), set(), {}, {}
        def accept(field, raw):
            value, is_series, io_type = link(raw)
            if io_type is not None:
                expected = str(field.comfy_type)
                if expected != '*' and io_type != '*' and not (set(expected.split(',')) & set(str(io_type).split(','))):
                    raise ValueError(f'Incompatible expansion link {io_type} -> {expected} for {field.name}')
                types[field.name] = io_type
            if is_series and len(value) > MAX_LIST:
                raise ValueError('Expansion list exceeds budget')
            if child.input_is_list:
                value = value if is_series else [value]
                if field.is_widget:
                    linked_widgets.add(field.name)
            elif is_series:
                series.add(field.name)
            values[field.name] = value
        for field in child.inputs:
            if field.name in inputs:
                if field.lazy and is_link(inputs[field.name]):
                    lazy[field.name] = field
                else:
                    accept(field, inputs[field.name])
            elif field.is_widget:
                values[field.name] = child._widget_value(field, {})
            elif not field.optional:
                raise ValueError(f'Missing expansion input {field.name}')
        execution = replace(parent, pack=child.pack, class_type=child.class_type,
                            node_id=f'{parent.node_id}:expand:{namespace}:{identifier}',
                            extras={**parent.extras, 'expansion_budget':budget, 'expansion_depth':depth,
                                    'expansion_types':types})
        token = context.enter(execution)
        try:
            values.update(child._hidden_values(execution))
            instance = child.cls()
            check_lazy = getattr(instance, 'check_lazy_status', None)
            while lazy:
                if not callable(check_lazy):
                    needed = list(lazy)
                else:
                    needed = [key for key in (_call(check_lazy, {**values, **dict.fromkeys(lazy)}) or []) if key in lazy]
                if not needed:
                    break
                for key in needed:
                    accept(lazy.pop(key), inputs[key])
            values.update(dict.fromkeys(lazy))
            item, mapped = child._call_function(getattr(instance, child.function), values, series, linked_widgets, instance)
            if isinstance(item, dict):
                add_ui(item.get('ui')); item = item.get('result', ())
            if item is None: item = ()
            if not isinstance(item, (list,tuple)): item = (item,)
            if any(type(value).__name__ == 'ExecutionBlocker' for value in item):
                raise NotBridged('ExecutionBlocker in expansion', 'blocked results cannot be propagated through the native host')
            if len(item) != len(child.return_types):
                raise ValueError(f'Expansion node {identifier} returned incorrect output arity')
            flags = [mapped or flag for flag in child.output_is_list]
            memo[identifier] = (tuple(item), flags, child.return_types)
            return memo[identifier]
        finally:
            context.leave(token)
            visiting.remove(identifier)
    outputs = []
    raw_outputs = result.get('result') or ()
    if len(raw_outputs) != len(spec.return_types):
        raise ValueError('Expansion returned incorrect output arity')
    for index, raw in enumerate(raw_outputs):
        value, is_series, _ = link(raw)
        if is_series and not spec.output_is_list[index]:
            if len(value) != 1:
                raise NotBridged('expansion list output on scalar port')
            value = value[0]
        elif spec.output_is_list[index] and not is_series:
            value = [value]
        outputs.append(value)
    # Comfy output nodes in an expansion have side effects even if not linked
    # to the result. Do not silently drop them.
    for identifier, entry in graph.items():
        child = spec.pack.specs.get(entry.get('class_type'))
        if child is None:
            raise NotBridged('expansion class', str(entry.get('class_type')))
        if child.output_node:
            run(identifier)
    return {'result':tuple(outputs), 'ui':merged_ui}
