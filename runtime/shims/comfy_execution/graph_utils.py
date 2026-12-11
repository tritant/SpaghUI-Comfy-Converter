"""Finite expansion graph construction; IDs are local to the execution."""
from uuid import uuid4


def is_link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and type(value[1]) is int


class ExecutionBlocker:
    def __init__(self, message=None):
        self.message = message


class Node:
    def __init__(self, identifier, class_type, inputs):
        self.id = identifier
        self.class_type = class_type
        self.inputs = dict(inputs)
        self.override_display_id = None

    def out(self, index):
        return [self.id, int(index)]

    def set_input(self, key, value):
        if value is None:
            self.inputs.pop(key, None)
        else:
            self.inputs[key] = value

    def get_input(self, key):
        return self.inputs.get(key)

    def set_override_display_id(self, identifier):
        self.override_display_id = identifier

    def serialize(self):
        data = dict(class_type=self.class_type, inputs=dict(self.inputs))
        if self.override_display_id is not None:
            data['override_display_id'] = self.override_display_id
        return data


class GraphBuilder:
    def __init__(self, prefix=None):
        self.prefix = self.alloc_prefix() if prefix is None else str(prefix)
        self.nodes = {}
        self._counter = 0

    @classmethod
    def alloc_prefix(cls, root=None, call_index=None, graph_index=None):
        return f'{root or "bridge"}.{call_index or 0}.{graph_index or 0}.{uuid4().hex}.'

    @classmethod
    def set_default_prefix(cls, prefix_root, call_index, graph_index=0):
        # Uniqueness is scoped to the expansion, not global mutable counters.
        pass

    def node(self, class_type, id=None, **inputs):
        if id is None:
            self._counter += 1
            id = str(self._counter)
        key = self.prefix + str(id)
        if key not in self.nodes:
            self.nodes[key] = Node(key, class_type, inputs)
        return self.nodes[key]

    def lookup_node(self, id):
        return self.nodes.get(self.prefix + str(id))

    def finalize(self):
        return {key: node.serialize() for key, node in self.nodes.items()}

    def remove_node(self, id):
        del self.nodes[self.prefix + str(id)]

    def replace_node_output(self, node_id, index, new_value):
        target = [self.prefix + str(node_id), index]
        for node in self.nodes.values():
            for key, value in list(node.inputs.items()):
                if is_link(value) and value == target:
                    node.set_input(key, new_value)


def add_graph_prefix(graph, outputs, prefix):
    def rewrite(value):
        return [prefix + value[0], value[1]] if is_link(value) and value[0] in graph else value
    nodes = {prefix + key: {**node, 'inputs': {name: rewrite(value) for name, value in node.get('inputs', {}).items()}}
             for key, node in graph.items()}
    return nodes, tuple(rewrite(value) for value in outputs)
