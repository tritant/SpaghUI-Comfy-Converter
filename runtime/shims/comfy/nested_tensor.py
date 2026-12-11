"""Container for latents made of several tensors (e.g. video + audio streams)."""
import torch


class NestedTensor:
    is_nested = True

    def __init__(self, tensors):
        self.tensors = list(tensors)

    def _map(self, function, other=None):
        if getattr(other, "is_nested", False) and hasattr(other, "tensors"):
            return NestedTensor([function(a, b) for a, b in zip(self.tensors, other.tensors, strict=True)])
        return NestedTensor([function(a, other) for a in self.tensors])

    def __add__(self, other):
        return self._map(lambda a, b: a + b, other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._map(lambda a, b: a - b, other)

    def __rsub__(self, other):
        return self._map(lambda a, b: b - a, other)

    def __mul__(self, other):
        return self._map(lambda a, b: a * b, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._map(lambda a, b: a / b, other)

    def __neg__(self):
        return NestedTensor([-a for a in self.tensors])

    def __getitem__(self, index):
        return NestedTensor([a[index] for a in self.tensors])

    def unbind(self):
        return self.tensors

    def to(self, *args, **kwargs):
        return NestedTensor([a.to(*args, **kwargs) for a in self.tensors])

    def float(self):
        return self.to(dtype=torch.float32)

    def cpu(self):
        return self.to(device="cpu")

    def clone(self):
        return NestedTensor([a.clone() for a in self.tensors])

    def detach(self):
        return NestedTensor([a.detach() for a in self.tensors])

    def contiguous(self):
        return NestedTensor([a.contiguous() for a in self.tensors])

    def chunk(self, *args, **kwargs):
        return NestedTensor([a.chunk(*args, **kwargs) for a in self.tensors])

    def new_ones(self, *args, **kwargs):
        first = self.tensors[0]
        return first.new_ones(*args, **kwargs)

    def size(self, dim=None):
        return self.tensors[0].size() if dim is None else self.tensors[0].size(dim)

    @property
    def shape(self):
        return self.tensors[0].shape

    @property
    def ndim(self):
        return max(a.ndim for a in self.tensors)

    @property
    def device(self):
        return self.tensors[0].device

    @property
    def dtype(self):
        return self.tensors[0].dtype

    @property
    def layout(self):
        return self.tensors[0].layout

    def __len__(self):
        return len(self.tensors[0])

    def __repr__(self):
        return f"NestedTensor({[tuple(a.shape) for a in self.tensors]})"


def cat_nested(tensors, *args, **kwargs):
    return NestedTensor([torch.cat(list(group), *args, **kwargs)
                         for group in zip(*(item.tensors for item in tensors))])
