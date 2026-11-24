"""Type-strict deep equality for parity tests: the same types, dtypes, shapes, key order."""

from __future__ import annotations

import numpy as np
import torch


def same(a, b, *, tensor_identity: bool = False) -> bool:
    if tensor_identity and isinstance(a, torch.Tensor):
        return a is b
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return (
            a.dtype == b.dtype
            and a.shape == b.shape
            and a.device == b.device
            and torch.equal(a, b)
        )
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    if hasattr(a, "keys"):
        return list(a.keys()) == list(b.keys()) and all(
            same(a[k], b[k], tensor_identity=tensor_identity) for k in a.keys()
        )
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(
            same(x, y, tensor_identity=tensor_identity)
            for x, y in zip(a, b, strict=True)
        )
    return a == b
