"""Logical indexing for strided activation inputs."""

import triton
import triton.language as tl


@triton.jit
def strided_offsets(offsets, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    if len(STRIDES) == 0:
        return offsets
    else:
        remaining = offsets
        physical = tl.full(offsets.shape, 0, tl.int64)
        for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
            physical += (remaining % SHAPE[dim]).to(tl.int64) * STRIDES[dim]
            remaining = remaining // SHAPE[dim]
        return physical


def input_strides(tensor):
    return () if tensor.is_contiguous() else tensor.stride()
