"""Stride-aware activation parity, storage safety, and dispatcher contracts."""

import pytest
import torch
import torch.nn.functional as F

from tests.accelerator import DEVICE_TYPE, gpu_available

pytest.importorskip("triton")

from axolotl.kernels.geglu import (  # noqa: E402
    _geglu_bwd_strided_op,
    geglu_backward,
    geglu_forward,
)
from axolotl.kernels.swiglu import (  # noqa: E402
    _swiglu_bwd_strided_op,
    swiglu_backward,
    swiglu_forward,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not gpu_available(), reason="GPU required"),
]


def _ops(kind):
    if kind == "swiglu":
        return swiglu_forward, swiglu_backward, _swiglu_bwd_strided_op, F.silu, ()
    approximate = kind == "geglu_tanh"
    return (
        geglu_forward,
        geglu_backward,
        _geglu_bwd_strided_op,
        lambda x: F.gelu(x, approximate="tanh" if approximate else "none"),
        (approximate,),
    )


def _inputs(layout, dtype):
    def rand(*shape):
        return torch.randn(*shape, device=DEVICE_TYPE, dtype=dtype)

    if layout == "contiguous":
        return rand(2, 3, 257), rand(2, 3, 257), rand(2, 3, 257)
    if layout == "chunk":
        gate, up = rand(2, 3, 514).chunk(2, -1)
        return rand(2, 3, 257), gate, up
    if layout == "permuted":
        return tuple(rand(257, 2, 3).permute(1, 2, 0) for _ in range(3))
    if layout == "sliced":
        return tuple(rand(4, 3, 515)[1::2, :, 1::2] for _ in range(3))
    if layout == "expanded":
        return tuple(rand(1, 3, 1).expand(2, 3, 257) for _ in range(3))
    if layout == "mixed":
        return rand(2, 3, 257), rand(1, 3, 257).expand(2, 3, 257), rand(2, 3, 257)
    if layout == "overlap":
        base = rand(2, 3, 257)
        return base, base.flip(-1).transpose(0, 1).contiguous().transpose(0, 1), base
    if layout == "cross_layout_alias":
        base = rand(33, 33)
        return base, base.T, base
    if layout == "scalar":
        return tuple(torch.randn((), device=DEVICE_TYPE, dtype=dtype) for _ in range(3))
    if layout == "empty":
        return tuple(rand(2, 0, 257).transpose(0, 2) for _ in range(3))
    raise ValueError(layout)


@pytest.mark.parametrize("kind", ["swiglu", "geglu", "geglu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "layout",
    [
        "contiguous",
        "chunk",
        "permuted",
        "sliced",
        "expanded",
        "mixed",
        "overlap",
        "cross_layout_alias",
        "scalar",
        "empty",
    ],
)
def test_activation_layout_parity(kind, dtype, layout):
    torch.manual_seed(42)
    forward, backward, _, activation, args = _ops(kind)
    go, gate, up = _inputs(layout, dtype)
    before = tuple(t.clone() for t in (go, gate, up))
    gate_ref = gate.float().detach().requires_grad_(True)
    up_ref = up.float().detach().requires_grad_(True)
    ref = activation(gate_ref) * up_ref
    ref.backward(go.float())
    tol = {torch.float32: 2e-5, torch.float16: 8e-3, torch.bfloat16: 6e-2}[dtype]
    dense_out = forward(gate.contiguous(), up.contiguous(), *args)
    dense_results = backward(*(t.contiguous().clone() for t in (go, gate, up)), *args)
    out = forward(gate, up, *args)
    results = backward(go, gate, up, *args)
    for actual, expected in zip(
        (out, *results), (ref, ref, gate_ref.grad, up_ref.grad), strict=True
    ):
        assert actual.is_contiguous()
        assert actual.dtype == dtype
        torch.testing.assert_close(actual.float(), expected, atol=tol, rtol=tol)
    for actual, dense in zip((out, *results), (dense_out, *dense_results), strict=True):
        torch.testing.assert_close(actual, dense)
    inputs = (go, gate, up)
    if all(t.is_contiguous() for t in inputs):
        assert all(out is inp for out, inp in zip(results, inputs, strict=True))
    else:
        for actual, original in zip(inputs, before, strict=True):
            torch.testing.assert_close(actual, original, atol=0, rtol=0)
        assert all(
            out.data_ptr() != inp.data_ptr()
            for out, inp in zip(results, inputs, strict=True)
        )


@pytest.mark.parametrize("kind", ["swiglu", "geglu", "geglu_tanh"])
@pytest.mark.parametrize(
    "layout", ["chunk", "permuted", "expanded", "mixed", "cross_layout_alias"]
)
def test_activation_strided_opcheck(kind, layout):
    forward, _, backward_op, _, args = _ops(kind)
    go, gate, up = _inputs(layout, torch.float32)
    torch.library.opcheck(forward, (gate, up, *args))
    torch.library.opcheck(backward_op, (go, gate, up, *args))


@pytest.mark.parametrize("kind", ["swiglu", "geglu", "geglu_tanh"])
@pytest.mark.parametrize(
    "layout", ["chunk", "permuted", "expanded", "mixed", "cross_layout_alias"]
)
def test_activation_strided_compile(kind, layout):
    torch._dynamo.reset()
    forward, backward, _, _, args = _ops(kind)

    def fn(go, gate, up):
        return forward(gate, up, *args), *backward(go, gate, up, *args)

    inputs = _inputs(layout, torch.float32)
    before = tuple(t.clone() for t in inputs)
    expected = fn(*inputs)
    actual = torch.compile(fn, fullgraph=True)(*inputs)
    for result, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, ref)
    for result, ref in zip(inputs, before, strict=True):
        torch.testing.assert_close(result, ref, atol=0, rtol=0)
