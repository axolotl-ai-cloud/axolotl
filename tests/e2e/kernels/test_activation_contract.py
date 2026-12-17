"""Flat activation contracts shared by SwiGLU, GEGLU, and DSV4."""

import functools

import pytest
import torch
import torch.nn.functional as F

from tests.accelerator import DEVICE_TYPE, gpu_available

pytest.importorskip("triton")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not gpu_available(), reason="GPU required"),
]


@pytest.fixture(params=["swiglu", "geglu", "geglu_tanh", "clamped_swiglu"])
def activation(request):
    if request.param == "clamped_swiglu":
        from axolotl.integrations.kernels.libs.dsv4 import lora_mlp as module

        limit = 1.234567
        return (
            functools.partial(module._clamped_swiglu_forward, limit=limit),
            functools.partial(module._clamped_swiglu_backward, limit=limit),
            lambda g, u: F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit),
            module._clamped_swiglu_fwd_kernel,
            module._clamped_swiglu_bwd_kernel,
        )
    if request.param == "swiglu":
        from axolotl.kernels import swiglu as module

        return (
            module.swiglu_forward,
            module.swiglu_backward,
            lambda g, u: F.silu(g) * u,
            module._swiglu_fwd_kernel,
            module._swiglu_bwd_kernel,
        )
    from axolotl.kernels import geglu as module

    approximate = request.param == "geglu_tanh"
    return (
        functools.partial(module.geglu_forward, approximate=approximate),
        functools.partial(module.geglu_backward, approximate=approximate),
        lambda g, u: F.gelu(g, approximate="tanh" if approximate else "none") * u,
        module._geglu_fwd_kernel,
        module._geglu_bwd_kernel,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_equal_numel_reshaped_inputs(activation, dtype):
    forward, backward, reference, *_ = activation
    torch.manual_seed(42)
    go = torch.randn(3, 16, device=DEVICE_TYPE, dtype=dtype)
    gate = torch.randn(2, 24, device=DEVICE_TYPE, dtype=dtype)
    up = torch.randn(48, device=DEVICE_TYPE, dtype=dtype)
    g_ref = gate.float().detach().requires_grad_(True)
    u_ref = up.float().detach().requires_grad_(True)
    expected = reference(g_ref, u_ref.view_as(g_ref))
    expected.backward(go.float().view_as(g_ref))
    out = forward(gate, up)
    results = backward(go, gate, up)
    tol = {torch.float32: 2e-5, torch.float16: 5e-3, torch.bfloat16: 4e-2}[dtype]
    for actual, ref in zip(
        (out, *results), (expected, expected, g_ref.grad, u_ref.grad), strict=True
    ):
        torch.testing.assert_close(
            actual.float().flatten(), ref.flatten(), atol=tol, rtol=tol
        )
    assert out.shape == gate.shape
    assert all(
        actual is original
        for actual, original in zip(results, (go, gate, up), strict=True)
    )


@pytest.mark.parametrize("layout", ["chunk", "transpose", "expand"])
def test_forward_strided_inputs(activation, layout):
    forward, _, reference, *_ = activation
    torch.manual_seed(42)
    if layout == "chunk":
        gate, up = torch.randn(8, 34, device=DEVICE_TYPE).chunk(2, -1)
    elif layout == "transpose":
        gate, up = (torch.randn(17, 8, device=DEVICE_TYPE).T for _ in range(2))
    else:
        gate, up = (
            torch.randn(1, 17, device=DEVICE_TYPE).expand(8, 17) for _ in range(2)
        )
    out = forward(gate, up)
    assert out.is_contiguous()
    torch.testing.assert_close(out, reference(gate, up))


@pytest.mark.parametrize("strided_arg", [0, 1, 2])
def test_backward_rejects_strided_before_mutation(activation, strided_arg):
    _, backward, *_ = activation
    inputs = [torch.randn(8, 17, device=DEVICE_TYPE) for _ in range(3)]
    inputs[strided_arg] = torch.randn(17, 8, device=DEVICE_TYPE).T
    before = [t.clone() for t in inputs]
    with pytest.raises(ValueError, match="contiguous"):
        backward(*inputs)
    for actual, expected in zip(inputs, before, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_empty_and_size_mismatch(activation):
    forward, backward, *_ = activation
    inputs = [torch.empty(0, 16, device=DEVICE_TYPE) for _ in range(3)]
    assert forward(*inputs[1:]).numel() == 0
    assert all(t.numel() == 0 for t in backward(*inputs))
    inputs[0] = torch.empty(8, device=DEVICE_TYPE)
    with pytest.raises(ValueError, match="same number of elements"):
        forward(*inputs[:2])
    with pytest.raises(ValueError, match="same number of elements"):
        backward(*inputs)


def test_contiguous_shapes_reuse_compiled_kernels(activation):
    forward, backward, _, fwd_kernel, bwd_kernel = activation
    device = getattr(torch, DEVICE_TYPE).current_device()
    sizes = []
    for shape in [(2, 32, 64), (2, 48, 64), (3, 64, 64)]:
        go, gate, up = (torch.zeros(shape, device=DEVICE_TYPE) for _ in range(3))
        forward(gate, up)
        backward(go, gate, up)
        sizes.append(
            tuple(len(k.device_caches[device][0]) for k in (fwd_kernel, bwd_kernel))
        )
    assert all(size > 0 for size in sizes[0])
    assert sizes[0] == sizes[1] == sizes[2]
