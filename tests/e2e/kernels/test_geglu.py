"""Tests for GEGLU activation function Triton kernels."""

import pytest
import torch
import torch.nn.functional as F

from tests.accelerator import DEVICE_TYPE, gpu_available

pytest.importorskip("triton")

from axolotl.kernels.geglu import _geglu_bwd_op, geglu_backward, geglu_forward

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not gpu_available(), reason="GPU required"),
]


@pytest.mark.flaky(retries=1, delay=5)
@pytest.mark.parametrize(
    "torch_seed",
    [0, 42],
)
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_geglu_forward_values(torch_seed, approximate):
    """Test GEGLU forward pass matches PyTorch reference implementation."""
    torch.manual_seed(torch_seed)

    gate = torch.randn(2, 3, 64, device=DEVICE_TYPE)
    up = torch.randn(2, 3, 64, device=DEVICE_TYPE)

    # Custom implementation
    triton_out = geglu_forward(gate.clone(), up.clone(), approximate == "tanh")

    # PyTorch reference
    torch_out = F.gelu(gate, approximate=approximate) * up

    assert triton_out.shape == gate.shape
    assert triton_out.dtype == gate.dtype
    assert triton_out.device == gate.device
    assert torch.allclose(triton_out, torch_out, rtol=1e-3, atol=1e-5)


@pytest.mark.flaky(retries=1, delay=5)
@pytest.mark.parametrize(
    "torch_seed",
    [0, 42],
)
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_geglu_backward(torch_seed, approximate):
    """Test GEGLU backward pass matches PyTorch autograd."""
    torch.manual_seed(torch_seed)

    gate = torch.randn(2, 3, 64, device=DEVICE_TYPE, requires_grad=True)
    up = torch.randn(2, 3, 64, device=DEVICE_TYPE, requires_grad=True)
    grad_output = torch.randn(2, 3, 64, device=DEVICE_TYPE)

    # PyTorch reference - compute intermediates
    gelu_gate = F.gelu(gate, approximate=approximate)
    torch_out = gelu_gate * up
    torch_out.backward(grad_output)

    # Custom backward pass
    gate_clone = gate.clone().detach()
    up_clone = up.clone().detach()
    grad_output_clone = grad_output.clone()

    h, grad_gate, grad_up = geglu_backward(
        grad_output_clone, gate_clone, up_clone, approximate == "tanh"
    )

    # Compare outputs and gradients
    assert torch.allclose(h, torch_out, rtol=1e-3, atol=1e-5)
    assert torch.allclose(grad_gate, gate.grad, rtol=1e-3, atol=1e-5)
    assert torch.allclose(grad_up, up.grad, rtol=1e-3, atol=1e-5)


def test_geglu_inplace_preservation():
    """Test that GEGLU backward doesn't modify original tensors unexpectedly."""
    gate = torch.randn(2, 3, 64, device=DEVICE_TYPE)
    up = torch.randn(2, 3, 64, device=DEVICE_TYPE)
    grad_output = torch.randn(2, 3, 64, device=DEVICE_TYPE)

    gate_copy = gate.clone()
    up_copy = up.clone()
    grad_copy = grad_output.clone()

    geglu_backward(grad_output, gate, up)

    assert not torch.equal(gate, gate_copy), "Gate should be modified in-place"
    assert not torch.equal(up, up_copy), "Up should be modified in-place"
    assert not torch.equal(grad_output, grad_copy), (
        "Grad output should be modified in-place"
    )


def _non_contiguous_pair(layout: str):
    torch.manual_seed(0)
    if layout == "chunk":
        gate_up = torch.randn(8, 32, device=DEVICE_TYPE, dtype=torch.float32)
        gate, up = gate_up.chunk(2, dim=-1)
        return gate, up, gate_up
    if layout == "transposed":
        gate = torch.randn(16, 8, device=DEVICE_TYPE, dtype=torch.float32).T
        up = torch.randn(16, 8, device=DEVICE_TYPE, dtype=torch.float32).T
        return gate, up, None
    if layout == "expanded":
        gate = torch.randn(1, 16, device=DEVICE_TYPE, dtype=torch.float32).expand(8, 16)
        up = torch.randn(8, 16, device=DEVICE_TYPE, dtype=torch.float32)
        return gate, up, None
    raise ValueError(f"Unknown layout: {layout}")


@pytest.mark.parametrize("approximate", ["none", "tanh"])
@pytest.mark.parametrize("layout", ["chunk", "transposed", "expanded"])
def test_geglu_forward_non_contiguous(approximate, layout):
    gate, up, _ = _non_contiguous_pair(layout)
    assert not gate.is_contiguous()

    triton_out = geglu_forward(gate, up, approximate == "tanh")
    torch_out = F.gelu(gate, approximate=approximate) * up

    assert triton_out.is_contiguous()
    assert torch.allclose(triton_out, torch_out, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("approximate", ["none", "tanh"])
@pytest.mark.parametrize("layout", ["chunk", "transposed", "expanded"])
def test_geglu_backward_non_contiguous(approximate, layout):
    gate, up, _ = _non_contiguous_pair(layout)
    grad_output = torch.randn_like(gate, memory_format=torch.contiguous_format)
    before = tuple(t.clone() for t in (grad_output, gate, up))
    with pytest.raises(ValueError, match="contiguous"):
        geglu_backward(grad_output, gate, up, approximate == "tanh")
    for actual, expected in zip((grad_output, gate, up), before, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_geglu_bwd_op_rejects_non_contiguous_and_mismatched_sizes():
    gate_up = torch.randn(8, 32, device=DEVICE_TYPE)
    gate, up = gate_up.chunk(2, dim=-1)
    grad_output = torch.randn(8, 16, device=DEVICE_TYPE)

    with pytest.raises(ValueError, match="contiguous"):
        _geglu_bwd_op(grad_output, gate, up)

    with pytest.raises(ValueError, match="contiguous"):
        _geglu_bwd_op(grad_output.T, gate.contiguous().T, up.contiguous().T, True)

    with pytest.raises(ValueError, match="same number of elements"):
        geglu_forward(grad_output, torch.randn(8, 8, device=DEVICE_TYPE))

    with pytest.raises(ValueError, match="same number of elements"):
        _geglu_bwd_op(
            grad_output,
            gate.contiguous(),
            torch.randn(8, 8, device=DEVICE_TYPE),
        )


def test_geglu_empty_tensors():
    gate = torch.empty(0, 16, device=DEVICE_TYPE)
    up = torch.empty(0, 16, device=DEVICE_TYPE)
    grad_output = torch.empty(0, 16, device=DEVICE_TYPE)

    out = geglu_forward(gate, up)
    h, dg, du = geglu_backward(grad_output, gate, up)

    assert out.shape == (0, 16) and out.is_contiguous()
    assert h.shape == dg.shape == du.shape == (0, 16)
