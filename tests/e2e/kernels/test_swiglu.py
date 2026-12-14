"""Tests for SwiGLU activation function Triton kernels."""

import pytest
import torch
import torch.nn.functional as F

from tests.accelerator import DEVICE_TYPE

pytest.importorskip("triton")

from axolotl.kernels.swiglu import _swiglu_bwd_op, swiglu_backward, swiglu_forward


def test_swiglu_forward_values():
    """Test SwiGLU forward pass matches PyTorch reference implementation"""
    gate = torch.randn(2, 3, 64, device=DEVICE_TYPE)
    up = torch.randn(2, 3, 64, device=DEVICE_TYPE)

    # Custom implementation
    triton_out = swiglu_forward(gate.clone(), up.clone())

    # PyTorch reference
    torch_out = F.silu(gate) * up

    assert triton_out.shape == gate.shape
    assert triton_out.dtype == gate.dtype
    assert triton_out.device == gate.device
    assert torch.allclose(triton_out, torch_out, rtol=1e-3)


def test_swiglu_backward():
    """Test SwiGLU backward pass matches PyTorch autograd"""
    gate = torch.randn(2, 3, 64, device=DEVICE_TYPE, requires_grad=True)
    up = torch.randn(2, 3, 64, device=DEVICE_TYPE, requires_grad=True)
    grad_output = torch.randn(2, 3, 64, device=DEVICE_TYPE)

    # PyTorch reference - compute intermediates
    silu_gate = F.silu(gate)
    torch_out = silu_gate * up
    torch_out.backward(grad_output)

    # Custom backward pass
    gate_clone = gate.clone().detach()
    up_clone = up.clone().detach()
    grad_output_clone = grad_output.clone()

    h, our_grad_gate, our_grad_up = swiglu_backward(
        grad_output_clone, gate_clone, up_clone
    )

    # Compare outputs and gradients
    assert torch.allclose(h, torch_out, rtol=1e-3)
    assert torch.allclose(our_grad_gate, gate.grad, rtol=1e-3)
    assert torch.allclose(our_grad_up, up.grad, rtol=1e-3)


def test_swiglu_inplace_preservation():
    """Test that SwiGLU backward doesn't modify original tensors unexpectedly"""
    gate = torch.randn(2, 3, 64, device=DEVICE_TYPE)
    up = torch.randn(2, 3, 64, device=DEVICE_TYPE)
    grad_output = torch.randn(2, 3, 64, device=DEVICE_TYPE)

    gate_copy = gate.clone()
    up_copy = up.clone()
    grad_copy = grad_output.clone()

    swiglu_backward(grad_output, gate, up)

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


@pytest.mark.parametrize("layout", ["chunk", "transposed", "expanded"])
def test_swiglu_forward_non_contiguous(layout):
    gate, up, _ = _non_contiguous_pair(layout)
    assert not gate.is_contiguous()

    triton_out = swiglu_forward(gate, up)
    torch_out = F.silu(gate) * up

    assert triton_out.is_contiguous()
    assert torch.allclose(triton_out, torch_out, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("layout", ["chunk", "transposed", "expanded"])
def test_swiglu_backward_non_contiguous(layout):
    gate, up, backing = _non_contiguous_pair(layout)
    backing_before = backing.clone() if backing is not None else None
    grad_output = torch.randn(
        gate.shape[1], gate.shape[0], device=DEVICE_TYPE, dtype=torch.float32
    ).T
    assert not gate.is_contiguous()
    assert not grad_output.is_contiguous()

    gate_ref = gate.detach().clone().requires_grad_(True)
    up_ref = up.detach().clone().requires_grad_(True)
    torch_out = F.silu(gate_ref) * up_ref
    torch_out.backward(grad_output)

    h, grad_gate, grad_up = swiglu_backward(grad_output, gate, up)

    assert torch.allclose(h, torch_out, rtol=1e-3, atol=1e-5)
    assert torch.allclose(grad_gate, gate_ref.grad, rtol=1e-3, atol=1e-5)
    assert torch.allclose(grad_up, up_ref.grad, rtol=1e-3, atol=1e-5)
    if backing_before is not None:
        assert torch.equal(backing, backing_before), (
            "Non-contiguous sibling views must not be corrupted in-place"
        )


def test_swiglu_bwd_op_rejects_non_contiguous_and_mismatched_shapes():
    gate_up = torch.randn(8, 32, device=DEVICE_TYPE)
    gate, up = gate_up.chunk(2, dim=-1)
    grad_output = torch.randn(8, 16, device=DEVICE_TYPE)

    with pytest.raises(ValueError, match="contiguous"):
        _swiglu_bwd_op(grad_output, gate, up)

    with pytest.raises(ValueError, match="contiguous"):
        _swiglu_bwd_op(grad_output.T, gate.contiguous().T, up.contiguous().T)

    with pytest.raises(ValueError, match="same shape"):
        swiglu_forward(grad_output, torch.randn(8, 8, device=DEVICE_TYPE))

    with pytest.raises(ValueError, match="same shape"):
        _swiglu_bwd_op(
            grad_output,
            gate.contiguous(),
            torch.randn(8, 8, device=DEVICE_TYPE),
        )


def test_swiglu_empty_tensors():
    gate = torch.empty(0, 16, device=DEVICE_TYPE)
    up = torch.empty(0, 16, device=DEVICE_TYPE)
    grad_output = torch.empty(0, 16, device=DEVICE_TYPE)

    out = swiglu_forward(gate, up)
    h, dg, du = swiglu_backward(grad_output, gate, up)

    assert out.shape == (0, 16) and out.is_contiguous()
    assert h.shape == dg.shape == du.shape == (0, 16)
