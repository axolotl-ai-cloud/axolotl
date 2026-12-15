"""Tests for SwiGLU activation function Triton kernels."""

import pytest
import torch
import torch.nn.functional as F

from tests.accelerator import DEVICE_TYPE, gpu_available

pytest.importorskip("triton")

from axolotl.kernels.swiglu import swiglu_backward, swiglu_forward

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not gpu_available(), reason="GPU required"),
]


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
