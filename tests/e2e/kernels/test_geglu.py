"""Tests for GEGLU activation function Triton kernels."""

import pytest
import torch
import torch.nn.functional as F

from tests.accelerator import DEVICE_TYPE, gpu_available

pytest.importorskip("triton")

from axolotl.kernels.geglu import geglu_backward, geglu_forward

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
