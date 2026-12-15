"""Tests for ReLU-squared activation Triton kernels and non-contiguous layouts."""

import pytest
import torch

pytest.importorskip("triton", reason="triton required for relu2 kernel tests")

from axolotl.kernels.relu2 import (  # noqa: E402
    apply_relu2,
    relu2_backward,
    relu2_forward,
)

from tests.accelerator import DEVICE_TYPE, gpu_available  # noqa: E402


def _make_layout(base: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "transposed":
        return base.T
    if layout == "chunk":
        return torch.cat([base, torch.randn_like(base)], dim=-1).chunk(2, dim=-1)[0]
    if layout == "expanded":
        return base[:1].expand_as(base)
    raise ValueError(f"Unknown layout: {layout}")


@pytest.mark.parametrize("layout", ["transposed", "chunk", "expanded"])
def test_relu2_cpu_non_contiguous(layout):
    torch.manual_seed(0)
    base = torch.randn(4, 6, dtype=torch.float32)
    x = _make_layout(base, layout).detach().requires_grad_(True)
    x_ref = _make_layout(base, layout).detach().requires_grad_(True)
    grad = torch.randn(x.shape, dtype=torch.float32)

    out = apply_relu2(x)
    ref = x_ref.clamp_min(0).square()
    out.backward(grad)
    ref.backward(grad)

    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(x.grad, x_ref.grad)


@pytest.mark.gpu
@pytest.mark.skipif(not gpu_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["transposed", "chunk", "expanded"])
def test_relu2_gpu_non_contiguous_forward_and_backward(dtype, layout):
    torch.manual_seed(0)

    base = torch.randn(8, 16, device=DEVICE_TYPE, dtype=dtype)
    x = _make_layout(base, layout).detach().requires_grad_(True)
    x_ref = _make_layout(base, layout).detach().requires_grad_(True)
    assert not x.is_contiguous()

    # Non-contiguous upstream gradient as well
    grad_base = torch.randn(x.shape[1], x.shape[0], device=DEVICE_TYPE, dtype=dtype)
    grad = grad_base.T
    assert not grad.is_contiguous()

    out = apply_relu2(x)
    ref = x_ref.clamp_min(0).square()
    out.backward(grad)
    ref.backward(grad)

    assert out.is_contiguous()
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(x.grad, x_ref.grad)


@pytest.mark.gpu
@pytest.mark.skipif(not gpu_available(), reason="GPU required")
def test_relu2_gpu_transposed_exact_gradient():
    t = torch.tensor(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=DEVICE_TYPE, dtype=torch.float32
    )
    x_t = t.T.detach().requires_grad_(True)
    x_t_ref = t.T.detach().requires_grad_(True)

    apply_relu2(x_t).sum().backward()
    (x_t_ref.clamp_min(0) ** 2).sum().backward()

    assert torch.equal(x_t.grad, x_t_ref.grad)


@pytest.mark.gpu
@pytest.mark.skipif(not gpu_available(), reason="GPU required")
@pytest.mark.parametrize("shape", [(0, 16), (4, 0), (0,)])
def test_relu2_gpu_empty_tensors(shape):
    x = torch.empty(shape, device=DEVICE_TYPE, dtype=torch.float32)
    grad = torch.empty(shape, device=DEVICE_TYPE, dtype=torch.float32)

    out = relu2_forward(x)
    dx = relu2_backward(grad, x)

    assert out.shape == shape and out.is_contiguous()
    assert dx.shape == shape and dx.is_contiguous()


@pytest.mark.gpu
@pytest.mark.skipif(not gpu_available(), reason="GPU required")
def test_relu2_backward_size_mismatch_raises():
    x = torch.randn(4, 8, device=DEVICE_TYPE)
    grad = torch.randn(8, 5, device=DEVICE_TYPE)

    with pytest.raises(ValueError, match="same number of elements"):
        relu2_backward(grad, x)


@pytest.mark.gpu
@pytest.mark.skipif(not gpu_available(), reason="GPU required")
def test_relu2_backward_accepts_equal_numel_reshaped_gradient():
    x = torch.randn(4, 8, device=DEVICE_TYPE)
    grad = torch.randn(8, 4, device=DEVICE_TYPE)
    expected = grad.reshape_as(x) * (2 * x.clamp_min(0))
    torch.testing.assert_close(relu2_backward(grad, x), expected)
