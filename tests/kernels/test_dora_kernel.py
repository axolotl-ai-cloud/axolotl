"""Unit tests for the fused Triton DoRA weight-norm kernel."""

import pytest
import torch

from axolotl.kernels.dora import _get_sm_count, triton_dora_scale


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "out_features,in_features,rank",
    [
        (8, 32, 4),
        (37, 17, 3),
        (128, 256, 1),
        (1024, 4096, 12),
        (4096, 4096, 32),
        (4099, 1536, 48),
        (4096, 4096, 96),
        (8192, 4096, 128),
    ],
)
def test_triton_dora_scale_matches_reference(dtype, out_features, in_features, rank):
    torch.manual_seed(42)
    W = torch.randn(out_features, in_features, device="cuda", dtype=dtype)
    B = torch.randn(out_features, rank, device="cuda", dtype=dtype) * 0.05
    A = torch.randn(rank, in_features, device="cuda", dtype=dtype) * 0.05
    mag = torch.rand(out_features, device="cuda", dtype=dtype) + 0.5
    s = 0.5

    got = triton_dora_scale(W, None, A, B, s, mag, dtype)
    combined = W.float() + s * (B.float() @ A.float())
    ref = (mag.float() / torch.sqrt((combined * combined).sum(dim=1) + 1e-12)).to(dtype)

    atol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(got, ref, atol=atol, rtol=atol)


def test_get_sm_count_non_cuda_safe():
    assert _get_sm_count(torch.device("cpu")) == 0
