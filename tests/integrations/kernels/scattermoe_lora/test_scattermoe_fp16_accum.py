# SPDX-License-Identifier: Apache-2.0
# Copyright (c) Axolotl AI
# Licensed under the Apache License, Version 2.0

"""Regression tests for FP32 accumulation and masked load zero-fill in ScatterMoE LoRA kernels."""

import pytest
import torch

from axolotl.integrations.kernels.libs.scattermoe_lora.kernels.ops import group_bwd_W
from axolotl.integrations.kernels.libs.scattermoe_lora.kernels.single import (
    single2scatter,
)

DEVICE = "cuda"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)


@pytest.mark.parametrize("fan_out", [1, 2])
@pytest.mark.parametrize(
    "x_pos,x_neg,w_pos,w_neg,expected",
    [
        # Canceling K-block partial sums (+80000 and -80000 -> 0.0)
        (25.0, -25.0, 25.0, 25.0, 0.0),
        # Overflowing K-block partial sums (+76800 and -74240 -> 2560.0)
        (20.0, 20.0, 30.0, -29.0, 2560.0),
        # Single elementwise product overflow (+90000 and -90000 -> 0.0)
        (300.0, -300.0, 300.0, 300.0, 0.0),
    ],
)
def test_single2scatter_fp16_accum_no_overflow(
    fan_out, x_pos, x_neg, w_pos, w_neg, expected
):
    x_rows = 1 if fan_out > 1 else 2
    x = torch.cat(
        [
            torch.full((x_rows, 128), x_pos, device=DEVICE, dtype=torch.float16),
            torch.full((x_rows, 128), x_neg, device=DEVICE, dtype=torch.float16),
        ],
        dim=1,
    )
    w = torch.cat(
        [
            torch.full((2, 128, 128), w_pos, device=DEVICE, dtype=torch.float16),
            torch.full((2, 128, 128), w_neg, device=DEVICE, dtype=torch.float16),
        ],
        dim=1,
    )
    expert_idxs = torch.tensor([[0, 1]], device=DEVICE, dtype=torch.int32)
    out = single2scatter(x, w, expert_idxs)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.full_like(out, expected))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_single2scatter_unaligned_matches_fp32_ref(dtype):
    torch.manual_seed(0)
    E, K, N, k = 3, 259, 133, 2
    x = torch.randn(k, K, device=DEVICE, dtype=dtype)
    w = torch.randn(E, K, N, device=DEVICE, dtype=dtype)
    expert_idxs = torch.tensor([[2, 0]], device=DEVICE, dtype=torch.int32)
    out = single2scatter(x, w, expert_idxs)
    ref = torch.stack(
        [
            (x[i].float() @ w[expert_idxs[0, i].item()].float()).to(dtype)
            for i in range(k)
        ],
        dim=0,
    )
    rtol, atol = (
        (1e-2, 1e-2)
        if dtype == torch.bfloat16
        else ((1e-3, 1e-3) if dtype == torch.float16 else (1e-5, 1e-5))
    )
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


def test_single2scatter_bf16_canceling_large_blocks():
    # Block 0 sums 65536 + 1 = 65537 and block 1 sums -65536; BF16 reduction drops the 1.0 in block 0.
    x = torch.ones((1, 256), device=DEVICE, dtype=torch.bfloat16)
    w = torch.zeros((1, 256, 128), device=DEVICE, dtype=torch.bfloat16)
    w[:, :64, :] = 1024.0
    w[:, 64, :] = 1.0
    w[:, 128:192, :] = -1024.0
    expert_idxs = torch.zeros((1, 1), device=DEVICE, dtype=torch.int32)
    out = single2scatter(x, w, expert_idxs)
    assert torch.equal(out, torch.full_like(out, 1.0))


@pytest.mark.parametrize(
    "pos,neg,expected",
    [
        # Canceling M-block sums (+65536 and -65536 -> 0.0)
        (2048.0, -2048.0, 0.0),
        # Overflowing M-block sums (+76800 and -74240 -> 2560.0)
        (2400.0, -2320.0, 2560.0),
    ],
)
def test_group_bwd_w_fp16_bias_accum_no_overflow(pos, neg, expected):
    dy = torch.cat(
        [
            torch.full((32, 128), pos, device=DEVICE, dtype=torch.float16),
            torch.full((32, 128), neg, device=DEVICE, dtype=torch.float16),
        ],
        dim=0,
    )
    x = torch.ones((64, 128), device=DEVICE, dtype=torch.float16)
    expert_offsets = torch.tensor([64], device=DEVICE, dtype=torch.int32)
    dw, db = group_bwd_W(dy, x, expert_offsets, E=1, has_bias=True)
    torch.cuda.synchronize()
    assert torch.isfinite(dw).all()
    assert torch.isfinite(db).all()
    assert torch.equal(db, torch.full_like(db, expected))
    assert torch.equal(dw, torch.full_like(dw, expected))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_bias", [False, True])
def test_group_bwd_w_unaligned_nan_bordered_multi_expert(dtype, has_bias):
    # Borders filled with NaN confirm masked loads use other=0.0 on unaligned M, K, N.
    torch.manual_seed(1)
    M, K, N, E = 50, 131, 133, 3
    x_buf = torch.full((M + 16, K + 16), float("nan"), device=DEVICE, dtype=dtype)
    dy_buf = torch.full((M + 16, N + 16), float("nan"), device=DEVICE, dtype=dtype)
    x_buf[:M, :K] = torch.randn(M, K, device=DEVICE, dtype=dtype)
    dy_buf[:M, :N] = torch.randn(M, N, device=DEVICE, dtype=dtype)
    x = x_buf[:M, :K]
    dy = dy_buf[:M, :N]
    # Expert 1 intentionally has zero routed tokens.
    expert_offsets = torch.tensor([17, 17, M], device=DEVICE, dtype=torch.int32)
    dw, db = group_bwd_W(dy, x, expert_offsets, E=E, has_bias=has_bias)
    assert torch.isfinite(dw).all()

    ref_dw = torch.zeros((E, K, N), device=DEVICE, dtype=dtype)
    ref_db = torch.zeros((E, N), device=DEVICE, dtype=dtype)
    start = 0
    for e in range(E):
        end = int(expert_offsets[e].item())
        if end > start:
            ref_dw[e] = (x[start:end].float().T @ dy[start:end].float()).to(dtype)
            ref_db[e] = dy[start:end].float().sum(dim=0).to(dtype)
        start = end

    # group_bwd_W runs tl.dot with ALLOW_TF32=True, so float32 dw has TF32 rounding while db is exact FP32.
    dw_rtol, dw_atol = (
        (2e-2, 2e-2)
        if dtype == torch.bfloat16
        else ((1e-2, 1e-2) if dtype == torch.float16 else (2e-2, 2e-2))
    )
    db_rtol, db_atol = (
        (2e-2, 2e-2)
        if dtype == torch.bfloat16
        else ((1e-2, 1e-2) if dtype == torch.float16 else (1e-5, 1e-5))
    )
    torch.testing.assert_close(dw, ref_dw, rtol=dw_rtol, atol=dw_atol)
    if has_bias:
        assert db is not None and torch.isfinite(db).all()
        torch.testing.assert_close(db, ref_db, rtol=db_rtol, atol=db_atol)
    else:
        assert db is None


def test_group_bwd_w_bf16_bias_preserves_fp32_precision():
    # Block 0 sums 16384 + 1 = 16385 and block 1 sums -16384; BF16 reduction drops the 1.0 in block 0.
    dy = torch.zeros((48, 128), device=DEVICE, dtype=torch.bfloat16)
    dy[:16, :] = 1024.0
    dy[16, :] = 1.0
    dy[32:48, :] = -1024.0
    x = torch.ones((48, 128), device=DEVICE, dtype=torch.bfloat16)
    expert_offsets = torch.tensor([48], device=DEVICE, dtype=torch.int32)
    _, db = group_bwd_W(dy, x, expert_offsets, E=1, has_bias=True)
    assert torch.isfinite(db).all()
    assert torch.equal(db, torch.full_like(db, 1.0))
