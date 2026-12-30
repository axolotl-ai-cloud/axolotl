"""Fused Triton kernel for DoRA weight norm computation.

Replaces the unfused ``torch.linalg.norm(W + s * B @ A, dim=1)`` which
materializes a full ``[out_features, in_features]`` intermediate tensor
(e.g. ~224 MB for an 8B MLP layer) per DoRA linear layer per forward pass.
Instead, the ``W + s * B @ A`` matrix product is computed in tiles inside the
kernel without materializing the full matrix.
"""

import torch
import triton
import triton.language as tl
from bitsandbytes.functional import QuantState

from .quantize import dequantize

_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = torch.cuda.get_device_properties(device).multi_processor_count
        _SM_COUNT_CACHE[idx] = sm
    return sm


@triton.jit
def _dora_fused_norm_kernel(
    # Pointers
    W_ptr,  # base weight [out, in] (dequantized, row-major)
    B_ptr,  # LoRA B [out, rank] (row-major)
    A_ptr,  # LoRA A [rank, in] (row-major)
    mag_ptr,  # magnitude vector [out]
    out_ptr,  # output mag_norm_scale [out]
    # Shapes
    out_features,
    in_features,
    rank,
    # Scaling
    lora_scale,  # float scaling factor
    # Block sizes
    BLOCK_IN: tl.constexpr,
    BLOCK_R: tl.constexpr,  # >= rank, power of 2
):
    """Compute mag_norm_scale[i] = magnitude[i] / ||W[i,:] + s * (B[i,:] @ A)[:] ||_2

    Each program handles one output row. Used for fp32 inputs or tiny shapes
    where Tensor Core tiling is not applicable.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= out_features:
        return

    norm_sq_acc = tl.zeros([BLOCK_IN], dtype=tl.float32)

    for start in range(0, in_features, BLOCK_IN):
        cols = start + tl.arange(0, BLOCK_IN)
        col_mask = cols < in_features

        w_vals = tl.load(
            W_ptr + row * in_features + cols,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)

        ba_vals = tl.zeros([BLOCK_IN], dtype=tl.float32)
        for r in tl.static_range(BLOCK_R):
            b_val = tl.load(
                B_ptr + row * rank + r,
                mask=(r < rank),
                other=0.0,
            ).to(tl.float32)
            a_vals = tl.load(
                A_ptr + r * in_features + cols,
                mask=(col_mask & (r < rank)),
                other=0.0,
            ).to(tl.float32)
            ba_vals += b_val * a_vals

        combined = w_vals + lora_scale * ba_vals
        norm_sq_acc += tl.where(col_mask, combined * combined, 0.0)

    norm_sq = tl.sum(norm_sq_acc, axis=0)
    norm = tl.sqrt(norm_sq + 1e-12)
    mag = tl.load(mag_ptr + row).to(tl.float32)
    scale = mag / norm
    tl.store(out_ptr + row, scale)


@triton.jit
def _dora_fused_norm_tc_kernel(
    W_ptr,
    B_ptr,
    A_ptr,
    mag_ptr,
    out_ptr,
    partial_ptr,
    out_features,
    in_features,
    rank,
    lora_scale,
    cols_per_split,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SINGLE_K: tl.constexpr,
    SPLIT_N: tl.constexpr,
):
    """2D tiled Tensor-Core DoRA norm kernel for bf16/fp16 weights.

    Reuses each [BLOCK_K, BLOCK_N] tile of A across BLOCK_M output rows via
    tl.dot (with fp32 accumulation) and optionally splits in_features across
    gridDim.y to keep all SMs saturated.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < out_features

    col_begin = pid_n * cols_per_split
    col_end = tl.minimum(col_begin + cols_per_split, in_features)

    if SINGLE_K:
        ks = tl.arange(0, BLOCK_K)
        k_mask = ks < rank
        b_tile = tl.load(
            B_ptr + rows[:, None] * rank + ks[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )

    norm_sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    for start in range(col_begin, col_end, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        col_mask = cols < col_end

        if SINGLE_K:
            a_tile = tl.load(
                A_ptr + ks[:, None].to(tl.int64) * in_features + cols[None, :],
                mask=k_mask[:, None] & col_mask[None, :],
                other=0.0,
            )
            ba = tl.dot(b_tile, a_tile)
        else:
            ba = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for k_start in range(0, rank, BLOCK_K):
                ks = k_start + tl.arange(0, BLOCK_K)
                k_mask = ks < rank
                b_k = tl.load(
                    B_ptr + rows[:, None] * rank + ks[None, :],
                    mask=row_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                a_k = tl.load(
                    A_ptr + ks[:, None].to(tl.int64) * in_features + cols[None, :],
                    mask=k_mask[:, None] & col_mask[None, :],
                    other=0.0,
                )
                ba = tl.dot(b_k, a_k, acc=ba)

        w_tile = tl.load(
            W_ptr + rows[:, None] * in_features + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        combined = w_tile + lora_scale * ba
        combined = tl.where(col_mask[None, :], combined, 0.0)
        norm_sq += tl.sum(combined * combined, axis=1)

    if SPLIT_N:
        tl.store(partial_ptr + pid_n * out_features + rows, norm_sq, mask=row_mask)
    else:
        norm = tl.sqrt(norm_sq + 1e-12)
        mag = tl.load(mag_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + rows, mag / norm, mask=row_mask)


@triton.jit
def _dora_reduce_norm_kernel(
    partial_ptr,
    mag_ptr,
    out_ptr,
    out_features,
    num_splits: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < out_features
    acc = tl.zeros([BLOCK_M], dtype=tl.float32)
    for s in tl.static_range(num_splits):
        acc += tl.load(partial_ptr + s * out_features + rows, mask=mask, other=0.0)
    norm = tl.sqrt(acc + 1e-12)
    mag = tl.load(mag_ptr + rows, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + rows, mag / norm, mask=mask)


def triton_dora_scale(
    W: torch.Tensor,
    W_quant: QuantState | torch.Tensor | None,
    A: torch.Tensor,
    B: torch.Tensor,
    s: float,
    magnitude: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute DoRA mag_norm_scale using fused Triton kernel.

    Computes B@A in tiles inside the kernel, avoiding the full
    [out_features, in_features] materialization.

    Args:
        W: base weight [out, in] (possibly quantized)
        W_quant: quantization state (NF4 `QuantState`, FP8 scale, or None)
        A: LoRA A [rank, in]
        B: LoRA B [out, rank]
        s: LoRA scaling factor
        magnitude: learned magnitude [out]
        dtype: compute dtype

    Returns:
        mag_norm_scale: [out] tensor = magnitude / ||W + s * B @ A||_2
    """
    # Dequantize W to [out, in]
    W_full = dequantize(W.t(), W_quant).t().contiguous().to(dtype)

    out_features, in_features = W_full.shape
    rank = A.shape[0]

    out = torch.empty(out_features, dtype=dtype, device=W.device)
    if out_features == 0:
        return out.detach()

    B_c = B.contiguous().to(dtype)
    A_c = A.contiguous().to(dtype)
    mag_c = magnitude.contiguous()

    if dtype in (torch.bfloat16, torch.float16) and out_features >= 16 and in_features >= 16 and rank >= 1:
        block_m = 32 if out_features >= 2048 else 16
        block_n = 128
        block_k = min(64, max(16, triton.next_power_of_2(rank)))
        single_k = rank <= block_k
        m_blocks = triton.cdiv(out_features, block_m)
        n_tiles = triton.cdiv(in_features, block_n)

        sm_count = _get_sm_count(W_full.device)
        if sm_count > 0 and m_blocks < sm_count * 4 and n_tiles >= 4:
            target_splits = min(n_tiles // 2, triton.cdiv(sm_count * 4, m_blocks))
            split_n = min(16, max(1, target_splits))
            split_n = 1 << (split_n.bit_length() - 1)
        else:
            split_n = 1
        cols_per_split = triton.cdiv(triton.cdiv(in_features, split_n), block_n) * block_n
        split_n = triton.cdiv(in_features, cols_per_split)

        if split_n > 1:
            partial = torch.empty(
                (split_n, out_features), dtype=torch.float32, device=W_full.device
            )
            _dora_fused_norm_tc_kernel[(m_blocks, split_n)](
                W_full,
                B_c,
                A_c,
                mag_c,
                out,
                partial,
                out_features=out_features,
                in_features=in_features,
                rank=rank,
                lora_scale=s,
                cols_per_split=cols_per_split,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                SINGLE_K=single_k,
                SPLIT_N=True,
                num_warps=4,
            )
            _dora_reduce_norm_kernel[(triton.cdiv(out_features, 256),)](
                partial,
                mag_c,
                out,
                out_features=out_features,
                num_splits=split_n,
                BLOCK_M=256,
                num_warps=4,
            )
        else:
            _dora_fused_norm_tc_kernel[(m_blocks, 1)](
                W_full,
                B_c,
                A_c,
                mag_c,
                out,
                out,
                out_features=out_features,
                in_features=in_features,
                rank=rank,
                lora_scale=s,
                cols_per_split=in_features,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                SINGLE_K=single_k,
                SPLIT_N=False,
                num_warps=4,
            )
        return out.detach()

    # Fallback for fp32 or tiny shapes
    BLOCK_IN = triton.next_power_of_2(min(in_features, 2048))
    BLOCK_R = triton.next_power_of_2(max(1, rank))

    _dora_fused_norm_kernel[(out_features,)](
        W_full,
        B_c,
        A_c,
        mag_c,
        out,
        out_features=out_features,
        in_features=in_features,
        rank=rank,
        lora_scale=s,
        BLOCK_IN=BLOCK_IN,
        BLOCK_R=BLOCK_R,
    )

    return out.detach()
