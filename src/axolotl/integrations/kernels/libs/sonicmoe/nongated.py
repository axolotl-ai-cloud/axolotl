# SPDX-License-Identifier: Apache-2.0
# Copyright (c) Axolotl AI

"""Non-gated (relu², optionally softcapped) grouped experts forward for the sonicmoe backend.

The sonic-moe op layer asserts gated epilogues (swiglu/geglu), so non-gated experts
route to a ``torch._grouped_mm`` MLP here with a hand-written backward (``_grouped_mm``
has no usable autograd). ``AXOLOTL_SONICMOE_NONGATED_FUSED=1`` takes the REGLU-duplication
path (``relu²(h) == relu(h)·h``) instead, and needs a build that allows the reglu epilogue.
"""

from __future__ import annotations

import torch


def _use_gmm(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(torch, "_grouped_mm")
        and torch.cuda.get_device_capability(x.device)[0] >= 9
    )


def relu2_softcap_params(module) -> tuple[float, bool] | None:
    """``(beta, round_before_square)`` when ``module.act_fn`` is a softcapped relu², else None."""
    act_fn = getattr(module, "act_fn", None)
    if act_fn is None or "softcap" not in type(act_fn).__name__.lower():
        return None
    return float(act_fn.beta), bool(getattr(act_fn, "round_before_square", False))


def _activation(h: torch.Tensor, softcap) -> torch.Tensor:
    """relu², on ``beta * tanh(h / beta)`` when softcapped (transformers' ``relu2_softcap``)."""
    if softcap is None:
        return torch.relu(h).square()
    beta, round_before_square = softcap
    c = beta * torch.tanh(h.float() / beta)
    if round_before_square:
        c = c.to(h.dtype)
    return torch.relu(c).square().to(h.dtype)


def _softcap_grad(h: torch.Tensor, softcap) -> torch.Tensor:
    """fp32 derivative of the softcapped relu² w.r.t. ``h``."""
    beta, round_before_square = softcap
    t = torch.tanh(h.float() / beta)
    c = beta * t
    if round_before_square:
        c = c.to(h.dtype)
    return 2.0 * torch.relu(c.float()) * (1.0 - t.square())


def _seg_linear(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Per-expert ``x_e @ w[e].T`` loop fallback; ``offs`` = [E] segment ends."""
    outs, start = [], 0
    for e, end in enumerate(offs.tolist()):
        outs.append(torch.nn.functional.linear(x[start:end], w[e]))
        start = end
    return torch.cat(outs, dim=0)


def _seg_outer(g: torch.Tensor, x: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Per-expert ``g_e^T @ x_e`` loop fallback → [E, dim_g, dim_x]."""
    E = offs.numel()
    out = g.new_zeros(E, g.shape[-1], x.shape[-1])
    start = 0
    for e, end in enumerate(offs.tolist()):
        if end > start:
            out[e] = g[start:end].transpose(0, 1) @ x[start:end]
        start = end
    return out


class _NonGatedGroupedMLP(torch.autograd.Function):
    """``y = act(x_g @ w1^T) @ w2^T`` per expert group; act = relu², optionally softcapped.

    ``x_g`` [T, L] expert-sorted, ``w1`` [E, I, L], ``w2`` [E, L, I],
    ``offs`` [E] int32 segment ends. Grads to ``x_g``, ``w1``, ``w2``.
    """

    @staticmethod
    def forward(ctx, x_g, w1, w2, offs, softcap=None):
        if _use_gmm(x_g):
            h = torch._grouped_mm(x_g, w1.transpose(-2, -1), offs=offs)
        else:
            h = _seg_linear(x_g, w1, offs)
        a = _activation(h, softcap)
        if _use_gmm(x_g):
            y = torch._grouped_mm(a, w2.transpose(-2, -1), offs=offs)
        else:
            y = _seg_linear(a, w2, offs)
        ctx.save_for_backward(x_g, w1, w2, offs, h)
        ctx.softcap = softcap
        return y

    @staticmethod
    def backward(ctx, g):
        x_g, w1, w2, offs, h = ctx.saved_tensors
        g = g.contiguous()
        a = _activation(h, ctx.softcap)
        gmm = _use_gmm(g)

        if gmm:
            da = torch._grouped_mm(g, w2, offs=offs)
        else:
            start, parts = 0, []
            for e, end in enumerate(offs.tolist()):
                parts.append(g[start:end] @ w2[e])
                start = end
            da = torch.cat(parts, dim=0)
        if ctx.softcap is None:
            dh = da * (2.0 * torch.relu(h))
        else:
            dh = (da.float() * _softcap_grad(h, ctx.softcap)).to(da.dtype)

        dw1 = dw2 = None
        if ctx.needs_input_grad[1]:
            dw1 = (
                torch._grouped_mm(dh.transpose(0, 1), x_g, offs=offs)
                if gmm
                else _seg_outer(dh, x_g, offs)
            )
        if ctx.needs_input_grad[2]:
            dw2 = (
                torch._grouped_mm(g.transpose(0, 1), a, offs=offs)
                if gmm
                else _seg_outer(g, a, offs)
            )

        if gmm:
            dx = torch._grouped_mm(dh, w1, offs=offs)
        else:
            start, parts = 0, []
            for e, end in enumerate(offs.tolist()):
                parts.append(dh[start:end] @ w1[e])
                start = end
            dx = torch.cat(parts, dim=0)
        # offs, and softcap when passed
        return (dx, dw1, dw2) + (None,) * (len(ctx.needs_input_grad) - 3)


def sonicmoe_nongated_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    num_experts: int,
    softcap: tuple[float, bool] | None = None,
) -> torch.Tensor:
    """Route → grouped non-gated relu² MLP → weighted combine."""
    from .nvfp4_lora import combine_expert_outputs, route_and_group

    x_g, expert_offsets, gather_idx, w_g = route_and_group(
        hidden_states, top_k_index, top_k_weights, num_experts
    )
    offs = expert_offsets[1:].to(device=x_g.device, dtype=torch.int32)
    y_g = _NonGatedGroupedMLP.apply(
        x_g, w1.contiguous(), w2.contiguous(), offs, softcap
    )
    return combine_expert_outputs(y_g, gather_idx, w_g, hidden_states.shape[0])
