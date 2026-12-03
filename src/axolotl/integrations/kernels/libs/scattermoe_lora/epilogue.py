"""Refuse experts whose declared epilogue scattermoe's gated path would not reproduce.

Outside the gpt_oss layout, every scattermoe path computes
``act_fn(gate.clamp(max=limit)) * up.clamp(-limit, limit)`` from ``self.limit``,
while each experts class declares its real epilogue in ``_apply_gate``. Softcapped
or alpha GLUs, a limit named ``swiglu_limit`` (HYV4, GLM-5 Next) and a small limit
applied after the activation (Step3p7, ``limit_after_act``) differ from that, so
compare the two numerically rather than by model type.
"""

from __future__ import annotations

import itertools
import math

import torch

_PROBE_WIDTH = 16


def _scattermoe_gate(experts, gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    limit = getattr(experts, "limit", None)
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return experts.act_fn(gate) * up


def _probe_device(module) -> torch.device:
    for tensor in itertools.chain(module.parameters(), module.buffers()):
        if tensor.device.type != "meta":
            return tensor.device
    return torch.device("cpu")


def scattermoe_epilogue_mismatch(experts) -> str | None:
    """Why scattermoe would miscompute ``experts``' gate, or None when it matches."""
    from .experts import _is_gptoss_layout

    if not getattr(experts, "has_gate", True) or _is_gptoss_layout(experts):
        return None
    if not hasattr(experts, "_apply_gate"):
        return None
    limits = [getattr(experts, attr, None) for attr in ("limit", "swiglu_limit")]
    finite = [float(v) for v in limits if v is not None and math.isfinite(float(v))]
    # span past any clamp so a missing or misplaced clamp cannot pass by luck
    scale = 3.0 * max(finite, default=2.0)
    generator = torch.Generator().manual_seed(0)
    probe = torch.randn(256, _PROBE_WIDTH, generator=generator) * scale
    # a hub-kernelized act_fn only runs on the device it was kernelized for
    probe = probe.to(_probe_device(experts))
    try:
        with torch.no_grad():
            want = experts._apply_gate(probe)
    except Exception:  # noqa: BLE001
        # the eager experts cannot run this either; their own forward raises later
        return None
    try:
        with torch.no_grad():
            got = _scattermoe_gate(experts, probe)
    except Exception as err:  # noqa: BLE001
        return f"scattermoe cannot apply its activation ({err})"
    if got.shape == want.shape and torch.allclose(
        got.float(), want.float(), atol=1e-5, rtol=1e-4
    ):
        return None
    return (
        "its `_apply_gate` is not act_fn(gate.clamp(max=limit)) * up.clamp(-limit, limit) "
        f"with limit={getattr(experts, 'limit', None)}"
    )


def check_scattermoe_epilogues(model) -> int:
    """Raise if scattermoe would miscompute any experts module. Returns how many were checked."""
    checked = 0
    refused: dict[str, str] = {}
    for module in model.modules():
        if not hasattr(module, "_apply_gate") or not hasattr(module, "gate_up_proj"):
            continue
        checked += 1
        reason = scattermoe_epilogue_mismatch(module)
        if reason is not None:
            refused.setdefault(type(module).__name__, reason)
    if refused:
        details = "; ".join(f"{name}: {reason}" for name, reason in refused.items())
        raise ValueError(
            f"use_scattermoe would compute the wrong expert activation for {details}. "
            "Remove `use_scattermoe` to use the model's own experts implementation."
        )
    return checked
