"""Native recurrent CP preflight and instance-local forward bindings."""

import builtins
from functools import wraps
from types import SimpleNamespace

import pytest

recurrent = pytest.importorskip("ringmaster.recurrent")


def test_missing_fla_fails_before_cp_setup(monkeypatch):
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name.startswith("fla."):
            raise ImportError("missing native kernels")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    mixer = SimpleNamespace(chunk_gated_delta_rule=lambda: None)
    model = SimpleNamespace(modules=lambda: [mixer])
    with pytest.raises(ValueError, match="importable FLA CP kernels"):
        recurrent.validate_recurrent([model], 4)
    assert not hasattr(mixer, "_cp_instance_wrapped")


def test_unknown_gated_delta_forward_fails_before_mutation(monkeypatch):
    class UnknownGatedDelta:
        def forward(self, x):
            return x

    mixer = UnknownGatedDelta()
    monkeypatch.setattr(recurrent, "require_fla_cp", lambda: None)
    with pytest.raises(ValueError, match="Unsupported gated-delta forward"):
        recurrent.validate_recurrent([SimpleNamespace(modules=lambda: [mixer])], 4)
    assert vars(mixer) == {}


def _kernel(value):
    return value + 1


def test_rebinding_preserves_decorators_and_original_globals():
    events = []

    def decorator(function):
        @wraps(function)
        def wrapper(value):
            events.append(value)
            return function(value)

        return wrapper

    @decorator
    def forward(value):
        return _kernel(value)

    cloned = recurrent._rebind_globals(forward, {"_kernel": lambda value: value * 2})
    assert cloned(3) == 6
    assert forward(3) == 4
    assert events == [3, 3]


@pytest.mark.parametrize("fused", [False, True])
def test_nemotron_guard_preserves_kernel_detection(monkeypatch, fused):
    from ringmaster.mamba import _uses_fused_norm

    from axolotl.monkeypatch.models.nemotron_h import modeling

    def kernel(*args, **kwargs):
        return "called"

    kernel.__name__ = (
        "mamba_split_conv1d_scan_combined"
        if fused
        else "mamba2_split_conv1d_scan_combined"
    )
    kernel.__module__ = (
        "mamba_ssm.ops.triton.ssd_combined"
        if fused
        else "transformers.models.nemotron_h.modeling_nemotron_h"
    )
    mod = SimpleNamespace(mamba2_split_conv1d_scan_combined=kernel)
    modeling.guard_nemotron_h_fused_scan(mod)
    assert _uses_fused_norm(mod.mamba2_split_conv1d_scan_combined) is fused
    monkeypatch.setattr(modeling, "is_cp_active", lambda: False)
    assert mod.mamba2_split_conv1d_scan_combined() == "called"
    monkeypatch.setattr(modeling, "is_cp_active", lambda: True)
    assert mod.mamba2_split_conv1d_scan_combined() is None


def test_stock_qwen3_5_gated_delta_reaches_cp_kernels(monkeypatch):
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    config = Qwen3_5TextConfig(
        hidden_size=64,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
    )
    mixer = Qwen3_5GatedDeltaNet(config, 0)
    calls = []

    def chunk(q, k, v, g, beta, **kwargs):
        calls.append("chunk")
        return q.new_zeros(*q.shape[:3], v.shape[-1]), None

    def conv(x, weight, bias=None, activation=None, **kwargs):
        calls.append("conv")
        return x, None

    monkeypatch.setattr(
        recurrent,
        "require_fla_cp",
        lambda: (lambda cu, **kwargs: SimpleNamespace(), chunk, conv),
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    assert recurrent.validate_recurrent([mixer], 2) == [mixer]
    restore = recurrent.wire_gated_delta([mixer], object())
    try:
        mixer(torch.randn(1, 8, 64))
    finally:
        restore()
    assert calls == ["conv", "chunk"]
