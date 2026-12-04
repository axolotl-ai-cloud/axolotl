"""Falcon-H1 sample packing: seq_idx reaches every Mamba2 kernel call."""

import pytest
import torch

falcon_h1 = pytest.importorskip("transformers.models.falcon_h1.modeling_falcon_h1")

KERNELS = (
    "causal_conv1d_fn",
    "mamba2_chunk_scan",
    "mamba2_split_conv1d_scan_combined",
)


@pytest.fixture(name="patched")
def fixture_patched(monkeypatch):
    from axolotl.monkeypatch.models.falcon_h1.modeling import (
        patch_falcon_h1_modeling_packing,
    )

    seen = {}

    def recorder(name, original):
        def record(*args, **kwargs):
            seen.setdefault(name, []).append(kwargs.pop("seq_idx", None))
            # the torch fallbacks cannot reset state at a boundary; only the
            # threading is under test
            return original(*args, **kwargs)

        return record

    monkeypatch.setattr(
        falcon_h1.FalconH1Model, "forward", falcon_h1.FalconH1Model.forward
    )
    monkeypatch.setattr(falcon_h1, "_axolotl_fused_scan_guard", False, raising=False)
    for name in KERNELS:
        monkeypatch.setattr(falcon_h1, name, recorder(name, getattr(falcon_h1, name)))
    patch_falcon_h1_modeling_packing()
    return seen


def _tiny_model():
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(
        "falcon_h1",
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        mamba_n_heads=4,
        mamba_d_head=16,
        mamba_n_groups=1,
        mamba_d_state=8,
        mamba_chunk_size=8,
        mamba_d_ssm=64,
        head_dim=16,
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config).float()


@pytest.mark.parametrize("training", [True, False])
def test_packed_rows_thread_seq_idx_into_every_kernel(patched, training):
    model = _tiny_model().train(training)
    ids = torch.randint(0, 64, (1, 12))
    position_ids = torch.cat([torch.arange(5), torch.arange(7)])[None]

    with torch.no_grad():
        model(input_ids=ids, position_ids=position_ids, use_cache=False)

    expected = torch.tensor([[0] * 5 + [1] * 7], dtype=torch.int32)
    calls = [seq_idx for name in KERNELS for seq_idx in patched.get(name, [])]
    assert calls, "no Mamba2 kernel was called"
    for seq_idx in calls:
        torch.testing.assert_close(seq_idx.to(torch.int32), expected)


def test_fused_kernel_is_guarded(patched):
    assert falcon_h1._axolotl_fused_scan_guard is True
