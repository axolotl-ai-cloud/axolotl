# SPDX-License-Identifier: Apache-2.0
# Copyright (c) Axolotl AI
# Licensed under the Apache License, Version 2.0

"""The DeepSeek-V4 RoPE kernel entry point honours ``unsqueeze_dim``: transformers calls
``apply_rotary_pos_emb`` on [B, H, S, D] (``unsqueeze_dim=1``) and on [B, S, H, D]
(``unsqueeze_dim=2``: the indexer query and the attention output's inverse rotation). The
Triton launch is replaced by a torch reference of its [B, H, S, D] contract so this runs on CPU."""

import pytest
import torch

pytest.importorskip("triton")
mod = pytest.importorskip("transformers.models.deepseek_v4.modeling_deepseek_v4")

from transformers import AutoModelForCausalLM, DeepseekV4Config  # noqa: E402

from axolotl.integrations.kernels.libs.dsv4 import (  # noqa: E402
    patch as dsv4_patch,
    rope as dsv4_rope,
)


def _reference_launch(x, cos, sin):
    """Interleaved partial RoPE on x [B, H, S, D] with half-width cos/sin [B, S, Rh]."""
    rope_dim = 2 * cos.shape[-1]
    x_pass, x_rot = x.split([x.shape[-1] - rope_dim, rope_dim], dim=-1)
    even, odd = x_rot[..., 0::2].float(), x_rot[..., 1::2].float()
    c, s = cos[:, None].float(), sin[:, None].float()
    rotated = torch.stack((even * c - odd * s, odd * c + even * s), dim=-1).flatten(-2)
    return torch.cat((x_pass, rotated.to(x.dtype)), dim=-1)


@pytest.fixture
def torch_launch(monkeypatch):
    monkeypatch.setattr(dsv4_rope, "_launch", _reference_launch)


def _tables(batch, seq, rope_dim):
    half = torch.randn(batch, seq, rope_dim // 2)
    return half.cos().repeat_interleave(2, -1), half.sin().repeat_interleave(2, -1)


@pytest.mark.parametrize("unsqueeze_dim", [1, 2])
def test_rope_matches_reference_layout(torch_launch, unsqueeze_dim):
    torch.manual_seed(0)
    batch, heads, seq, dim = 2, 3, 5, 24
    shape = (batch, heads, seq, dim) if unsqueeze_dim == 1 else (batch, seq, heads, dim)
    x = torch.randn(shape)
    cos, sin = _tables(batch, seq, 8)

    expected = mod.apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
    actual = dsv4_patch._rope(x, cos, sin, unsqueeze_dim=unsqueeze_dim)

    torch.testing.assert_close(actual, expected)


def test_rope_rejects_other_unsqueeze_dim(torch_launch):
    x = torch.randn(2, 3, 5, 24)
    cos, sin = _tables(2, 5, 8)
    with pytest.raises(ValueError, match="unsqueeze_dim"):
        dsv4_patch._rope(x, cos, sin, unsqueeze_dim=0)


def test_patched_rope_keeps_model_logits(torch_launch, monkeypatch):
    torch.manual_seed(0)
    cfg = DeepseekV4Config(
        vocab_size=64,
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        q_lora_rank=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        o_groups=2,
        o_lora_rank=32,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=4,
        num_nextn_predict_layers=0,
    )
    model = AutoModelForCausalLM.from_config(cfg).eval()
    input_ids = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        expected = model(input_ids=input_ids).logits
        monkeypatch.setattr(mod, "apply_rotary_pos_emb", dsv4_patch._rope)
        actual = model(input_ids=input_ids).logits

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
