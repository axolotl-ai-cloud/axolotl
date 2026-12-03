"""Patched recurrent forwards refuse caches that record past states for a rollback."""

import pytest
import torch
from transformers import DynamicCache

from axolotl.monkeypatch.models.recurrent_support import reject_past_recording

qwen3_next = pytest.importorskip("transformers.models.qwen3_next.modeling_qwen3_next")


def _tiny_qwen3_next():
    from transformers import Qwen3NextConfig

    config = Qwen3NextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
    )
    torch.manual_seed(0)
    return config, qwen3_next.Qwen3NextForCausalLM(config).eval()


@pytest.fixture(name="patched_gdn")
def fixture_patched_gdn(monkeypatch):
    from axolotl.monkeypatch.models.qwen3_next import modeling
    from axolotl.monkeypatch.models.qwen3_next.modeling import (
        patch_qwen3_next_gateddelta_layer,
    )

    # rows are unpacked; with position_ids routed in, FLA's Triton conv would run on CPU
    monkeypatch.setattr(modeling, "get_cu_seqlens", lambda position_ids: None)

    unpatch = patch_qwen3_next_gateddelta_layer()
    yield
    unpatch()


def test_recording_cache_is_rejected(patched_gdn):
    config, model = _tiny_qwen3_next()
    prompt = torch.tensor([[1, 5, 7, 9, 11]])
    cache = DynamicCache(config=config)
    with torch.no_grad():
        model(prompt, cache=cache)
        cache.activate_past_recording(recurrent_states_to_keep=2)
        with pytest.raises(ValueError, match="assisted, prompt-lookup or MTP"):
            model(torch.tensor([[20, 21]]), cache=cache)


def test_prefill_leaves_the_cache_uncroppable(patched_gdn):
    from transformers.generation.utils import DeferredStopCheck

    config, model = _tiny_qwen3_next()
    cache = DynamicCache(config=config)
    with torch.no_grad():
        model(torch.tensor([[1, 5, 7, 9, 11]]), cache=cache)

    assert not cache.is_croppable
    assert not DeferredStopCheck.is_supported(
        torch.device("mps"), cache, cache_is_returned=True, is_assistant=False
    )


def test_stock_prefill_keeps_the_cache_croppable():
    config, model = _tiny_qwen3_next()
    cache = DynamicCache(config=config)
    with torch.no_grad():
        model(torch.tensor([[1, 5, 7, 9, 11]]), cache=cache)

    assert cache.is_croppable


def test_plain_cached_decode_still_matches_stock(patched_gdn):
    config, model = _tiny_qwen3_next()
    prompt = torch.tensor([[1, 5, 7, 9, 11]])
    with torch.no_grad():
        reference = model(torch.cat([prompt, torch.tensor([[20]])], 1)).logits[0, -1]
        cache = DynamicCache(config=config)
        model(prompt, cache=cache)
        decoded = model(torch.tensor([[20]]), cache=cache).logits[0, -1]
    torch.testing.assert_close(decoded, reference, atol=1e-4, rtol=1e-4)


def test_helper_ignores_caches_without_recording():
    reject_past_recording(None, 0, "Owner")
    reject_past_recording(object(), 0, "Owner")


def test_kimi_cache_refuses_past_recording():
    from axolotl.model_support.kimi_linear.modeling_kimi import KimiDynamicCache

    with pytest.raises(ValueError, match="Kimi Linear"):
        KimiDynamicCache.activate_past_recording(object(), recurrent_states_to_keep=2)
