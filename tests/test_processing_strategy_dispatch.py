"""Tests that multimodal processing strategies dispatch on model_type.

Architectures that share a processor class with another family (qwen4, qwen4_exp,
qwen4_moe, qwen3_5, qwen3_5_moe and qwen3_vl_moe all use ``Qwen3VLProcessor``) cannot be
told apart by the processor matcher, so the registry has to be consulted by model_type
first.
"""

from types import SimpleNamespace

import pytest

import axolotl.model_support
from axolotl.model_support import get_model_support, resolve_model_support
from axolotl.processing_strategies import (
    Qwen3_5ProcessingStrategy,
    get_processing_strategy,
)


class _SentinelStrategy:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _stub_processor():
    tokenizer = SimpleNamespace(
        chat_template="{{ x }}",
        convert_tokens_to_ids=lambda _tok: 0,
        encode=lambda _text, **_kw: [0],
        pad_token_id=0,
    )
    return SimpleNamespace(tokenizer=tokenizer)


@pytest.mark.parametrize("model_type", ["qwen4", "qwen4_exp", "qwen4_moe"])
def test_qwen4_descriptors_declare_a_processing_strategy(model_type):
    """The descriptor's provider must be reachable, not dead configuration."""
    resolved = resolve_model_support(get_model_support(model_type))
    provider = resolved.strategies.processing_strategy_cls
    assert provider is not None
    assert provider() is Qwen3_5ProcessingStrategy


def test_model_type_is_preferred_over_chat_template(monkeypatch):
    seen = []

    def fake_get_model_support(key):
        seen.append(key)
        if key == "fake_arch":
            return SimpleNamespace(
                strategies=SimpleNamespace(
                    processing_strategy_cls=lambda: _SentinelStrategy
                )
            )
        return None

    monkeypatch.setattr(
        axolotl.model_support, "get_model_support", fake_get_model_support
    )
    monkeypatch.setattr(
        axolotl.model_support, "get_model_support_for_processor", lambda _p: None
    )
    monkeypatch.setattr(axolotl.model_support, "resolve_model_support", lambda s: s)

    strategy = get_processing_strategy(
        _stub_processor(), None, "tokenizer_default", model_type="fake_arch"
    )
    assert isinstance(strategy, _SentinelStrategy)
    assert seen[0] == "fake_arch", "model_type must be consulted before chat_template"


def test_absent_model_type_falls_back_to_chat_template(monkeypatch):
    def fake_get_model_support(key):
        if key == "some_template":
            return SimpleNamespace(
                strategies=SimpleNamespace(
                    processing_strategy_cls=lambda: _SentinelStrategy
                )
            )
        return None

    monkeypatch.setattr(
        axolotl.model_support, "get_model_support", fake_get_model_support
    )
    monkeypatch.setattr(
        axolotl.model_support, "get_model_support_for_processor", lambda _p: None
    )
    monkeypatch.setattr(axolotl.model_support, "resolve_model_support", lambda s: s)

    strategy = get_processing_strategy(
        _stub_processor(), None, "some_template", model_type=None
    )
    assert isinstance(strategy, _SentinelStrategy)


def test_no_registry_key_collides_with_a_chat_template_name():
    """model_type and chat_template_type share one registry, so a key registered under a
    chat_template name would silently change which strategy every other model resolves to.
    """
    from axolotl.model_support import registry
    from axolotl.utils.schemas.enums import ChatTemplate

    registry._ensure_builtins()  # pylint: disable=protected-access
    collisions = set(registry._REGISTRY) & {  # pylint: disable=protected-access
        template.value for template in ChatTemplate
    }
    assert not collisions


def test_qwen3_5_moe_dispatches_on_model_type_not_chat_template():
    strategy = get_processing_strategy(
        _stub_processor(), None, "tokenizer_default", model_type="qwen3_5_moe"
    )
    assert type(strategy) is Qwen3_5ProcessingStrategy
