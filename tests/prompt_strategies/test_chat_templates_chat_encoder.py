"""Tokenizers shipping their own chat encoder (Qwen4) supply ids and labels directly."""

import sys
import types

import pytest

from axolotl.prompt_strategies.chat_template import (
    ChatEncoderStrategy,
    get_chat_encoder,
    load,
)
from axolotl.utils.dict import DictDefault

_MODULE = "fake_remote_tokenization_qwen4"


class _FakeQwen4ChatEncoder:
    calls: list = []

    def __init__(self, tokenizer):
        self.tok = tokenizer

    def render_tokens_and_labels(self, messages, tools=None, **kwargs):
        self.calls.append((messages, tools, kwargs))
        return [1, 2, 3], [-100, 2, 3]


class _FakeQwen4Tokenizer:
    eos_token = "<|im_end|>"
    chat_template = None

    def tokenize_segment(self, text, *, allow_special=False):
        return [ord(c) for c in text]


@pytest.fixture(name="tokenizer")
def fixture_tokenizer(monkeypatch):
    module = types.ModuleType(_MODULE)
    module.Qwen4ChatEncoder = _FakeQwen4ChatEncoder
    monkeypatch.setitem(sys.modules, _MODULE, module)
    monkeypatch.setattr(_FakeQwen4Tokenizer, "__module__", _MODULE)
    _FakeQwen4ChatEncoder.calls = []
    return _FakeQwen4Tokenizer()


def _cfg(**kwargs):
    return DictDefault({"sequence_len": 512, "train_on_inputs": False, **kwargs})


def test_get_chat_encoder(tokenizer):
    assert isinstance(get_chat_encoder(tokenizer), _FakeQwen4ChatEncoder)
    assert get_chat_encoder(object()) is None


def test_encoder_supplies_ids_and_labels(tokenizer):
    strategy = load(
        tokenizer,
        _cfg(chat_template_kwargs={"reasoning_effort": "low"}),
        {
            "field_messages": "conversation",
            "message_property_mappings": {"role": "from", "content": "value"},
        },
    )
    assert isinstance(strategy, ChatEncoderStrategy)

    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    out = strategy.tokenize_prompt(
        {
            "conversation": [
                {"from": "human", "value": "Hi"},
                {
                    "from": "gpt",
                    "value": "",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "f", "arguments": "{}"}}
                    ],
                },
                {"from": "tool", "value": "ok", "tool_call_id": "c1"},
            ],
            "tools": tools,
        }
    )

    assert out == {
        "input_ids": [1, 2, 3],
        "attention_mask": [1, 1, 1],
        "labels": [-100, 2, 3],
    }
    messages, passed_tools, kwargs = _FakeQwen4ChatEncoder.calls[0]
    assert messages[0] == {"role": "user", "content": "Hi"}
    assert messages[1]["role"] == "assistant"
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {}
    assert messages[2]["tool_call_id"] == "c1"
    assert passed_tools == tools
    assert kwargs == {"reasoning_effort": "low"}


def test_reasoning_field_reaches_encoder(tokenizer):
    strategy = load(tokenizer, _cfg(), {"field_thinking": "thought"})
    strategy.tokenize_prompt(
        {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello", "thought": "greet"},
            ]
        }
    )
    messages, _, _ = _FakeQwen4ChatEncoder.calls[0]
    assert messages[1]["reasoning_content"] == "greet"


@pytest.mark.parametrize(
    ("ds_cfg", "key"),
    [
        ({"message_property_mappings": {"role": "from", "content": "value"}}, None),
        ({"template_thinking_key": "thinking"}, "thinking"),
    ],
)
def test_reasoning_reaches_encoder_under_custom_keys(tokenizer, ds_cfg, key):
    """Mapped or renamed reasoning still reaches the encoder as ``reasoning_content``."""
    strategy = load(tokenizer, _cfg(), ds_cfg)
    if key is None:
        turns = [
            {"from": "user", "value": "Hi"},
            {"from": "assistant", "value": "Hello", "reasoning_content": "greet"},
        ]
    else:
        turns = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello", key: "greet"},
        ]
    strategy.tokenize_prompt({"messages": turns})
    messages, _, _ = _FakeQwen4ChatEncoder.calls[0]
    assert messages[1]["reasoning_content"] == "greet"


def test_kd_loader_refuses_a_chat_encoder(tokenizer):
    from axolotl.integrations.kd.chat_template import load as kd_load

    with pytest.raises(ValueError, match="Qwen4ChatEncoder"):
        kd_load(tokenizer, _cfg(kd_temperature=1.0), {"path": "x", "type": "x"})


def test_warns_on_settings_the_encoder_decides(tokenizer, monkeypatch):
    from axolotl.prompt_strategies import chat_template

    warnings = []
    monkeypatch.setattr(
        chat_template.LOG, "warning", lambda msg, *a, **k: warnings.append(msg)
    )
    load(
        tokenizer,
        _cfg(chat_template="chatml", chat_template_kwargs={"foo": 1}),
        {"roles_to_train": ["assistant", "user"], "train_on_eos": "all"},
    )
    assert any("Ignoring chat_template" in msg for msg in warnings)
    ignored = next(msg for msg in warnings if "decides which tokens" in msg)
    for name in ("roles_to_train", "train_on_eos", "chat_template_kwargs.foo"):
        assert name in ignored
    assert "train_on_inputs" not in ignored

    warnings.clear()
    load(tokenizer, _cfg(), {"chat_template": "tokenizer_default"})
    assert not warnings
