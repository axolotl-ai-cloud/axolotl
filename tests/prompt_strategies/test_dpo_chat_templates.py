"""
tests for chat_template prompt strategy
"""

import json
import unittest
from copy import deepcopy

import pytest
from datasets import Dataset
from transformers import AutoTokenizer

from axolotl.prompt_strategies.dpo.chat_template import argilla_chat, default
from axolotl.utils.chat_templates import get_chat_template
from axolotl.utils.dict import DictDefault
from axolotl.utils.schemas.datasets import DPODataset

from tests.hf_offline_utils import enable_hf_offline


@pytest.fixture(name="assistant_dataset")
def fixture_assistant_dataset():
    return Dataset.from_list(
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "hello",
                    },
                    {
                        "role": "assistant",
                        "content": "hello",
                    },
                    {
                        "role": "user",
                        "content": "goodbye",
                    },
                ],
                "chosen": {
                    "role": "assistant",
                    "content": "goodbye",
                },
                "rejected": {
                    "role": "assistant",
                    "content": "party on",
                },
            }
        ]
    )


@pytest.fixture(name="custom_assistant_dataset")
def fixture_custom_assistant_dataset():
    return Dataset.from_list(
        [
            {
                "conversation": [
                    {
                        "speaker": "human",
                        "text": "hello",
                    },
                    {
                        "speaker": "agent",
                        "text": "hello",
                    },
                    {
                        "speaker": "human",
                        "text": "goodbye",
                    },
                ],
                "better": {
                    "speaker": "agent",
                    "text": "goodbye",
                },
                "worse": {
                    "speaker": "agent",
                    "text": "party on",
                },
            }
        ]
    )


@pytest.fixture(name="argilla_chat_dataset")
def fixture_argilla_chat_dataset():
    return Dataset.from_list(
        [
            {
                "chosen": [
                    {
                        "role": "user",
                        "content": "hello",
                    },
                    {
                        "role": "assistant",
                        "content": "goodbye",
                    },
                ],
                "rejected": [
                    {
                        "role": "user",
                        "content": "hello",
                    },
                    {
                        "role": "assistant",
                        "content": "party on",
                    },
                ],
            }
        ]
    )


@pytest.fixture(name="phi3_tokenizer")
@enable_hf_offline
def fixture_phi3_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")

    return tokenizer


@pytest.fixture(name="gemma_tokenizer")
@enable_hf_offline
def fixture_gemma_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("unsloth/gemma-2b-it", revision="703fb4a")

    return tokenizer


class TestAssistantDPOChatTemplateLlama3:
    """
    Test class for assistant style datasets with llama-3 prompts using the chat_template strategy.
    """

    def test_llama3_defaults(self, llama3_tokenizer, assistant_dataset):
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "llama3",
                    "datasets": [
                        {
                            "type": "chat_template",
                        }
                    ],
                }
            )
        )
        result = transform_fn(assistant_dataset[0], tokenizer=llama3_tokenizer)
        assert result["prompt"] == (
            "<|begin_of_text|>"
            + "<|start_header_id|>user<|end_header_id|>\n\nhello<|eot_id|>"
            + "<|start_header_id|>assistant<|end_header_id|>\n\nhello<|eot_id|>"
            + "<|start_header_id|>user<|end_header_id|>\n\ngoodbye<|eot_id|>"
            + "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        assert result["chosen"] == "goodbye<|eot_id|>"
        assert result["rejected"] == "party on<|eot_id|>"

    def test_llama3_configured(self, llama3_tokenizer, custom_assistant_dataset):
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "llama3",
                    "datasets": [
                        {
                            "type": "chat_template",
                            "field_messages": "conversation",
                            "field_chosen": "better",
                            "field_rejected": "worse",
                            "message_field_role": "speaker",
                            "message_field_content": "text",
                            "roles": {
                                "user": ["human"],
                                "assistant": ["agent"],
                                "system": ["sys"],
                            },
                        }
                    ],
                }
            )
        )
        result = transform_fn(custom_assistant_dataset[0], tokenizer=llama3_tokenizer)
        assert result["prompt"] == (
            "<|begin_of_text|>"
            + "<|start_header_id|>user<|end_header_id|>\n\nhello<|eot_id|>"
            + "<|start_header_id|>assistant<|end_header_id|>\n\nhello<|eot_id|>"
            + "<|start_header_id|>user<|end_header_id|>\n\ngoodbye<|eot_id|>"
            + "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        assert result["chosen"] == "goodbye<|eot_id|>"
        assert result["rejected"] == "party on<|eot_id|>"


class TestAssistantDPOChatTemplatePhi3:
    """
    Test class for assistant style datasets with phi-3 prompts using the tokenizer's chat_template strategy.
    """

    @pytest.mark.xfail(reason="likely upstream issue from v5.4.0")
    def test_phi3_defaults(self, phi3_tokenizer, assistant_dataset):
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "tokenizer_default",
                    "datasets": [
                        {
                            "type": "chat_template",
                        }
                    ],
                }
            )
        )
        result = transform_fn(assistant_dataset[0], tokenizer=phi3_tokenizer)
        assert result["prompt"] == (
            "<|user|>\nhello<|end|>\n"
            + "<|assistant|>\nhello<|end|>\n"
            + "<|user|>\ngoodbye<|end|>\n"
            + "<|assistant|>\n"
        )
        assert result["chosen"] == "goodbye<|end|>\n<|endoftext|>"
        assert result["rejected"] == "party on<|end|>\n<|endoftext|>"


class TestAssistantDPOChatTemplateGemma:
    """
    Test class for assistant style datasets with gemma prompts using the tokenizer's chat_template strategy.
    """

    def test_gemma_defaults(self, gemma_tokenizer, assistant_dataset):
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "tokenizer_default",
                    "datasets": [
                        {
                            "type": "chat_template",
                        }
                    ],
                }
            )
        )
        result = transform_fn(assistant_dataset[0], tokenizer=gemma_tokenizer)
        assert result["prompt"] == (
            "<bos><start_of_turn>user\nhello<end_of_turn>\n"
            + "<start_of_turn>model\nhello<end_of_turn>\n"
            + "<start_of_turn>user\ngoodbye<end_of_turn>\n"
            + "<start_of_turn>model\n"
        )
        assert result["chosen"] == "goodbye<end_of_turn>"
        assert result["rejected"] == "party on<end_of_turn>"


class TestArgillaChatDPOChatTemplate:
    """
    Test class for argilla_chat style datasets (chosen/rejected contain full conversations).
    """

    def test_llama3_argilla_chat(self, llama3_tokenizer, argilla_chat_dataset):
        transform_fn, _ = argilla_chat(
            DictDefault(
                {
                    "chat_template": "llama3",
                    "datasets": [
                        {
                            "type": "chat_template.argilla_chat",
                        }
                    ],
                }
            )
        )
        result = transform_fn(argilla_chat_dataset[0], tokenizer=llama3_tokenizer)
        assert result["prompt"] == (
            "<|begin_of_text|>"
            + "<|start_header_id|>user<|end_header_id|>\n\nhello<|eot_id|>"
            + "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        assert result["chosen"] == "goodbye<|eot_id|>"
        assert result["rejected"] == "party on<|eot_id|>"

    @pytest.mark.xfail(reason="likely upstream issue from v5.4.0")
    def test_phi3_argilla_chat(self, phi3_tokenizer, argilla_chat_dataset):
        transform_fn, _ = argilla_chat(
            DictDefault(
                {
                    "chat_template": "tokenizer_default",
                    "datasets": [
                        {
                            "type": "chat_template.argilla_chat",
                        }
                    ],
                }
            )
        )
        result = transform_fn(argilla_chat_dataset[0], tokenizer=phi3_tokenizer)
        assert result["prompt"] == "<|user|>\nhello<|end|>\n" + "<|assistant|>\n"
        assert result["chosen"] == "goodbye<|end|>\n<|endoftext|>"
        assert result["rejected"] == "party on<|end|>\n<|endoftext|>"


class TestDPOChatTemplateToolRole:
    """
    Test that DPO chat template strategy handles tool role messages without KeyError.
    Regression test for https://github.com/axolotl-ai-cloud/axolotl/issues/3217
    """

    def test_tool_role_default_no_key_error(self, llama3_tokenizer):
        """Messages list with a 'tool' role should not raise KeyError."""
        dataset = Dataset.from_list(
            [
                {
                    "messages": [
                        {"role": "user", "content": "What is the weather?"},
                        {
                            "role": "assistant",
                            "content": "Let me check.",
                        },
                        {
                            "role": "tool",
                            "content": "22°C, sunny.",
                        },
                    ],
                    "chosen": {
                        "role": "assistant",
                        "content": "It is 22°C and sunny.",
                    },
                    "rejected": {
                        "role": "assistant",
                        "content": "I don't know.",
                    },
                }
            ]
        )
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "llama3",
                    "datasets": [{"type": "chat_template"}],
                }
            )
        )
        # Should not raise KeyError: 'tool'
        result = transform_fn(dataset[0], tokenizer=llama3_tokenizer)
        assert "prompt" in result
        assert "chosen" in result
        assert "rejected" in result

    def test_tool_role_custom_mapping_preserved(self, llama3_tokenizer):
        """A user-supplied roles mapping that overrides 'tool' is still respected."""
        dataset = Dataset.from_list(
            [
                {
                    "messages": [
                        {"role": "user", "content": "hello"},
                        {"role": "tool_result", "content": "42"},
                    ],
                    "chosen": {"role": "assistant", "content": "The answer is 42."},
                    "rejected": {"role": "assistant", "content": "Unknown."},
                }
            ]
        )
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "llama3",
                    "datasets": [
                        {
                            "type": "chat_template",
                            "roles": {
                                "user": ["user"],
                                "assistant": ["assistant"],
                                "system": ["system"],
                                "tool": ["tool_result"],
                            },
                        }
                    ],
                }
            )
        )
        result = transform_fn(dataset[0], tokenizer=llama3_tokenizer)
        assert "prompt" in result

    def test_null_mapped_property_is_dropped(self, llama3_tokenizer):
        """Struct unification fills absent mapped properties with None."""
        tool_calls = [
            {"type": "function", "function": {"name": "f", "arguments": "{}"}}
        ]
        dataset = Dataset.from_list(
            [
                {
                    "messages": [
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "", "tool_calls": tool_calls},
                        {"role": "tool", "content": "42"},
                        {"role": "user", "content": "and?"},
                    ],
                    "chosen": {"role": "assistant", "content": "The answer is 42."},
                    "rejected": {"role": "assistant", "content": "Unknown."},
                }
            ]
        )
        assert dataset[0]["messages"][0]["tool_calls"] is None
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "llama4",
                    "datasets": [
                        {
                            "type": "chat_template",
                            "message_property_mappings": {
                                "role": "role",
                                "content": "content",
                                "tool_calls": "tool_calls",
                            },
                        }
                    ],
                }
            )
        )
        result = transform_fn(dataset[0], tokenizer=llama3_tokenizer)
        assert "and?" in result["prompt"]
        assert '"name": "f"' in result["prompt"]


WEATHER_TOOLS = json.dumps(
    [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city.",
                "parameters": json.dumps(
                    {"type": "object", "properties": {"city": {"type": "string"}}}
                ),
            },
        }
    ]
)
WEATHER_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
}
RENDERED_WEATHER_CALL = (
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
)


class TestDPOChatTemplateToolCalling:
    """Unmapped message keys the template reads, tools and chat_template_kwargs reach the render."""

    def test_default_renders_tools_and_tool_calls(self, qwen3_tokenizer):
        sample = {
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [deepcopy(WEATHER_CALL)],
                },
                {"role": "tool", "content": "18C"},
            ],
            "chosen": {"role": "assistant", "content": "It's 18C."},
            "rejected": {"role": "assistant", "content": "No idea."},
            "tools": WEATHER_TOOLS,
        }
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "qwen3",
                    "chat_template_kwargs": {"enable_thinking": False},
                    "datasets": [{"type": "chat_template"}],
                }
            )
        )
        result = transform_fn(sample, tokenizer=qwen3_tokenizer)

        assert (
            '{"type": "function", "function": {"name": "get_weather"'
            in (result["prompt"])
        )
        assert RENDERED_WEATHER_CALL in result["prompt"]
        assert result["prompt"].endswith("<think>\n\n</think>\n\n")
        assert result["chosen"] == "It's 18C.<|im_end|>"

    def test_argilla_chat_keeps_tool_calls(self, qwen3_tokenizer):
        history = [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [deepcopy(WEATHER_CALL)],
            },
            {"role": "tool", "content": "18C"},
        ]
        sample = {
            "chosen": history + [{"role": "assistant", "content": "It's 18C."}],
            "rejected": history + [{"role": "assistant", "content": "No idea."}],
            "tools": WEATHER_TOOLS,
        }
        transform_fn, _ = argilla_chat(
            DictDefault(
                {"chat_template": "qwen3", "datasets": [{"type": "chat_template"}]}
            )
        )
        result = transform_fn(sample, tokenizer=qwen3_tokenizer)

        assert (
            '{"type": "function", "function": {"name": "get_weather"'
            in (result["prompt"])
        )
        assert RENDERED_WEATHER_CALL in result["prompt"]


class TestDPOChatTemplateReasoning:
    """prompt + chosen reproduces the template's render when its generation prompt opens a think block."""

    def test_default_keeps_chosen_reasoning(self, qwen3_tokenizer):
        sample = {
            "messages": [{"role": "user", "content": "2+2?"}],
            "chosen": {
                "role": "assistant",
                "content": "4",
                "reasoning_content": "Add them.",
            },
            "rejected": {"role": "assistant", "content": "5"},
        }
        transform_fn, _ = default(
            DictDefault(
                {"chat_template": "qwen3", "datasets": [{"type": "chat_template"}]}
            )
        )
        result = transform_fn(sample, tokenizer=qwen3_tokenizer)

        rendered = qwen3_tokenizer.apply_chat_template(
            sample["messages"] + [sample["chosen"]],
            chat_template=get_chat_template("qwen3"),
            tokenize=False,
        )
        assert result["prompt"].endswith("<|im_start|>assistant\n<think>\n")
        assert result["prompt"] + result["chosen"] == rendered.rstrip()
        assert "Add them." in result["chosen"]

    def test_default_keeps_shared_reply_prefix_in_completions(self, llama3_tokenizer):
        sample = {
            "messages": [{"role": "user", "content": "2+2?"}],
            "chosen": {"role": "assistant", "content": "The answer is 4"},
            "rejected": {"role": "assistant", "content": "The answer is 5"},
        }
        transform_fn, _ = default(
            DictDefault(
                {"chat_template": "llama3", "datasets": [{"type": "chat_template"}]}
            )
        )
        result = transform_fn(sample, tokenizer=llama3_tokenizer)

        assert result["prompt"].endswith(
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        assert result["chosen"] == "The answer is 4<|eot_id|>"
        assert result["rejected"] == "The answer is 5<|eot_id|>"

    def test_default_keeps_system_prompt_on_last_turn_templates(self, qwen3_tokenizer):
        """Mistral v0.3 renders the system prompt only while the user turn is last."""
        sample = {
            "messages": [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "hi"},
            ],
            "chosen": {"role": "assistant", "content": "Yes"},
            "rejected": {"role": "assistant", "content": "No"},
        }
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "mistral_v2v3",
                    "datasets": [{"type": "chat_template"}],
                }
            )
        )
        result = transform_fn(sample, tokenizer=qwen3_tokenizer)

        assert result["prompt"].endswith("[INST] Be terse.\n\nhi[/INST]")
        assert result["chosen"] == " Yes" + qwen3_tokenizer.eos_token

    @pytest.mark.parametrize(
        "chosen, expected",
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "f"}}],
                },
                "<call>f</call></assistant>",
            ),
            (
                {"role": "assistant", "content": "4", "reasoning_content": "Add."},
                "<think>Add.</think>4</assistant>",
            ),
        ],
        ids=["tool_call_only", "reasoning"],
    )
    def test_default_locates_reply_when_user_turn_closes_only_when_last(
        self, qwen3_tokenizer, chosen, expected
    ):
        template = (
            "{% for message in messages %}{% if message.role == 'user' %}"
            "<user>{{ message.content }}{% if loop.last %}</user>{% endif %}"
            "{% else %}<assistant>{% if message.reasoning_content %}"
            "<think>{{ message.reasoning_content }}</think>{% endif %}"
            "{{ message.content }}{% for call in message.tool_calls or [] %}"
            "<call>{{ call.function.name }}</call>{% endfor %}</assistant>{% endif %}"
            "{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
        )
        transform_fn, _ = default(
            DictDefault(
                {
                    "chat_template": "jinja",
                    "chat_template_jinja": template,
                    "datasets": [{"type": "chat_template"}],
                }
            )
        )
        sample = {
            "messages": [{"role": "user", "content": "2+2?"}],
            "chosen": chosen,
            "rejected": {"role": "assistant", "content": "5"},
        }
        result = transform_fn(sample, tokenizer=qwen3_tokenizer)

        assert result["prompt"] == "<user>2+2?</user><assistant>"
        assert result["chosen"] == expected


class TestDPODatasetSchema:
    """Chat template fields survive the DPO dataset schema."""

    def test_dpo_dataset_schema_keeps_chat_template_fields(self):
        fields = {
            "field_tools": "functions",
            "message_property_mappings": {"role": "from", "content": "value"},
            "roles": {"user": ["human"], "assistant": ["gpt"]},
        }
        ds = DPODataset(path="x", type="chat_template.default", **fields)

        assert ds.model_dump(include=set(fields)) == fields


class TestDPOChatTemplateRoles:
    """Roles outside the role map fail loudly instead of rendering a broken turn."""

    @pytest.mark.parametrize(
        "message",
        [{"role": "human", "content": "hi"}, {"content": "hi"}],
        ids=["unmapped_role", "missing_role"],
    )
    def test_default_rejects_unknown_roles(self, qwen3_tokenizer, message):
        transform_fn, _ = default(
            DictDefault(
                {"chat_template": "qwen3", "datasets": [{"type": "chat_template"}]}
            )
        )
        sample = {
            "messages": [message],
            "chosen": {"role": "assistant", "content": "Yes"},
            "rejected": {"role": "assistant", "content": "No"},
        }
        with pytest.raises(ValueError, match="roles"):
            transform_fn(sample, tokenizer=qwen3_tokenizer)


class TestDPOChatTemplateVision:
    """Vision samples stay conversational so TRL renders them with the processor."""

    def test_default_keeps_messages_for_image_datasets(self, llama3_tokenizer):
        sample = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "What is this?"},
                    ],
                }
            ],
            "chosen": {"role": "assistant", "content": "A cat."},
            "rejected": {"role": "assistant", "content": "A dog."},
            "images": ["cat.png"],
        }
        transform_fn, map_kwargs = default(
            DictDefault(
                {
                    "chat_template": "llama3",
                    "datasets": [{"type": "chat_template"}],
                }
            )
        )

        result = transform_fn(sample, tokenizer=llama3_tokenizer)

        assert result == {
            "prompt": sample["messages"],
            "chosen": [sample["chosen"]],
            "rejected": [sample["rejected"]],
        }
        assert "images" not in map_kwargs["remove_columns"]

    def test_default_keeps_tool_arguments_as_json_for_image_datasets(
        self, qwen3_tokenizer
    ):
        call = {"type": "function", "function": {"name": "f", "arguments": '{"a":1}'}}
        sample = {
            "messages": [
                {"role": "user", "content": [{"type": "image"}]},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "content": "ok"},
            ],
            "chosen": {"role": "assistant", "content": "A cat."},
            "rejected": {"role": "assistant", "content": "A dog."},
            "images": ["cat.png"],
        }
        transform_fn, _ = default(
            DictDefault(
                {"chat_template": "qwen3", "datasets": [{"type": "chat_template"}]}
            )
        )

        result = transform_fn(sample, tokenizer=qwen3_tokenizer)

        arguments = result["prompt"][1]["tool_calls"][0]["function"]["arguments"]
        assert json.loads(arguments) == {"a": 1}


if __name__ == "__main__":
    unittest.main()
