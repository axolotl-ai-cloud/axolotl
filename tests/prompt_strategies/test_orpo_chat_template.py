"""ORPO chat_template strategies render like the DPO ones."""

from axolotl.prompt_strategies.orpo import load
from axolotl.utils.chat_templates import get_chat_template
from axolotl.utils.dict import DictDefault


def test_orpo_chat_template_type_renders_tool_calls_and_reasoning(qwen3_tokenizer):
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
    }
    sample = {
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": "18C"},
        ],
        "chosen": {
            "role": "assistant",
            "content": "It's 18C.",
            "reasoning_content": "The tool says 18C.",
        },
        "rejected": {"role": "assistant", "content": "No idea."},
    }
    transform_fn, _ = load(
        "chat_template",
        DictDefault(
            {"chat_template": "qwen3", "datasets": [{"type": "chat_template"}]}
        ),
        dataset_idx=0,
    )
    result = transform_fn(sample, tokenizer=qwen3_tokenizer)

    decoded_call = {
        **call,
        "function": {**call["function"], "arguments": {"city": "Paris"}},
    }
    rendered = qwen3_tokenizer.apply_chat_template(
        sample["messages"][:1]
        + [{**sample["messages"][1], "tool_calls": [decoded_call]}]
        + sample["messages"][2:]
        + [sample["chosen"]],
        chat_template=get_chat_template("qwen3"),
        tokenize=False,
    )
    assert result["prompt"].endswith("<|im_start|>assistant\n<think>\n")
    assert result["prompt"] + result["chosen"] == rendered.rstrip()


def test_orpo_argilla_chat_type(qwen3_tokenizer):
    history = [{"role": "user", "content": "2+2?"}]
    sample = {
        "chosen": history + [{"role": "assistant", "content": "4"}],
        "rejected": history + [{"role": "assistant", "content": "5"}],
    }
    transform_fn, map_kwargs = load(
        "chat_template.argilla_chat",
        DictDefault(
            {"chat_template": "qwen3", "datasets": [{"type": "chat_template"}]}
        ),
        dataset_idx=0,
    )
    result = transform_fn(sample, tokenizer=qwen3_tokenizer)

    assert map_kwargs == {"remove_columns": ["chosen", "rejected"]}
    assert result["prompt"].endswith(
        "2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n"
    )
    assert result["chosen"].endswith("4<|im_end|>")
    assert result["rejected"].endswith("5<|im_end|>")
