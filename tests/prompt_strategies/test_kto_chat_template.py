"""KTO chat_template strategies: prompt + completion reproduce the template's render."""

from axolotl.prompt_strategies.kto import load
from axolotl.utils.chat_templates import get_chat_template
from axolotl.utils.dict import DictDefault
from axolotl.utils.schemas.datasets import KTODataset

CFG = DictDefault({"chat_template": "qwen3", "datasets": [{"type": "chat_template"}]})
HISTORY = [{"role": "user", "content": "2+2?"}]
COMPLETION = {"role": "assistant", "content": "4", "reasoning_content": "Add them."}
GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n"


def _rendered(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, chat_template=get_chat_template("qwen3"), tokenize=False
    ).rstrip()


def test_kto_default(qwen3_tokenizer):
    transform_fn, map_kwargs = load("chat_template", CFG, dataset_idx=0)
    result = transform_fn(
        {"messages": HISTORY, "completion": COMPLETION, "label": True},
        tokenizer=qwen3_tokenizer,
    )

    assert result["prompt"].endswith(GENERATION_PROMPT)
    assert result["prompt"] + result["completion"] == _rendered(
        qwen3_tokenizer, HISTORY + [COMPLETION]
    )
    assert "Add them." in result["completion"]
    assert map_kwargs == {"remove_columns": ["messages", "completion"]}


def test_kto_argilla_chat(qwen3_tokenizer):
    transform_fn, map_kwargs = load("chat_template.argilla_chat", CFG, dataset_idx=0)
    result = transform_fn(
        {"completion": HISTORY + [COMPLETION], "label": False},
        tokenizer=qwen3_tokenizer,
    )

    assert map_kwargs == {"remove_columns": ["completion"]}
    assert result["prompt"].endswith(GENERATION_PROMPT)
    assert result["prompt"] + result["completion"] == _rendered(
        qwen3_tokenizer, HISTORY + [COMPLETION]
    )


def test_kto_dataset_schema_keeps_chat_template_fields():
    fields = {
        "field_messages": "conversation",
        "field_tools": "functions",
        "message_property_mappings": {"role": "from", "content": "value"},
        "roles": {"user": ["human"], "assistant": ["gpt"]},
    }
    ds = KTODataset(path="x", type="chat_template", **fields)

    assert ds.model_dump(include=set(fields)) == fields
