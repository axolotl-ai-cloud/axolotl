"""RL chat_template datasets keep their mappings, roles and tools through config validation."""

import json

import pytest
from datasets import Dataset

from axolotl.utils.chat_templates import get_chat_template
from axolotl.utils.config import validate_config
from axolotl.utils.data import rl
from axolotl.utils.dict import DictDefault

TOOLS = json.dumps(
    [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]
)
CONVERSATION = [{"from": "human", "value": "Weather?"}]


@pytest.mark.parametrize(
    "rl_type, row, completion_key",
    [
        ("dpo", {"chosen": "Sunny", "rejected": "Rainy"}, "chosen"),
        ("orpo", {"chosen": "Sunny", "rejected": "Rainy"}, "chosen"),
        (
            "kto",
            {"completion": {"from": "gpt", "value": "Sunny"}, "label": False},
            "completion",
        ),
        (
            "dpo",
            {
                "conv": "Weather?",
                "chosen": [
                    {"from": "gpt", "value": "Cloudy"},
                    {"from": "gpt", "value": "Sunny"},
                ],
                "rejected": "Rainy",
            },
            "chosen",
        ),
        (
            "kto",
            {"completion": [{"from": "gpt", "value": "Sunny"}], "label": False},
            "completion",
        ),
    ],
)
def test_validated_config_renders_mapped_conversation_with_tools(
    monkeypatch, qwen3_tokenizer, rl_type, row, completion_key
):
    cfg = validate_config(
        DictDefault(
            {
                "base_model": "Qwen/Qwen3-0.6B",
                "rl": rl_type,
                "chat_template": "qwen3",
                "remove_unused_columns": False,
                "datasets": [
                    {
                        "path": "x",
                        "type": "chat_template",
                        "field_messages": "conv",
                        "field_tools": "functions",
                        "message_property_mappings": {
                            "role": "from",
                            "content": "value",
                        },
                        "roles": {"user": ["human"], "assistant": ["gpt"]},
                    }
                ],
                "micro_batch_size": 2,
                "gradient_accumulation_steps": 1,
                "learning_rate": 1e-5,
                "sequence_len": 512,
                "output_dir": "./out",
                "skip_prepare_dataset": True,
            }
        )
    )
    source = {"conv": CONVERSATION, "functions": TOOLS, **row}
    monkeypatch.setattr(
        rl, "load_dataset_with_config", lambda *a, **k: Dataset.from_list([source])
    )
    # load_tokenizer applies cfg.chat_template, which `tokenizer_default` datasets use
    qwen3_tokenizer.chat_template = get_chat_template("qwen3")
    monkeypatch.setattr(rl, "load_tokenizer", lambda cfg: qwen3_tokenizer)

    out = rl._load_split(cfg, "train")[0]

    assert '"name": "get_weather"' in out["prompt"]
    assert out["prompt"].endswith(
        "Weather?<|im_end|>\n<|im_start|>assistant\n<think>\n\n"
    )
    assert out[completion_key].endswith("Sunny<|im_end|>")
    if rl_type == "kto":
        assert out["label"] is False
