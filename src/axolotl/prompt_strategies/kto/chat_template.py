"""
KTO prompt strategies for using tokenizer chat templates.
"""

from axolotl.prompt_strategies.dpo.chat_template import (
    chat_template_setup,
    split_completions,
)
from axolotl.utils.schemas.utils import handle_legacy_message_fields_logic


def default(cfg, dataset_idx=0, **kwargs):
    """Conversation in ``field_messages`` plus a ``completion`` message and ``label``."""
    ds_cfg = handle_legacy_message_fields_logic(cfg["datasets"][dataset_idx])
    field_messages = ds_cfg.get("field_messages", "messages")
    setup = chat_template_setup(cfg, ds_cfg)

    def transform_fn(sample, tokenizer=None):
        to_message, render = setup(sample, tokenizer)

        messages = sample[field_messages]
        if isinstance(messages, str):
            messages = [messages]
        history = [to_message(m, role="user") for m in messages]
        completion = sample["completion"]
        if isinstance(completion, list):
            completion = completion[-1]

        prompt, (completion_text,) = split_completions(
            render, history, [to_message(completion)]
        )
        return {"prompt": prompt, "completion": completion_text}

    return transform_fn, {"remove_columns": [field_messages, "completion"]}


def argilla_chat(cfg, dataset_idx=0, **kwargs):
    """Conversation in ``completion`` whose last message is the labeled response."""
    ds_cfg = handle_legacy_message_fields_logic(cfg["datasets"][dataset_idx])
    setup = chat_template_setup(cfg, ds_cfg)

    def transform_fn(sample, tokenizer=None):
        to_message, render = setup(sample, tokenizer)

        conversation = [to_message(m) for m in sample["completion"]]
        prompt, (completion_text,) = split_completions(
            render, conversation[:-1], conversation[-1:]
        )
        return {"prompt": prompt, "completion": completion_text}

    return transform_fn, {"remove_columns": ["completion"]}
