"""
DPO prompt strategies for using tokenizer chat templates.
"""

import json
import os
from functools import lru_cache, partial
from typing import Any, Callable

from axolotl.prompt_strategies.chat_template import parse_tools, transform_chat_message
from axolotl.prompt_strategies.jinja_template_analyzer import JinjaTemplateAnalyzer
from axolotl.utils.chat_templates import extract_chat_template_args, get_chat_template
from axolotl.utils.data.utils import is_vision_dataset
from axolotl.utils.dict import DictDefault
from axolotl.utils.schemas.utils import handle_legacy_message_fields_logic


@lru_cache(maxsize=8)
def _template_msg_variables(chat_template: str) -> frozenset[str]:
    return frozenset(JinjaTemplateAnalyzer(chat_template).get_message_vars())


def _render(
    tokenizer,
    chat_template: str,
    messages: list[dict],
    add_generation_prompt: bool,
    tools: list[dict] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> str:
    kwargs = {
        "chat_template": chat_template,
        "add_generation_prompt": add_generation_prompt,
        **(chat_template_kwargs or {}),
    }
    if tools:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)


def chat_template_setup(cfg, ds_cfg) -> Callable:
    """Build ``setup(sample, tokenizer) -> (to_message, render)`` for a dataset config."""
    chat_template_choice, chat_template_jinja = extract_chat_template_args(
        cfg=cfg, ds_cfg=ds_cfg
    )
    field_tools = ds_cfg.get("field_tools") or "tools"
    chat_template_kwargs = DictDefault(cfg.get("chat_template_kwargs") or {}).to_dict()
    message_property_mappings = ds_cfg.get(
        "message_property_mappings",
        {
            "role": "role",
            "content": "content",
        },
    )
    role_map_inv = ds_cfg.get(
        "roles",
        {
            "user": ["user"],
            "assistant": ["assistant"],
            "system": ["system"],
            "tool": ["tool"],
        },
    )
    role_map = {}
    for target, sources in role_map_inv.items():
        for source in sources:
            role_map[source] = target
    target_roles = set(role_map.values())

    def setup(sample, tokenizer):
        chat_template_string = get_chat_template(
            user_choice=chat_template_choice,
            jinja_template=chat_template_jinja,
            tokenizer=tokenizer,
        )
        msg_variables = _template_msg_variables(chat_template_string)
        render = partial(
            _render,
            tokenizer,
            chat_template_string,
            tools=parse_tools(sample.get(field_tools)),
            chat_template_kwargs=chat_template_kwargs,
        )

        def to_message(m, role="assistant"):
            if isinstance(m, str):
                return {"role": role, "content": m}
            message = transform_chat_message(
                m, message_property_mappings, role_map, msg_variables
            )
            if message.get("role") not in target_roles:
                raise ValueError(
                    f"Message role {message.get('role')!r} is not one of "
                    f"{sorted(target_roles)}; map it with `roles` or "
                    "`message_property_mappings`."
                )
            return message

        return to_message, render

    return setup


def _completion_after_dummy_turn(render, response) -> str:
    dummy_user_message = {"role": "user", "content": "[[dummy_message]]"}
    prefix = render([dummy_user_message], add_generation_prompt=True)
    rendered = render([dummy_user_message, response], add_generation_prompt=False)
    if prefix and rendered.startswith(prefix):
        return rendered[len(prefix) :].rstrip()
    # the user turn renders differently once a reply follows, so resume after the
    # generation prompt's own text instead of searching for the reply's content
    user_turn = render([dummy_user_message], add_generation_prompt=False)
    generation_prompt = prefix[len(os.path.commonprefix([prefix, user_turn])) :]
    dummy_end = rendered.find(dummy_user_message["content"]) + len(
        dummy_user_message["content"]
    )
    start = rendered.find(generation_prompt, dummy_end) if generation_prompt else -1
    if start < 0:
        raise ValueError(
            "Could not locate the reply in the rendered chat template: the generation "
            "prompt does not open the rendered assistant turn."
        )
    return rendered[start + len(generation_prompt) :].rstrip()


def split_completions(render, history, responses) -> tuple[str, list[str]]:
    """Cut ``history`` rendered with each response at their common prefix, so
    ``prompt + completion`` is the rstripped render even when the generation prompt
    differs from a rendered turn (thinking tags)."""
    prompt = render(history, add_generation_prompt=True)
    rendered = [render(history + [r], add_generation_prompt=False) for r in responses]
    split = len(os.path.commonprefix([prompt, *rendered]))
    if split == len(prompt) or split >= len(
        os.path.commonprefix([render(history, add_generation_prompt=False), prompt])
    ):
        return prompt[:split], [r[split:].rstrip() for r in rendered]
    # the history itself renders differently once a reply follows (Mistral v0.3 moves
    # the system prompt), so keep the generation prompt and render replies on their own
    return prompt, [_completion_after_dummy_turn(render, r) for r in responses]


def _encode_tool_arguments(messages: list[dict]) -> list[dict]:
    """Arguments stay JSON strings in conversational rows, so Arrow does not merge
    every row's argument keys into one struct and fill the gaps with nulls."""
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if isinstance(function.get("arguments"), dict):
                function["arguments"] = json.dumps(
                    function["arguments"], ensure_ascii=False
                )
    return messages


def _last_message(raw):
    return raw[-1] if isinstance(raw, list) else raw


def default(cfg, dataset_idx=0, **kwargs):
    ds_cfg = cfg["datasets"][dataset_idx]
    ds_cfg = handle_legacy_message_fields_logic(ds_cfg)

    field_messages = ds_cfg.get("field_messages", "messages")
    field_chosen = ds_cfg.get("field_chosen", "chosen")
    field_rejected = ds_cfg.get("field_rejected", "rejected")
    setup = chat_template_setup(cfg, ds_cfg)

    def transform_fn(sample, tokenizer=None):
        to_message, render = setup(sample, tokenizer)

        messages = sample[field_messages]
        if isinstance(messages, str):
            messages = [messages]
        messages = [to_message(m, role="user") for m in messages]
        chosen = to_message(_last_message(sample[field_chosen]))
        rejected = to_message(_last_message(sample[field_rejected]))

        if is_vision_dataset(sample.keys()):
            # TRL renders vision samples with the processor at collate time.
            _encode_tool_arguments(messages + [chosen, rejected])
            return {"prompt": messages, "chosen": [chosen], "rejected": [rejected]}

        prompt, (chosen_text, rejected_text) = split_completions(
            render, messages, [chosen, rejected]
        )
        return {"prompt": prompt, "chosen": chosen_text, "rejected": rejected_text}

    return transform_fn, {"remove_columns": [field_messages]}


def argilla_chat(
    cfg: DictDefault, dataset_idx: int = 0, **kwargs: Any
) -> tuple[Callable, dict[str, Any]]:
    """
    DPO chat template strategy for argilla-style datasets.

    For argilla-style datasets where chosen/rejected contain full conversations
    instead of single response messages. Extracts the conversation history from
    the chosen field and formats both chosen/rejected responses using the
    configured chat template.

    Args:
        cfg: Configuration object containing chat_template and dataset settings
        dataset_idx: Index of the dataset in the config (default: 0)
        **kwargs: Additional keyword arguments (unused)

    Returns:
        A `(transform_fn, dataset_kwargs)` tuple, where `transform_fn` transforms
            dataset samples and `dataset_kwargs` holds the `remove_columns` to drop.

    Dataset format:
        {
            "chosen": [
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "..."}
            ],
            "rejected": [
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "..."}
            ]
        }
    """
    ds_cfg = cfg["datasets"][dataset_idx]
    ds_cfg = handle_legacy_message_fields_logic(ds_cfg)

    field_chosen = ds_cfg.get("field_chosen", "chosen")
    field_rejected = ds_cfg.get("field_rejected", "rejected")
    setup = chat_template_setup(cfg, ds_cfg)

    def transform_fn(sample, tokenizer=None):
        to_message, render = setup(sample, tokenizer)

        chosen_raw = sample[field_chosen]
        rejected_raw = sample[field_rejected]

        # Extract messages (all but last) and responses (last message)
        chosen_messages = [to_message(m) for m in chosen_raw[:-1]]
        chosen_response = to_message(chosen_raw[-1])
        rejected_response = to_message(rejected_raw[-1])

        if is_vision_dataset(sample.keys()):
            _encode_tool_arguments(
                chosen_messages + [chosen_response, rejected_response]
            )
            return {
                "prompt": chosen_messages,
                "chosen": [chosen_response],
                "rejected": [rejected_response],
            }

        prompt, (chosen_text, rejected_text) = split_completions(
            render, chosen_messages, [chosen_response, rejected_response]
        )
        return {"prompt": prompt, "chosen": chosen_text, "rejected": rejected_text}

    return transform_fn, {"remove_columns": [field_chosen, field_rejected]}
