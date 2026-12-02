"""
DPO prompt strategies for using tokenizer chat templates.
"""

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


def _completion_after_prompt(render, dummy_user_message, rendered, content):
    """The assistant completion inside a rendering of ``[dummy_user, assistant]``.

    Strip the rendered dummy turn plus generation prompt, so a template with a thinking
    channel keeps the reasoning that precedes the content; fall back to the first
    occurrence of the content when the template does not render that prefix verbatim.
    """
    prefix = render([dummy_user_message], add_generation_prompt=True)
    if prefix and rendered.startswith(prefix):
        return rendered[len(prefix) :].rstrip()
    return rendered[rendered.find(content) :].rstrip()


def default(cfg, dataset_idx=0, **kwargs):
    ds_cfg = cfg["datasets"][dataset_idx]
    ds_cfg = handle_legacy_message_fields_logic(ds_cfg)

    chat_template_choice, chat_template_jinja = extract_chat_template_args(
        cfg=cfg, ds_cfg=ds_cfg
    )
    field_messages = ds_cfg.get("field_messages", "messages")
    field_chosen = ds_cfg.get("field_chosen", "chosen")
    field_rejected = ds_cfg.get("field_rejected", "rejected")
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

    def transform_fn(sample, tokenizer=None):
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

        messages = sample[field_messages]
        if isinstance(messages, str):
            messages = [
                {
                    message_property_mappings["role"]: "user",
                    message_property_mappings["content"]: messages,
                }
            ]

        def to_message(m):
            return transform_chat_message(
                m, message_property_mappings, role_map, msg_variables
            )

        messages = [to_message(m) for m in messages]

        chosen_raw = sample[field_chosen]
        if isinstance(chosen_raw, str):
            chosen_msg = {
                message_property_mappings["role"]: "assistant",
                message_property_mappings["content"]: chosen_raw,
            }
        elif isinstance(chosen_raw, dict):
            chosen_msg = chosen_raw
        else:
            chosen_msg = chosen_raw[-1]
        chosen = to_message(chosen_msg)

        rejected_raw = sample[field_rejected]
        if isinstance(rejected_raw, str):
            rejected_msg = {
                message_property_mappings["role"]: "assistant",
                message_property_mappings["content"]: rejected_raw,
            }
        elif isinstance(rejected_raw, dict):
            rejected_msg = rejected_raw
        else:
            rejected_msg = rejected_raw[-1]
        rejected = to_message(rejected_msg)

        if is_vision_dataset(sample.keys()):
            # TRL renders vision samples with the processor at collate time.
            return {"prompt": messages, "chosen": [chosen], "rejected": [rejected]}

        dummy_user_message = {"role": "user", "content": "[[dummy_message]]"}

        result = {}
        result["prompt"] = render(messages, add_generation_prompt=True)

        result["chosen"] = render(
            [dummy_user_message, chosen], add_generation_prompt=False
        )
        result["chosen"] = _completion_after_prompt(
            render,
            dummy_user_message,
            result["chosen"],
            chosen.get("content", ""),
        )

        result["rejected"] = render(
            [dummy_user_message, rejected], add_generation_prompt=False
        )
        result["rejected"] = _completion_after_prompt(
            render,
            dummy_user_message,
            result["rejected"],
            rejected.get("content", ""),
        )

        return result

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

    chat_template_choice, chat_template_jinja = extract_chat_template_args(
        cfg=cfg, ds_cfg=ds_cfg
    )
    field_chosen = ds_cfg.get("field_chosen", "chosen")
    field_rejected = ds_cfg.get("field_rejected", "rejected")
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

    def transform_fn(sample, tokenizer=None):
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

        def to_message(m):
            return transform_chat_message(
                m, message_property_mappings, role_map, msg_variables
            )

        chosen_raw = sample[field_chosen]
        rejected_raw = sample[field_rejected]

        # Extract messages (all but last) and responses (last message)
        chosen_messages = [to_message(m) for m in chosen_raw[:-1]]
        chosen_response = to_message(chosen_raw[-1])
        rejected_response = to_message(rejected_raw[-1])

        if is_vision_dataset(sample.keys()):
            return {
                "prompt": chosen_messages,
                "chosen": [chosen_response],
                "rejected": [rejected_response],
            }

        dummy_user_message = {"role": "user", "content": "[[dummy_message]]"}

        result = {}
        result["prompt"] = render(chosen_messages, add_generation_prompt=True)

        result["chosen"] = render(
            [dummy_user_message, chosen_response], add_generation_prompt=False
        )
        result["chosen"] = _completion_after_prompt(
            render,
            dummy_user_message,
            result["chosen"],
            chosen_response.get("content", ""),
        )

        result["rejected"] = render(
            [dummy_user_message, rejected_response], add_generation_prompt=False
        )
        result["rejected"] = _completion_after_prompt(
            render,
            dummy_user_message,
            result["rejected"],
            rejected_response.get("content", ""),
        )

        return result

    return transform_fn, {"remove_columns": [field_chosen, field_rejected]}
