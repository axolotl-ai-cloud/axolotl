"""
HF Chat Templates prompt strategy
"""

import json
import re
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Set, Union

from jinja2.exceptions import TemplateError
from pydantic import BaseModel

from axolotl.prompt_strategies.jinja_template_analyzer import JinjaTemplateAnalyzer
from axolotl.prompt_tokenizers import PromptTokenizingStrategy
from axolotl.prompters import IGNORE_TOKEN_ID, Prompter
from axolotl.utils.chat_templates import (
    extract_chat_template_args,
    get_chat_template_from_config,
)
from axolotl.utils.dict import DictDefault, remove_none_values
from axolotl.utils.logging import get_logger
from axolotl.utils.schemas.datasets import DatasetConfig

if TYPE_CHECKING:
    # processing_utils imports modeling_utils, whose torchao quantizer initializes CUDA
    from transformers import ProcessorMixin

    from axolotl.utils.mistral import HFMistralTokenizer

# Configure the logger
LOG = get_logger(__name__)
LOG.setLevel("INFO")

_GENERATION_MARKER = re.compile(r"\{%[-+]?\s*generation\s*[-+]?%\}")
_JINJA_COMMENT = re.compile(r"\{#.*?#\}", re.DOTALL)


def _true_runs(mask: list[int]) -> list[tuple[int, int]]:
    """``[start, end)`` of each run of truthy values."""
    runs: list[tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def get_chat_encoder(tokenizer):
    """The chat encoder shipped with a remote-code tokenizer (Qwen4's ``Qwen4ChatEncoder``),
    or ``None``."""
    module = sys.modules.get(type(tokenizer).__module__)
    encoder_cls = getattr(module, "Qwen4ChatEncoder", None)
    if encoder_cls is None or not hasattr(tokenizer, "tokenize_segment"):
        return None
    return encoder_cls(tokenizer)


def _extract_input_ids(result):
    """Return the ``input_ids`` from a ``build_prompt`` result.

    With a processor configured, ``build_prompt`` returns a dict of
    processor outputs (``input_ids``, ``attention_mask``, optional
    ``pixel_values``, etc.). Without a processor it returns a plain
    ``list[int]`` from the tokenizer.
    """
    return result["input_ids"] if isinstance(result, dict) else result


def transform_chat_message(
    message: dict,
    message_property_mappings: dict[str, str],
    roles: dict[str, str],
    chat_template_msg_variables: Set[str],
    split_thinking: bool | None = False,
    template_thinking_key: str = "reasoning_content",
) -> dict:
    # Build the initial transformed message from the mappings
    transformed_message = {}
    for key, value in message_property_mappings.items():
        if message.get(value) is not None:
            transformed_message[key] = message[value]
        else:
            LOG.debug(
                f"Could not find value for property {value} in message: {message}"
            )

    # Map the role if necessary
    if "role" in transformed_message:
        transformed_message["role"] = roles.get(
            transformed_message["role"], transformed_message["role"]
        )

    # TODO handle reasoning_content with split_thinking
    # if the role is assistant that we want to use reasoning_content
    if split_thinking and transformed_message["role"] == "assistant":
        content = transformed_message["content"]
        thinking_pairs = [
            ("<think>", "</think>"),
            ("<reasoning>", "</reasoning>"),
            ("<|begin_of_thought|>", "<|end_of_thought|>"),
        ]
        content_pairs = [("<|begin_of_solution|>", "<|end_of_solution|>")]
        for tpair in thinking_pairs:
            # check if the thinking pair is in the content
            if tpair[0] in content and tpair[1] in content:
                # find the start and end index of the thinking pair
                t_start_idx = content.find(tpair[0])
                t_end_idx = content.find(tpair[1])

                # get the thinking content
                thinking_content = content[t_start_idx + len(tpair[0]) : t_end_idx]
                transformed_message[template_thinking_key] = thinking_content.strip()

                # take remainder of the content
                # strip whitespace from beginning of the remainder (thinking tokens)
                remainder = content[t_end_idx + len(tpair[1]) :].lstrip()

                # check if the content pair is in the remainder
                cpair_found = False
                for cpair in content_pairs:
                    if cpair[0] in remainder and cpair[1] in remainder:
                        # find the start and end index of the content pair
                        c_start_idx = remainder.find(cpair[0])
                        c_end_idx = remainder.find(cpair[1])

                        # get the content content
                        content_content = remainder[
                            c_start_idx + len(cpair[0]) : c_end_idx
                        ]
                        transformed_message["content"] = content_content.strip()
                        cpair_found = True
                        break

                # else, the content is the remainder
                if not cpair_found:
                    transformed_message["content"] = remainder
                break

    # Determine which keys in the original message were not mapped
    mapped_values = set(message_property_mappings.values())
    remaining_keys = set(message) - mapped_values

    # Keep only the properties defined in the chat template
    # and not already mapped
    for key in chat_template_msg_variables:
        if key in remaining_keys:
            val = message.get(key)
            if val is not None:
                transformed_message[key] = val

    if "tool_calls" in transformed_message and transformed_message["tool_calls"]:
        for tool_call in transformed_message["tool_calls"]:
            if "function" in tool_call and "arguments" in tool_call["function"]:
                args = tool_call["function"]["arguments"]
                if isinstance(args, str):
                    try:
                        tool_call["function"]["arguments"] = json.loads(args)
                    except json.JSONDecodeError as e:
                        LOG.error(
                            f"Error parsing tool_calls arguments as JSON. "
                            f"Function: {tool_call.get('function', {}).get('name', 'unknown')}, "
                            f"Arguments string: {args!r}, "
                            f"Error: {e}"
                        )
                        raise

    return transformed_message


def parse_tools(tools) -> list[dict] | None:
    if tools is None:
        return None

    # Some datasets have tools set to str
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError as e:
            LOG.error(f"Error parsing tool parameters as JSON. Error: {e}")
            raise
    if isinstance(tools, list):
        # Process each tool to handle JSON string parameters
        for tool in tools:
            if isinstance(tool, dict) and "function" in tool:
                function = tool["function"]
                if "parameters" in function:
                    params = function["parameters"]
                    if isinstance(params, str):
                        try:
                            function["parameters"] = json.loads(params)
                        except json.JSONDecodeError as e:
                            LOG.error(
                                f"Error parsing tool parameters as JSON. "
                                f"Function: {function.get('name', 'unknown')}, "
                                f"Parameters string: {params!r}, "
                                f"Error: {e}"
                            )
                            raise
        return tools

    raise ValueError(
        "Unknown tools format. Please convert it into a list[dict].\n"
        f"Current format: {type(tools)}"
    )


class ChatTemplatePrompter(Prompter):
    """Prompter for HF chat templates"""

    def __init__(
        self,
        tokenizer,
        chat_template: str,
        processor=None,
        max_length=2048,
        message_property_mappings: dict[str, str] | None = None,
        message_field_training: str | None = None,
        message_field_training_detail: str | None = None,
        field_messages: str = "messages",
        field_system: str = "system",
        field_tools: str = "tools",
        field_thinking: str = "reasoning_content",
        roles: dict[str, list[str]] | None = None,
        template_thinking_key: str | None = "reasoning_content",
        chat_template_kwargs: dict[str, Any] | None = None,
        drop_system_message: bool = False,
    ):
        # check if message_property_mappings is None or empty dict
        if message_property_mappings is None or (not message_property_mappings):
            message_property_mappings = {
                "role": "role",
                "content": "content",
            }
            if template_thinking_key and field_thinking:
                message_property_mappings[template_thinking_key] = field_thinking

        if roles:
            self.roles = {s: t for t, sources in roles.items() for s in sources}
        else:
            self.roles = {
                "human": "user",
                "user": "user",
                "assistant": "assistant",
                "gpt": "assistant",
                "system": "system",
                "tool": "tool",
            }

        self._chat_template_msg_variables = self.get_chat_template_msg_variables(
            chat_template
        )
        self.message_property_mappings = message_property_mappings
        self.message_field_training = message_field_training
        self.message_field_training_detail = message_field_training_detail
        self.field_messages = field_messages
        self.field_system = field_system
        self.field_tools = field_tools
        self.field_thinking = field_thinking
        self.tokenizer = tokenizer
        self.processor: "ProcessorMixin | None" = processor
        self.chat_template = chat_template
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.template_thinking_key: str = template_thinking_key or "reasoning_content"
        self.max_length = max_length
        self.drop_system_message = drop_system_message

    @property
    def chat_template_msg_variables(self) -> Set[str]:
        return self._chat_template_msg_variables

    def build_prompt(
        self,
        conversation: list[dict],
        add_generation_prompt: bool = False,
        images: list | None = None,
        tools: list[dict] | None = None,
        real_last_index: int | None = None,
    ):
        """
        Build a prompt from a conversation.

        Args:
            conversation: A list of messages.
            add_generation_prompt: Whether to add a generation prompt.
            images: A list of images. (optional)
            tools: A list of tools. (optional)
            real_last_index: Index of the conversation's last turn when rendering a
                prefix of it. (optional)
        """
        chat_template_kwargs = {
            "chat_template": self.chat_template,
            "add_generation_prompt": add_generation_prompt,
            **self.chat_template_kwargs,
        }

        if tools:
            chat_template_kwargs["tools"] = tools

        if real_last_index:
            chat_template_kwargs["real_last_index"] = real_last_index

        if self.processor:
            if not callable(self.processor):
                raise TypeError("Processor must be callable")

            text = self.processor.apply_chat_template(
                conversation,
                tokenize=False,
                **chat_template_kwargs,
            )
            batch = self.processor(
                text=text,
                images=images,
                return_tensors="pt",
            )
            if hasattr(batch, "to_dict"):
                batch = batch.to_dict()
            else:
                batch = dict(batch)

            # workaround since processor works in batches instead of single examples
            out = {}
            for k, val in batch.items():
                if hasattr(val, "tolist"):
                    out[k] = (
                        val.tolist() if k == "pixel_values" else val.squeeze(0).tolist()
                    )
                else:
                    out[k] = val
            return out

        return self.tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=False,
            **chat_template_kwargs,
        )

    def build_prompt_with_assistant_mask(
        self, conversation: list[dict], tools=None
    ) -> dict:
        """Tokenize with HF's ``assistant_masks`` from the ``{% generation %}`` markers."""
        chat_template_kwargs = {
            "chat_template": self.chat_template,
            "add_generation_prompt": False,
            **self.chat_template_kwargs,
        }
        if tools:
            chat_template_kwargs["tools"] = tools
        result = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            **chat_template_kwargs,
        )
        return dict(result)

    def build_prompt_text(
        self,
        conversation: list[dict],
        tools=None,
    ) -> str | None:
        """Render a conversation to text without tokenizing.

        Returns ``None`` under a processor, whose spliced-in image/audio tokens have
        no text counterpart to map offsets back from.
        """
        if self.processor:
            return None

        chat_template_kwargs = {
            "chat_template": self.chat_template,
            "add_generation_prompt": False,
            **self.chat_template_kwargs,
        }

        if tools:
            chat_template_kwargs["tools"] = tools

        text = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            **chat_template_kwargs,
        )
        return text if isinstance(text, str) else None

    def get_offsets_for_train_detail(
        self, text: str, train_details: List[Dict], mask_untrainable: bool = True
    ) -> List[int]:
        tokenized_output = self.tokenizer(
            text, return_offsets_mapping=True, add_special_tokens=False
        )
        tokens = tokenized_output.tokens()
        token_offsets = tokenized_output["offset_mapping"]

        LOG.debug(f"Tokenizing text: {text}")
        LOG.debug(f"Tokens: {tokens}")
        # Adjust the end offsets. For some reason by default they are set to the same value as the start offsets.
        for i in range(len(token_offsets) - 1):
            token_offsets[i] = (token_offsets[i][0], token_offsets[i + 1][0] - 1)
        # Ensure the last token's end offset is set correctly
        token_offsets[-1] = (token_offsets[-1][0], len(text) - 1)
        LOG.debug(f"Token offsets: {token_offsets}")

        # Initialize all offsets as IGNORE_TOKEN_ID (not trained)
        result = [IGNORE_TOKEN_ID] * len(token_offsets)

        # Adjust train_details to align with token boundaries
        adjusted_train_details = self.adjust_train_details(train_details, token_offsets)

        for idx, (start, end) in enumerate(token_offsets):
            for detail in adjusted_train_details:
                # Check if the token is completely within the detail's range
                if start >= detail["begin_offset"] and end <= detail["end_offset"]:
                    if detail["train"] or not mask_untrainable:
                        result[idx] = start
                        LOG.debug(f"Token {idx} ({tokens[idx]}) marked for training")
                    else:
                        LOG.debug(
                            f"Token {idx} ({tokens[idx]}) marked as non-trainable"
                        )
                elif start < detail["end_offset"] and end > detail["begin_offset"]:
                    # Token partially overlaps with detail, always mark as non-trainable
                    LOG.debug(
                        f"Token {idx} ({tokens[idx]}) partially overlaps detail, marked as non-trainable"
                    )

        LOG.debug(f"Final result: {result}")
        return result

    def adjust_train_details(
        self, train_details: List[Dict], token_offsets: List[tuple]
    ) -> List[Dict]:
        adjusted_details = []
        for detail in train_details:
            begin_offset = detail["begin_offset"]
            end_offset = detail["end_offset"]

            # Find the first token that starts after or at the begin_offset
            begin_token = next(
                (
                    i
                    for i, (t_start, t_end) in enumerate(token_offsets)
                    if t_start >= begin_offset
                ),
                len(token_offsets),
            )
            if begin_token > 0 and token_offsets[begin_token - 1][1] > begin_offset:
                begin_token -= 1

            # Find the last token that ends before or at the end_offset
            end_token = next(
                (
                    i
                    for i in range(len(token_offsets) - 1, -1, -1)
                    if token_offsets[i][1] <= end_offset
                ),
                -1,
            )
            if (
                end_token < len(token_offsets) - 1
                and token_offsets[end_token + 1][0] < end_offset
            ):
                end_token += 1

            if begin_token <= end_token:
                adjusted_begin = token_offsets[begin_token][0]
                adjusted_end = token_offsets[end_token][1]

                if adjusted_begin != begin_offset or adjusted_end != end_offset:
                    LOG.warning(
                        f"Adjusting detail offsets: ({begin_offset}, {end_offset}) -> ({adjusted_begin}, {adjusted_end})"
                    )

                adjusted_details.append(
                    {
                        "begin_offset": adjusted_begin,
                        "end_offset": adjusted_end,
                        "train": detail["train"],
                    }
                )
            else:
                LOG.warning(
                    f"Could not adjust detail offsets: ({begin_offset}, {end_offset}). Skipping this detail."
                )

        return adjusted_details

    def get_chat_template_msg_variables(self, chat_template: str) -> Set[str]:
        template_analyzer = JinjaTemplateAnalyzer(chat_template)
        return template_analyzer.get_message_vars()


class ChatTemplateStrategy(PromptTokenizingStrategy):
    """
    Tokenizing strategy for instruction-based prompts.
    """

    def __init__(
        self,
        prompter: "ChatTemplatePrompter",
        tokenizer,
        train_on_inputs: bool,
        sequence_len: int,
        roles_to_train: list[str] | None = None,
        train_on_eos: str | None = None,
        train_on_eot: str | None = None,
        eot_tokens: list[str] | None = None,
        split_thinking: bool | None = False,
        generation_tags: bool | None = None,
    ):
        super().__init__(prompter, tokenizer, train_on_inputs, sequence_len)
        self.prompter: ChatTemplatePrompter = prompter

        self.roles_to_train = []
        if roles_to_train:
            # map roles if exist in prompter.roles else use the role as is
            self.roles_to_train = [
                prompter.roles.get(role, role) for role in roles_to_train
            ]
        self.generation_tags = self._use_generation_tags(generation_tags)

        self.train_on_eos = train_on_eos
        # Backward compatibility, load from train_on_eos
        self.train_on_eot = train_on_eot if train_on_eot is not None else train_on_eos

        # Default to eos_token if eot_tokens not provided
        self.eot_tokens = []
        if eot_tokens is not None:
            self.eot_tokens = eot_tokens
        elif (
            hasattr(self.tokenizer, "eos_token")
            and self.tokenizer.eos_token is not None
        ):
            self.eot_tokens = [self.tokenizer.eos_token]

        self.split_thinking = split_thinking

        self.images = "images"

        LOG.debug(
            f"The chat template uses the following properites on the message: {self.prompter.chat_template_msg_variables}"
        )

        self._validate_eot_and_eos_tokens()

        # Pre-cache EOT token IDs to avoid re-encoding on every call
        self._eot_token_ids = set()
        for token in self.eot_tokens:
            token_ids = self.tokenizer.encode(token, add_special_tokens=False)
            if len(token_ids) == 1:
                self._eot_token_ids.add(token_ids[0])

    def _validate_eot_and_eos_tokens(self):
        """
        - Validates that EOT tokens (or eos_token) are in the chat_template
        - Checks if EOT tokens are encoded as multiple tokens in the tokenizer.
        - Checks for potential conflicts between train_on_eos and train_on_eot.
        """
        if self.prompter.chat_template is None:
            # Usually this should not happen
            LOG.warning(
                "No chat template provided, skipping EOT and EOS token validation"
            )
            return

        # If the EOT token is the same as the EOS token, we need to check differently
        if len(self.eot_tokens) == 1 and self.eot_tokens[0] == self.tokenizer.eos_token:
            # Check if the eos_token is in the chat_template or as a variable `eos_token`
            # Note: we check for `eos_token` in the string, but it could possibly not be a variable
            if (
                self.tokenizer.eos_token not in self.prompter.chat_template
                and "eos_token" not in self.prompter.chat_template
            ):
                LOG.warning(
                    f"EOS token '{self.tokenizer.eos_token}' not found in chat_template; the turn "
                    "terminator won't be trained. Set `eot_tokens` to your template's turn-ending token."
                )
            return

        # Create a new list to store tokens that should be kept
        valid_eot_tokens = []
        for token in self.eot_tokens:
            # Check if EOT token is in the chat_template
            if token not in self.prompter.chat_template:
                LOG.warning(f"EOT token '{token}' not found in chat_template.")
                # Don't add to the valid tokens list
                continue

            valid_eot_tokens.append(token)

        # Replace the original list with the filtered one
        self.eot_tokens = valid_eot_tokens

        for token in self.eot_tokens:
            # If token in template, check if EOT token is in tokenizer and not encoded as multiple tokens
            token_ids = self.tokenizer.encode(token, add_special_tokens=False)
            if not token_ids:
                raise ValueError(
                    "EOT token encoding failed. Please check if the token is valid and can be encoded."
                )
            if token_ids and len(token_ids) > 1:
                raise ValueError(
                    f"EOT token '{token}' is encoded as multiple tokens: {token_ids}. Please add it under `tokens: ` in the config "
                    "or (recommended) override unused added_tokens via `added_tokens_overrides: `."
                )

        # If eos_token is in eot_tokens and conflict between train_on_eos and train_on_eot, raise an error
        if (
            self.tokenizer.eos_token in self.eot_tokens
            and self.train_on_eos != self.train_on_eot
        ):
            raise ValueError(
                "Conflict between train_on_eos and train_on_eot. eos_token is in eot_tokens and train_on_eos != train_on_eot"
                f"train_on_eos: {self.train_on_eos}, train_on_eot: {self.train_on_eot}"
                f"eot_tokens: {self.eot_tokens}"
                f"eos_token: {self.tokenizer.eos_token}"
            )

    @property
    def supports_batched(self) -> bool:
        # Let calling code know we can handle lists of examples
        return True

    def is_prompt_batched(self, prompt: dict[str, Any]) -> bool:
        try:
            return all(isinstance(v, (str, list)) for v in prompt.values()) and all(
                isinstance(v, (str, list)) for v in prompt[self.prompter.field_messages]
            )
        except KeyError:
            return False

    def tokenize_prompt(self, prompt: dict[str, Any]):
        """
        Public method that can handle either a single prompt or a batch of prompts.
        """

        if not self.is_prompt_batched(prompt) or not self.supports_batched:
            return self._tokenize_single_prompt(remove_none_values(prompt))

        res = defaultdict(lambda: [])
        feature_names = list(prompt.keys())

        # Process each prompt individually
        for row in zip(*prompt.values(), strict=False):
            tokenized_prompt = self._tokenize_single_prompt(
                remove_none_values(dict(zip(feature_names, row, strict=False)))
            )
            for key, val in tokenized_prompt.items():
                res[key].append(val)

        # If there are no examples left, return an empty dictionary
        if not res:
            return {}

        return dict(res)

    def _use_generation_tags(self, requested: bool | None) -> bool:
        if not requested:
            return False
        template = _JINJA_COMMENT.sub("", self.prompter.chat_template or "")
        if not _GENERATION_MARKER.search(template):
            raise ValueError(
                "generation_tags requires a chat template with {% generation %} markers"
            )
        if self.prompter.processor is not None:
            raise ValueError("generation_tags is not supported with a processor")
        if not getattr(self.tokenizer, "is_fast", False):
            raise ValueError("generation_tags requires a fast tokenizer")
        if self.train_on_inputs or any(
            role != "assistant" for role in self.roles_to_train
        ):
            LOG.warning(
                "generation_tags only labels assistant turns; using the turn locator "
                "because train_on_inputs is set or roles_to_train has other roles"
            )
            return False
        return True

    def _tokenize_with_generation_tags(
        self, turns: list[dict], tools: list[dict] | None
    ) -> Dict[str, List[int]] | None:
        """Label each assistant turn's ``{% generation %}`` block, matched to turns in
        order; ``None`` means the row needs the turn locator."""
        if any(
            turn.get("training_detail") is not None
            or turn.get("reasoning_training_detail") is not None
            or (turn.get("role") != "assistant" and turn.get("training"))
            for turn in turns
        ):
            LOG.warning_once(
                "generation_tags: rows with training_detail or a trainable non-assistant "
                "turn use the turn locator"
            )
            return None

        result = self.prompter.build_prompt_with_assistant_mask(turns, tools=tools)
        input_ids = result["input_ids"]
        blocks = _true_runs(result.get("assistant_masks") or [])
        assistant_turns = [turn for turn in turns if turn.get("role") == "assistant"]
        if len(blocks) != len(assistant_turns):
            LOG.warning_once(
                "generation_tags: generation blocks don't match the assistant turns "
                "one to one; those rows use the turn locator"
            )
            return None

        labels = [IGNORE_TOKEN_ID] * len(input_ids)
        trained_blocks = []
        for (block_start, block_end), turn in zip(blocks, assistant_turns, strict=True):
            training = turn.get("training")
            if training is None:
                training = "assistant" in self.roles_to_train
            if not training:
                continue
            labels[block_start:block_end] = input_ids[block_start:block_end]
            trained_blocks.append((block_start, block_end))
        self._label_terminators(input_ids, labels, trained_blocks)

        return {
            "input_ids": input_ids,
            "attention_mask": result.get("attention_mask") or [1] * len(input_ids),
            "labels": labels,
        }

    def _label_terminators(
        self,
        input_ids: list[int],
        labels: list[int],
        trained_blocks: list[tuple[int, int]],
    ):
        eos_token_ids = set()
        if self.tokenizer.eos_token_id is not None:
            eos_token_ids.add(self.tokenizer.eos_token_id)

        for token_ids, train_option in (
            (self._eot_token_ids, self.train_on_eot),
            (eos_token_ids, self.train_on_eos),
        ):
            if train_option == "all":
                for idx, token in enumerate(input_ids):
                    if token in token_ids:
                        labels[idx] = token
                continue
            if train_option not in ("turn", "last", "none"):
                continue

            terminators = []
            for _, block_end in trained_blocks:
                idx = self._find_block_terminator(input_ids, block_end, token_ids)
                if idx != -1:
                    terminators.append(idx)
            if train_option == "turn":
                kept = terminators
            elif train_option == "last":
                kept = terminators[-1:]
            else:
                kept = []
            for idx in terminators:
                labels[idx] = input_ids[idx] if idx in kept else IGNORE_TOKEN_ID

    @staticmethod
    def _find_block_terminator(
        input_ids: list[int], block_end: int, token_ids: set[int]
    ) -> int:
        """Index of the token ending a generation block: its last token, or one up to
        3 tokens after it (same slack as the locator); ``-1`` if neither."""
        if input_ids[block_end - 1] in token_ids:
            return block_end - 1
        for idx in range(block_end, min(block_end + 4, len(input_ids))):
            if input_ids[idx] in token_ids:
                return idx
        return -1

    def _tokenize_single_prompt(self, prompt: dict) -> Dict[str, List[int]]:
        # Old simple legacy behavior that works reliably.
        if (
            not self.roles_to_train
            and not self.train_on_eos
            and not self.train_on_eot
            and not self.prompter.message_field_training  # type: ignore
            and not self.prompter.message_field_training_detail  # type: ignore
        ):
            turns = self.get_conversation_thread(prompt)
            images = self._get_images(prompt)
            prompt_ids = self.prompter.build_prompt(  # type: ignore
                turns[:-1],
                add_generation_prompt=True,
                images=images,
            )
            tokenized_res = self.prompter.build_prompt(turns, images=images)  # type: ignore
            tokenized_prompt = {}
            if isinstance(tokenized_res, list):
                input_ids = prompt_ids + tokenized_res[len(prompt_ids) :]
                tokenized_prompt["input_ids"] = input_ids
                tokenized_prompt["attention_mask"] = [1] * len(input_ids)
            else:
                input_ids = tokenized_res["input_ids"]
                tokenized_prompt = dict(tokenized_res)

            if not self.train_on_inputs:
                if isinstance(prompt_ids, dict):
                    user_prompt_len = len(prompt_ids["input_ids"])
                else:
                    user_prompt_len = len(prompt_ids)
                labels = [-100] * user_prompt_len + input_ids[user_prompt_len:]
            else:
                labels = input_ids

            tokenized_prompt["labels"] = labels

            return tokenized_prompt

        turns = self.get_conversation_thread(prompt)
        tools = self._get_tools(prompt)
        if self.generation_tags:
            tokenized = self._tokenize_with_generation_tags(turns, tools)
            if tokenized is not None:
                return tokenized
        result = self.prompter.build_prompt(turns, tools=tools)  # type: ignore
        if not isinstance(result, dict):
            result = {"input_ids": result}
        input_ids = result["input_ids"]
        labels = [IGNORE_TOKEN_ID] * len(input_ids)

        locator = self._build_turn_locator(turns, tools, input_ids)

        last_eos_idx = -1
        last_eot_idx = -1
        for index, turn in enumerate(turns):
            role = turn.get("role")
            content = turn.get("content")
            train_turn = turn.get("training")
            train_detail = turn.get("training_detail")
            reasoning_train_detail = turn.get("reasoning_training_detail")

            LOG.debug(
                f"Processing turn {index}: role={role}, content={content}, train_turn={train_turn}, train_detail={train_detail}"
            )

            should_train = None
            if train_turn is not None:
                should_train = train_turn
            elif train_detail is not None or reasoning_train_detail is not None:
                should_train = bool(train_detail) or bool(reasoning_train_detail)
            else:
                should_train = self.train_on_inputs or role in self.roles_to_train

            LOG.debug(f"Should train: {should_train}")

            # turn not trainable, skip having to find the turn indices
            # unless last turn and train_on_eos/train_on_eot is all
            if not should_train and (
                self.train_on_eos != "all" and self.train_on_eot != "all"
            ):
                if index == len(turns) - 1:
                    LOG.warning(
                        "Last turn is not trainable, skipping having to find the turn indices. "
                        "This may cause incorrect last EOT/EOS token to be unmasked."
                        "This is likely a dataset design issue. Please ensure last turn is trainable."
                    )

                continue

            thinking_key = self.prompter.template_thinking_key
            has_reasoning = thinking_key and turn.get(thinking_key) is not None
            has_any_detail = train_detail or reasoning_train_detail

            # When train_detail is present and the turn has reasoning_content,
            # use content_only=True so find_turn returns content-only boundaries
            # (excluding reasoning_content + template separator tokens).
            use_content_only = bool(has_any_detail and has_reasoning)

            turn_start_idx, turn_end_idx = self.find_turn(
                turns=turns,
                turn_idx=index,
                tools=tools,
                content_only=use_content_only,
                locator=locator,
            )

            LOG.debug(f"Turn indices: start={turn_start_idx}, end={turn_end_idx}")

            if should_train and turn_start_idx != -1 and turn_end_idx != -1:
                if train_detail:
                    if not isinstance(content, str):
                        raise ValueError(
                            "`train_detail` is not supported when `content` is not a string."
                        )

                    token_offsets = self.prompter.get_offsets_for_train_detail(  # type: ignore
                        content, train_detail
                    )
                    LOG.debug(f"Token offsets: {token_offsets}")
                    for i, offset in enumerate(token_offsets):
                        if offset != IGNORE_TOKEN_ID and turn_start_idx + i < len(
                            input_ids
                        ):
                            labels[turn_start_idx + i] = input_ids[turn_start_idx + i]
                            LOG.debug(
                                f"Label set at index {turn_start_idx + i}: {input_ids[turn_start_idx + i]}"
                            )
                elif not reasoning_train_detail:
                    # No per-part detail on either field — train the whole span
                    labels[turn_start_idx:turn_end_idx] = input_ids[
                        turn_start_idx:turn_end_idx
                    ]
                    LOG.debug(
                        f"Set labels for training from {turn_start_idx} to {turn_end_idx}"
                    )

            # Handle reasoning_content training_detail separately
            if should_train and reasoning_train_detail and has_reasoning:
                reasoning_text = turn[thinking_key]
                if not isinstance(reasoning_text, str):
                    raise ValueError(
                        "`reasoning_training_detail` is not supported when reasoning_content is not a string."
                    )

                reasoning_start, reasoning_end = self.find_turn(
                    turns=turns,
                    turn_idx=index,
                    tools=tools,
                    reasoning_only=True,
                    locator=locator,
                )

                if reasoning_start != -1 and reasoning_end != -1:
                    token_offsets = self.prompter.get_offsets_for_train_detail(  # type: ignore
                        reasoning_text, reasoning_train_detail
                    )
                    LOG.debug(f"Reasoning token offsets: {token_offsets}")
                    for i, offset in enumerate(token_offsets):
                        if offset != IGNORE_TOKEN_ID and reasoning_start + i < len(
                            input_ids
                        ):
                            labels[reasoning_start + i] = input_ids[reasoning_start + i]

                LOG.debug(f"Labels after processing turn {index}: {labels}")

            # Handle special tokens (EOT and EOS)
            for token_type, find_func, train_option in [
                ("EOT", self.find_first_eot_token, self.train_on_eot),
                ("EOS", self.find_first_eos_token, self.train_on_eos),
            ]:
                token_idx = find_func(input_ids, start_idx=turn_end_idx)

                if (
                    token_idx != -1 and abs(token_idx - turn_end_idx) <= 3
                ):  # Allow for some template padding
                    # Update the last token index
                    if token_type == "EOT":  # nosec B105
                        last_eot_idx = token_idx
                    else:
                        last_eos_idx = token_idx

                    # Set labels if needed for this turn
                    if train_option == "all" or (
                        train_option == "turn" and should_train
                    ):
                        labels[token_idx] = input_ids[token_idx]
                        LOG.debug(
                            f"{token_type} token set for training at index {token_idx}"
                        )
                else:
                    LOG.debug(
                        f"{token_type} token missing after turn {turn}. {token_type.lower()}_idx: {token_idx}, turn_end_idx: {turn_end_idx}"
                    )

        # Handle 'last' option for special tokens
        for token_type, last_idx, train_option in [
            ("EOT", last_eot_idx, self.train_on_eot),
            ("EOS", last_eos_idx, self.train_on_eos),
        ]:
            if train_option == "last" and last_idx != -1:
                labels[last_idx] = input_ids[last_idx]
                LOG.debug(
                    f"Last {token_type} token set for training at index {last_idx}"
                )

        LOG.debug(f"Final labels: {labels}")

        # ``result`` already carries any processor outputs (pixel_values, image
        # grid info, etc.); just set the fields we computed locally.
        result["labels"] = labels
        result.setdefault("attention_mask", [1] * len(input_ids))
        return result

    def find_first_eos_token(self, input_ids, start_idx):
        eos_token_id = self.tokenizer.eos_token_id
        for i in range(start_idx, len(input_ids)):
            if input_ids[i] == eos_token_id:
                return i
        return -1

    def find_first_eot_token(self, input_ids, start_idx):
        """Find the first EOT token in the input_ids starting from start_idx."""
        # Use pre-cached EOT token IDs (computed once in __init__)
        for i in range(start_idx, len(input_ids)):
            if input_ids[i] in self._eot_token_ids:
                return i
        return -1

    def _log_fallback_once(self, reason: str):
        """Log why the char-space path is unavailable, once per ``num_proc`` worker."""
        seen = self.__dict__.setdefault("_logged_fallbacks", set())
        if reason not in seen:
            seen.add(reason)
            LOG.info(
                "chat_template: locating turns via the slower token-diff fallback (%s).",
                reason,
            )

    def _build_turn_locator(
        self, turns: list[dict], tools: list[dict] | None, input_ids: list[int]
    ) -> tuple[str, list[int], list[int], list[int]] | None:
        """Render and tokenize the conversation once so turns can be located in char space.

        Returns ``(rendered_text, token_starts, token_ends, input_ids)``, or ``None``
        when the render can't be trusted to line up with ``input_ids``.
        """
        if not getattr(self.tokenizer, "is_fast", False):
            self._log_fallback_once("tokenizer is not a fast tokenizer")
            return None

        full_text = self.prompter.build_prompt_text(turns, tools=tools)  # type: ignore
        if not full_text:
            self._log_fallback_once("no plain-text render (processor or empty)")
            return None

        encoded = self.tokenizer(
            full_text, add_special_tokens=False, return_offsets_mapping=True
        )
        # Spans index into input_ids, so the render must re-tokenize to it exactly.
        if list(encoded["input_ids"]) != list(input_ids):
            self._log_fallback_once("re-tokenized render does not match input_ids")
            return None

        offsets = encoded["offset_mapping"]
        return (
            full_text,
            [s for s, _ in offsets],
            [e for _, e in offsets],
            list(encoded["input_ids"]),
        )

    # Block compares keep the diff scan in C; a per-char Python loop would cost more
    # than the tokenization it saves.
    _DIFF_BLOCK = 4096

    # Two placeholders with disjoint first/last chars: a template can glue a shared
    # edge char onto one placeholder, hiding it in the diff's common prefix/suffix,
    # but the other then exposes it. The union of both spans is the true span.
    _SENTINELS = ("[[dummy_message]]", "zzdummymessagezz")

    @classmethod
    def _diff_char_span(cls, full_text: str, dummy_text: str) -> tuple[int, int]:
        """Char span of ``full_text`` that differs from ``dummy_text``.

        The suffix scan is bounded by the prefix match so the two can't overlap when
        the surrounding template repeats itself.
        """

        def prefix_len(left: str, right: str, limit: int) -> int:
            block, i = cls._DIFF_BLOCK, 0
            while i + block <= limit and left[i : i + block] == right[i : i + block]:
                i += block
            while i < limit and left[i] == right[i]:
                i += 1
            return i

        limit = min(len(full_text), len(dummy_text))
        start = prefix_len(full_text, dummy_text, limit)
        suffix = prefix_len(full_text[::-1], dummy_text[::-1], limit - start)
        return start, len(full_text) - suffix

    def _find_turn_from_text(
        self,
        turns: list[dict],
        turn_idx: int,
        content_only: bool,
        reasoning_only: bool,
        tools: list[dict] | None,
        locator: tuple[str, list[int], list[int], list[int]],
    ) -> tuple[int, int] | None:
        """Locate a turn by diffing the real render against placeholder renders.

        Every render keeps the turn at its original index, so position-dependent
        template logic (thinking stripped from non-final turns, tool-call collapsing)
        cancels out in the diff.

        Returns ``None`` to fall back to the token diff, ``(-1, -1)`` when the field
        is absent from the render, otherwise the token span.
        """
        full_text, token_starts, token_ends, locator_ids = locator

        spans = []
        for sentinel in self._SENTINELS:
            dummy_text = self._render_dummy(
                lambda dummy_turn: self.prompter.build_prompt_text(  # type: ignore
                    turns[:turn_idx] + [dummy_turn] + turns[turn_idx + 1 :],
                    tools=tools,
                ),
                turns[turn_idx],
                content_only,
                reasoning_only,
                sentinel,
            )
            if not dummy_text:
                return None
            spans.append(self._diff_char_span(full_text, dummy_text))

        # The template is identical on both sides, so a span can only come out too
        # small; the widest across edge-disjoint sentinels is the true one.
        char_start = min(start for start, _ in spans)
        char_end = max(end for _, end in spans)
        if char_end <= char_start:
            return -1, -1

        # BPE can split one char across tokens sharing an offset, so the exclusive
        # end bisects starts: bisecting ends would drop the char's trailing piece.
        start_idx = bisect_right(token_ends, char_start)
        end_idx = bisect_left(token_starts, char_end)
        if start_idx >= len(token_ends) or end_idx > len(token_ends):
            return None

        # A header added token with rstrip=True absorbs following whitespace into
        # its offset span, so a turn starting with whitespace diffs inside the
        # header's span and the header token would be trained. Skip leading added
        # tokens whose span starts before the diff, but only when the part of the
        # span inside the diff is whitespace (absorbed by rstrip): a content
        # added token with lstrip=True can also straddle the diff start, and its
        # overlap is real content that must be trained. Regular tokens are never
        # skipped, so BPE merges straddling the boundary keep their content token.
        added_token_ids = set(
            getattr(self.tokenizer, "added_tokens_decoder", None) or {}
        )
        while (
            start_idx < end_idx
            and token_starts[start_idx] < char_start
            and locator_ids[start_idx] in added_token_ids
            and not full_text[char_start : token_ends[start_idx]].strip()
        ):
            start_idx += 1

        return start_idx, end_idx

    def _find_turn_from_tokens(
        self,
        turns: list[dict],
        turn_idx: int,
        dummy_turn: dict,
        tools: list[dict] | None,
    ) -> tuple[int, int] | None:
        """Locate a turn by re-tokenizing the conversation prefix twice.

        Fallback for renders with no char offsets (processors, slow tokenizers). Costs
        a tokenization per turn and, rendering only a prefix, misses position-dependent
        template logic.
        """
        real_last_index = len(turns) - 1

        dummy_ids = _extract_input_ids(
            self.prompter.build_prompt(  # type: ignore
                turns[:turn_idx] + [dummy_turn],
                tools=tools,
                real_last_index=real_last_index,
            )
        )
        full_ids = _extract_input_ids(
            self.prompter.build_prompt(  # type: ignore
                turns[: turn_idx + 1], tools=tools, real_last_index=real_last_index
            )
        )

        if not full_ids or not dummy_ids:
            LOG.warning(f"Empty template generated for turn {turn_idx}")
            return None

        start_idx = None
        min_len = min(len(dummy_ids), len(full_ids))
        for i in range(min_len):
            if dummy_ids[i] != full_ids[i]:
                start_idx = i
                break

        if start_idx is None:
            LOG.warning(f"Could not find content start boundary for turn {turn_idx}")
            return None

        end_idx = None
        for i in range(min_len):
            dummy_pos = len(dummy_ids) - 1 - i
            full_pos = len(full_ids) - 1 - i
            if dummy_ids[dummy_pos] != full_ids[full_pos]:
                end_idx = full_pos + 1  # Add one to include the last token when slice
                break

        if end_idx is None:
            LOG.warning(f"Could not find content end boundary for turn {turn_idx}")
            return None

        return start_idx, end_idx

    def _render_dummy(
        self,
        render,
        turn: dict,
        content_only: bool,
        reasoning_only: bool,
        sentinel: str,
    ):
        """Render with a placeholder turn. Templates that raise on an assistant turn
        without reasoning get the reasoning swapped too, for every later row as well."""
        swap = getattr(self, "_dummy_swaps_thinking", False)
        try:
            return render(
                self._build_dummy_turn(
                    turn, content_only, reasoning_only, sentinel, swap
                )
            )
        except TemplateError:
            thinking_key = self.prompter.template_thinking_key
            if swap or not (thinking_key and thinking_key in turn):
                raise
        result = render(
            self._build_dummy_turn(turn, content_only, reasoning_only, sentinel, True)
        )
        self._dummy_swaps_thinking = True
        return result

    def _build_dummy_turn(
        self,
        turn: dict,
        content_only: bool,
        reasoning_only: bool,
        sentinel: str,
        swap_thinking: bool = False,
    ) -> dict:
        thinking_key = self.prompter.template_thinking_key

        if reasoning_only:
            dummy_turn = {"role": turn.get("role"), "content": turn.get("content", "")}
            if thinking_key and thinking_key in turn:
                dummy_turn[thinking_key] = sentinel
        else:
            dummy_turn = {"role": turn.get("role"), "content": sentinel}
            # Keep reasoning under content_only so the diff excludes it.
            if thinking_key and thinking_key in turn:
                if content_only:
                    dummy_turn[thinking_key] = turn[thinking_key]
                elif swap_thinking:
                    dummy_turn[thinking_key] = sentinel

        # Registry templates resolve a tool result's sender from these and raise without them.
        if turn.get("role") == "tool":
            for key in ("name", "tool_call_id"):
                if key in turn:
                    dummy_turn[key] = turn[key]
        return dummy_turn

    def find_turn(
        self,
        turns: list[dict],
        turn_idx: int,
        tools: list[dict] | None = None,
        content_only: bool = False,
        reasoning_only: bool = False,
        locator: tuple[str, list[int], list[int], list[int]] | None = None,
    ):
        """
        Locate the starting and ending indices of the specified turn in a conversation.

        Args:
            content_only: If True and the turn has reasoning_content (template_thinking_key),
                preserve reasoning_content in the dummy turn so the diff only captures the
                content field boundaries. This is needed for correct training_detail alignment
                when reasoning_content is present.
            reasoning_only: If True, preserve content in the dummy turn and replace
                reasoning_content with a dummy, so the diff only captures the
                reasoning_content field boundaries.
            locator: Prepared render from ``_build_turn_locator``. When supplied,
                boundaries are diffed in char space instead of by re-tokenizing.
        """

        if turn_idx >= len(turns):
            raise ValueError(f"Turn index {turn_idx} out of range")

        # mistral/gemma3 does not output message if it contains only system message
        if (
            turn_idx == 0
            and turns[0].get("role") == "system"
            and ("mistral" in self.tokenizer.name_or_path.lower())
        ):
            return -1, -1

        span = None
        if locator is not None:
            span = self._find_turn_from_text(
                turns, turn_idx, content_only, reasoning_only, tools, locator
            )
        if span is None:
            span = self._render_dummy(
                lambda dummy_turn: self._find_turn_from_tokens(
                    turns, turn_idx, dummy_turn, tools
                ),
                turns[turn_idx],
                content_only,
                reasoning_only,
                self._SENTINELS[0],
            )
        if span is None:
            return -1, -1

        start_idx, end_idx = span
        if start_idx == -1 or end_idx == -1:
            return -1, -1

        if end_idx < start_idx:
            LOG.warning(
                f"Content end boundary is before start boundary for turn {turn_idx}"
            )
            return -1, -1

        if end_idx == start_idx:
            LOG.warning(
                f"Content end boundary is the same as start boundary for turn {turn_idx}. This is likely an empty turn."
            )
            return -1, -1

        LOG.debug(f"Content boundaries: {start_idx}, {end_idx}")

        return start_idx, end_idx

    @staticmethod
    def _convert_content_parts(
        content,
    ) -> tuple[str, list[dict] | None] | None:
        """Convert list content to concatenated string + optional training_detail.

        When content is a list of dicts (content parts), each part can specify:
        - ``text``, ``content``, or ``value``: the text string
        - ``train`` (bool) or ``weight`` (0/1): per-part training flag

        Returns ``(concatenated_text, training_details_or_None)`` if content was
        a list, or ``None`` if content was not a list (no conversion needed).

        .. note::
            **Whitespace at part boundaries matters.** BPE tokenizers prepend
            spaces to word tokens (e.g. ``" answer"`` is one token). Always
            split BEFORE spaces::

                GOOD: ["Let me think...", " The answer is 4."]
                BAD:  ["Let me think... ", "The answer is 4."]

            Tokens that straddle a boundary are conservatively masked.
            Newlines typically merge with preceding punctuation (``":\\n"`` is
            one token), so keep newlines with the preceding part.
        """
        if not isinstance(content, list):
            return None

        text_parts: list[str] = []
        training_details: list[dict] = []
        has_explicit_training = False
        offset = 0

        for part in content:
            if isinstance(part, dict):
                # Extract text (HF uses "text", also support "content"/"value")
                text = (
                    part.get("text") or part.get("content") or part.get("value") or ""
                )
                text_parts.append(text)

                # Check for per-part training flags
                part_train = part.get("train")
                part_weight = part.get("weight")
                if part_train is not None or part_weight is not None:
                    has_explicit_training = True
                    train = (
                        part_train
                        if part_train is not None
                        else (part_weight not in (0, 0.0))
                    )
                else:
                    train = True  # default trainable, gated by turn-level should_train

                if text:
                    training_details.append(
                        {
                            "begin_offset": offset,
                            "end_offset": offset + len(text) - 1,
                            "train": train,
                        }
                    )
                    offset += len(text)

        # Warn about trailing whitespace at boundaries between parts with
        # different training flags — this almost always causes token straddling
        if has_explicit_training and len(training_details) > 1:
            for i in range(len(training_details) - 1):
                cur = training_details[i]
                nxt = training_details[i + 1]
                if cur["train"] != nxt["train"]:
                    boundary_text = text_parts[i]
                    if boundary_text and boundary_text[-1] in (" ", "\t"):
                        LOG.warning(
                            "Content part %d ends with whitespace at a train/mask boundary. "
                            "BPE tokenizers typically prepend spaces to word tokens, so "
                            "the space will merge with the next part's first word and the "
                            "resulting token will be MASKED (not trained). Move the "
                            "whitespace to the start of the next content part instead. "
                            "Part text: %r",
                            i,
                            boundary_text[-20:],
                        )

        concatenated = "".join(text_parts)
        details = training_details if has_explicit_training else None
        return concatenated, details

    def get_conversation_thread(self, prompt):
        turns = []

        messages = self._get_messages(prompt)

        possible_sys_turn = self.transform_message(messages[0])

        if (
            possible_sys_turn["role"] != "system"
            and self.prompter.field_system in prompt
        ):
            turn = {"role": "system", "content": prompt[self.prompter.field_system]}
            turns.append(turn)

        for message in messages:
            transformed_message = self.transform_message(message)

            turn = transformed_message

            training = message.get(self.prompter.message_field_training)
            training_detail = message.get(self.prompter.message_field_training_detail)
            if training is not None:
                turn["training"] = training
            if training_detail is not None:
                turn["training_detail"] = training_detail

            # Convert list content/reasoning_content to string + auto-generated
            # training_detail. See _convert_content_parts for whitespace guidance.
            content_result = self._convert_content_parts(turn.get("content"))
            if content_result is not None:
                turn["content"] = content_result[0]
                if content_result[1] is not None:
                    turn["training_detail"] = content_result[1]

            # Also convert reasoning_content (template_thinking_key) if it's a list
            thinking_key = self.prompter.template_thinking_key
            if thinking_key and thinking_key in turn:
                reasoning_result = self._convert_content_parts(turn[thinking_key])
                if reasoning_result is not None:
                    turn[thinking_key] = reasoning_result[0]
                    if reasoning_result[1] is not None:
                        turn["reasoning_training_detail"] = reasoning_result[1]

            turns.append(turn)

        self._name_tool_results(turns)

        if self.prompter.drop_system_message and turns[0]["role"] == "system":
            turns = turns[1:]

        return turns

    @staticmethod
    def _name_tool_results(turns: list[dict]) -> None:
        """Give every tool result the name of the call it answers.

        Templates that resolve a tool result's sender from a registry of earlier
        ``tool_calls`` ids see an empty registry when a turn is located by rendering
        with a placeholder assistant turn, so the name has to travel on the message.
        """
        call_names: dict[str, str] = {}
        for turn in turns:
            for call in turn.get("tool_calls") or []:
                function = call.get("function") or {}
                name = function.get("name") or call.get("name")
                if call.get("id") and name:
                    call_names[call["id"]] = name
            if turn.get("role") == "tool" and not turn.get("name"):
                tool_call_id = turn.get("tool_call_id")
                if tool_call_id and tool_call_id in call_names:
                    turn["name"] = call_names[tool_call_id]

    def transform_message(self, message: dict) -> dict:
        return transform_chat_message(
            message,
            self.prompter.message_property_mappings,
            self.prompter.roles,
            self.prompter.chat_template_msg_variables,
            split_thinking=self.split_thinking,
            template_thinking_key=self.prompter.template_thinking_key,
        )

    def _get_images(self, prompt):
        return prompt.get(self.images, None)

    def _get_tools(self, prompt) -> list[dict] | None:
        """Get tools from prompt if available."""
        return parse_tools(prompt.get(self.prompter.field_tools, None))

    def _get_messages(self, prompt):
        messages = prompt.get(self.prompter.field_messages, None)
        if messages is None:
            raise ValueError("Messages is null. Please check `field_messages`.")

        if isinstance(messages, str):
            try:
                messages = json.loads(messages)
            except json.JSONDecodeError as e:
                LOG.error(f"Error parsing messages as JSON. Error: {e}")
                raise
            assert isinstance(messages, list), (
                f"For SFT datasets that are stored in `str` format, the turns must be saved in a list of dictionaries, got {type(messages)}"
            )

            # Extra check here to make sure decoded json is a list of dicts.
            for i, message in enumerate(messages):
                assert isinstance(message, dict), (
                    f"For SFT datasets that are stored in `str` format, each turns must be saved in a dictionary, got {type(message)} for the turn {i}"
                )

        if isinstance(messages, list):
            return messages

        raise ValueError(
            "Unknown messages format. Please convert it into a list[dict].\n"
            f"Current format: {type(messages)}"
        )


class ChatEncoderStrategy(ChatTemplateStrategy):
    """Ids and labels from the tokenizer's own chat encoder (``render_tokens_and_labels``).

    The encoder tokenizes message data apart from protocol tokens, which a rendered
    template cannot reproduce, and decides which tokens are trained.
    """

    _ENCODER_KWARGS = ("enable_thinking", "reasoning_effort", "preserve_thinking")

    def __init__(
        self,
        prompter: "ChatTemplatePrompter",
        tokenizer,
        train_on_inputs: bool,
        sequence_len: int,
        roles_to_train: list[str] | None = None,
        train_on_eos: str | None = None,
        train_on_eot: str | None = None,
        eot_tokens: list[str] | None = None,
        split_thinking: bool | None = False,
        generation_tags: bool | None = None,
        encoder=None,
    ):
        PromptTokenizingStrategy.__init__(
            self, prompter, tokenizer, train_on_inputs, sequence_len
        )
        self.prompter: ChatTemplatePrompter = prompter
        self.encoder = encoder or get_chat_encoder(tokenizer)
        self.split_thinking = split_thinking
        self.images = "images"
        # No template to analyze; keep the message keys the encoder reads.
        prompter._chat_template_msg_variables = {
            "tool_calls",
            "tool_call_id",
            "reasoning_content",
            "reasoning",
            prompter.template_thinking_key,
        }

        ignored = [
            name
            for name, value, defaults in (
                ("train_on_inputs", train_on_inputs, (None, False)),
                ("roles_to_train", roles_to_train, (None, ["assistant"])),
                ("train_on_eos", train_on_eos, (None, "turn")),
                ("train_on_eot", train_on_eot, (None, "turn")),
                ("eot_tokens", eot_tokens, (None,)),
                ("generation_tags", generation_tags, (None, False)),
                ("message_field_training", prompter.message_field_training, (None,)),
                (
                    "message_field_training_detail",
                    prompter.message_field_training_detail,
                    (None,),
                ),
            )
            if value not in defaults
        ]
        ignored += [
            f"chat_template_kwargs.{key}"
            for key in prompter.chat_template_kwargs
            if key not in self._ENCODER_KWARGS
        ]
        if ignored:
            LOG.warning(
                f"{type(self.encoder).__name__} decides which tokens are trained; "
                f"ignoring {', '.join(ignored)}"
            )
        self.encoder_kwargs = {
            key: value
            for key, value in prompter.chat_template_kwargs.items()
            if key in self._ENCODER_KWARGS
        }

    def _tokenize_single_prompt(self, prompt: dict) -> Dict[str, List[int]]:
        turns = self.get_conversation_thread(prompt)
        if any(
            turn.get(key) is not None
            for turn in turns
            for key in ("training", "training_detail", "reasoning_training_detail")
        ):
            LOG.warning_once(
                f"{type(self.encoder).__name__} ignores per-turn training and "
                "training_detail"
            )
        thinking_key = self.prompter.template_thinking_key
        if thinking_key not in ("reasoning_content", "reasoning"):
            # the encoder reads reasoning only from these keys
            turns = [
                {
                    ("reasoning_content" if key == thinking_key else key): value
                    for key, value in turn.items()
                }
                for turn in turns
            ]
        input_ids, labels = self.encoder.render_tokens_and_labels(
            turns, self._get_tools(prompt), **self.encoder_kwargs
        )
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }


class MistralStrategy(ChatTemplateStrategy):
    """
    Mistral strategy for chat template.
    """

    def __init__(
        self,
        prompter: "ChatTemplatePrompter",
        tokenizer: "HFMistralTokenizer",
        train_on_inputs: bool,
        sequence_len: int,
        roles_to_train: list[str] | None = None,
        train_on_eos: str | None = None,
        train_on_eot: str | None = None,
        eot_tokens: list[str] | None = None,
        split_thinking: bool | None = False,
        generation_tags: bool | None = None,
    ):
        # Call the parent's parent __init__ (PromptTokenizingStrategy) to skip ChatTemplateStrategy's validation

        PromptTokenizingStrategy.__init__(
            self, prompter, tokenizer, train_on_inputs, sequence_len
        )
        self.prompter: ChatTemplatePrompter = prompter
        if generation_tags:
            raise ValueError(
                "generation_tags is not supported with mistral-common tokenizers"
            )
        self.generation_tags = False

        self.roles_to_train = []
        if roles_to_train:
            # map roles if exist in prompter.roles else use the role as is
            self.roles_to_train = [
                prompter.roles.get(role, role) for role in roles_to_train
            ]

        self.train_on_eos = train_on_eos
        # Backward compatibility, load from train_on_eos
        self.train_on_eot = train_on_eot if train_on_eot is not None else train_on_eos

        # Default to eos_token if eot_tokens not provided
        self.eot_tokens = []
        if eot_tokens is not None:
            self.eot_tokens = eot_tokens
        else:
            # set eot_tokens to the eos_token
            self.eot_tokens = [self.tokenizer.eos_token]

        self.split_thinking = split_thinking

        self.images = "images"

        LOG.debug(
            f"The chat template uses the following properites on the message: {self.prompter.chat_template_msg_variables}"
        )

        # Skip the validation that ChatTemplateStrategy calls
        # TODO: address this in the future with mistral-specific checks
        # self._validate_eot_and_eos_tokens()

    def find_first_eot_token(self, input_ids, start_idx):
        """Find the first EOT token in the input_ids starting from start_idx."""
        # mistral-common tokenizer does not support eot_tokens
        return self.find_first_eos_token(input_ids, start_idx)


class MistralPrompter(ChatTemplatePrompter):
    """
    Mistral prompter for chat template.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._chat_template_msg_variables = set(["tool_call_id", "name", "tool_calls"])


class StrategyLoader:
    """
    Load chat template strategy based on configuration.
    """

    def _get_strategy_cls(self, cfg):
        if cfg.tokenizer_use_mistral_common:
            return MistralStrategy

        return ChatTemplateStrategy

    def _get_prompter_cls(self, cfg):
        if cfg.tokenizer_use_mistral_common:
            return MistralPrompter

        return ChatTemplatePrompter

    def _get_strategy_params(self, cfg, ds_cfg: Dict[str, Any]):
        return {
            "train_on_inputs": cfg.train_on_inputs,
            "sequence_len": cfg.sequence_len,
            "roles_to_train": ds_cfg.get("roles_to_train", ["assistant"]),
            "train_on_eos": ds_cfg.get("train_on_eos", "turn"),
            "train_on_eot": ds_cfg.get("train_on_eot", None),
            "eot_tokens": cfg.get("eot_tokens", None),  # loads from cfg, not ds_cfg
            "split_thinking": ds_cfg.get("split_thinking", False),
            "generation_tags": ds_cfg.get("generation_tags", None),
        }

    def __call__(
        self,
        tokenizer,
        cfg,
        ds_cfg: Union[Dict[str, Any], DatasetConfig] | None = None,
        processor=None,
    ):
        if ds_cfg is None:
            dataset_config = {}
        elif isinstance(ds_cfg, BaseModel):
            dataset_config = ds_cfg.model_dump()
        else:
            dataset_config = ds_cfg

        encoder = None
        if processor is None and not cfg.tokenizer_use_mistral_common:
            encoder = get_chat_encoder(tokenizer)

        if cfg.tokenizer_use_mistral_common or encoder is not None:
            # mistral-common and chat encoders do not use this, so we pass an empty string
            chat_template_string = ""
        else:
            chat_template_string = get_chat_template_from_config(
                cfg=cfg, ds_cfg=dataset_config, tokenizer=tokenizer
            )

        if encoder is not None:
            LOG.info(f"Using the tokenizer's {type(encoder).__name__}")
            choice, _ = extract_chat_template_args(cfg=cfg, ds_cfg=dataset_config)
            if choice != "tokenizer_default":
                LOG.warning(
                    f"Ignoring chat_template: the tokenizer's {type(encoder).__name__} "
                    "renders the conversation"
                )
        else:
            LOG.info(f"Using chat template:\n---\n{chat_template_string!s}\n---")

        prompter_params = {
            "tokenizer": tokenizer,
            "chat_template": chat_template_string,
            # nested DictDefault breaks pydantic in mistral-common
            "chat_template_kwargs": DictDefault(
                cfg.get("chat_template_kwargs") or {}
            ).to_dict(),
            "message_property_mappings": dataset_config.get(
                "message_property_mappings", {}
            ),
            "message_field_training": dataset_config.get(
                "message_field_training", None
            ),
            "message_field_training_detail": dataset_config.get(
                "message_field_training_detail",
                None,
            ),
            "field_messages": dataset_config.get("field_messages", "messages"),
            "field_tools": dataset_config.get("field_tools") or "tools",
            "field_thinking": dataset_config.get("field_thinking", "reasoning_content"),
            "template_thinking_key": dataset_config.get(
                "template_thinking_key", "reasoning_content"
            ),
            "roles": dataset_config.get("roles"),
            "drop_system_message": dataset_config.get("drop_system_message", False),
            # we need to add one for detecting sequences with exceeding the `sequence_len` limit.
            "max_length": cfg.sequence_len + 1,
            "processor": processor,
        }

        strategy_params = self._get_strategy_params(cfg, dataset_config)
        strategy_cls = self._get_strategy_cls(cfg)
        prompter_cls = self._get_prompter_cls(cfg)
        if encoder is not None:
            if strategy_cls is not ChatTemplateStrategy:
                raise ValueError(
                    f"{strategy_cls.__name__} does not support a tokenizer that ships "
                    f"its own {type(encoder).__name__}"
                )
            strategy_cls = ChatEncoderStrategy
            strategy_params["encoder"] = encoder

        strategy = strategy_cls(
            prompter_cls(**prompter_params),
            tokenizer=tokenizer,
            **strategy_params,
        )

        return strategy


load = StrategyLoader()
