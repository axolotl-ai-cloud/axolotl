"""
module to freeze/unfreeze parameters by name
"""

import re
from typing import Callable, List, Tuple, Union

from axolotl.utils.distributed import is_main_process
from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)

# Top-level module name prefixes that belong to vision/audio/multimodal encoders
# rather than the language backbone.  These are matched against the first component
# of each ``named_parameter`` path (e.g. "model.vision_tower." -> "vision_tower").
_MM_MODULE_PREFIXES = (
    "vision_tower",
    "vision_model",
    "vision_encoder",
    "embed_vision",
    "multi_modal_projector",
    "visual",
    "audio_tower",
    "audio_model",
    "embed_audio",
)


def freeze_mm_modules(model):
    """Freeze all vision/audio/multimodal-projector parameters.

    Iterates over ``model.named_parameters()`` and sets ``requires_grad = False``
    for any parameter whose name contains a known vision/audio module prefix.
    This is useful when fine-tuning only the language backbone of a multimodal
    model and avoids the need for ``ddp_find_unused_parameters=True``.
    """
    frozen_count = 0
    for name, param in model.named_parameters():
        # Check if any path component matches a vision/audio prefix
        parts = name.split(".")
        if any(part in _MM_MODULE_PREFIXES for part in parts):
            if param.requires_grad:
                param.requires_grad = False
                frozen_count += 1
                if is_main_process():
                    LOG.debug(f"freeze_mm_modules: froze {name}")

    if is_main_process():
        LOG.info(f"freeze_mm_modules: froze {frozen_count} vision/audio parameters")


def freeze_layers_except(model, regex_patterns, match_anywhere: bool = False):
    """
    Freezes all layers of the given model except for the layers that match given regex patterns.
    Bare periods (and already-escaped ``\\.``) are treated as literal periods so dots can
    be used naturally to separate layer names, while quantified wildcard dots
    (``.*``, ``.+``, ``.?``, ``.{m,n}``) and character classes (``[...]``) are preserved
    as standard regex constructs.

    Parameters:
    - model (nn.Module): The PyTorch model to be modified.
    - regex_patterns (list of str): List of regex patterns to match layer names to keep unfrozen.
      Note that bare dots are escaped to literal periods, whereas quantified wildcards
      like ``.*`` or ``.+`` match arbitrary characters. To match a literal period right
      before a wildcard, write ``\\..*`` or ``..*``.
      By default (``match_anywhere=False``), matching uses ``re.Pattern.match``
      (anchored at the start of the layer name); add ``$`` to match the end of the layer name.
      Set ``match_anywhere=True`` to use ``re.Pattern.search`` (matches any part of the
      layer name unless anchored with ``^`` or ``$``).
      The range pattern part is optional and it is not compiled as a regex pattern which means you must put "$" before the range pattern if you want to match the entire layer name.
      E.g., ["^model.embed_tokens.weight$[:32000]", "^model.layers.2[0-9]+.block_sparse_moe.gate.[a-z]+$"]
    - match_anywhere (bool, optional): If False (default), match from the start of the
      layer name (``re.Pattern.match``) for backward compatibility. If True, search
      anywhere in the layer name (``re.Pattern.search``).

    Returns:
    None; the model is modified in place.
    """
    if isinstance(regex_patterns, str):
        regex_patterns = [regex_patterns]

    patterns = [
        LayerNamePattern(pattern, match_anywhere=match_anywhere)
        for pattern in regex_patterns
    ]

    # Unfreeze layers that match the regex patterns
    for name, param in model.named_parameters():
        param.requires_grad = False
        unfrozen_ranges = []
        for pattern in patterns:
            if not pattern.match(name):
                continue

            param.requires_grad = True

            if pattern.range is not None:
                unfrozen_ranges.append(pattern.range)

        merged_unfrozen_ranges = _merge_ranges(unfrozen_ranges, len(param))

        if param.requires_grad and is_main_process():
            unfrozen_ranges_str = (
                f" with ranges {merged_unfrozen_ranges}"
                if merged_unfrozen_ranges
                else ""
            )
            LOG.debug(f"Unfrozen {name}{unfrozen_ranges_str}")

        if not merged_unfrozen_ranges:
            continue

        # The range list we need is actually the inverted of the merged ranges
        ranges_to_freeze = _invert_ranges(merged_unfrozen_ranges, len(param))

        param.register_hook(_create_freeze_parameters_hook(ranges_to_freeze))

    if is_main_process() and all(
        not param.requires_grad for param in model.parameters()
    ):
        LOG.warning("All parameters are frozen. Model will not be trained.")


def _invert_ranges(
    given_ranges: List[Tuple[int, int]], layer_size: int
) -> List[Tuple[int, int]]:
    """
    Inverts a list of ranges to obtain the ranges not covered by the given ranges.

    Parameters:
    - given_ranges (List[Tuple[int, int]]): List of ranges to invert. Each range is represented as a tuple of start (inclusive) and end (exclusive) indices.
    - layer_size (int): The length of the layer. E.g., len(model.layer.weight)
    Returns:
    - List[Tuple[int, int]]: List of inverted ranges, where each range is represented as a tuple of start (inclusive) and end (exclusive) indices.
    """
    if not given_ranges:
        return [(0, layer_size)]

    inverted_ranges = []
    current_start = 0

    for start, end in sorted(given_ranges):
        if start > current_start:
            inverted_ranges.append((current_start, start))
        current_start = max(current_start, end)

    # Handle the case where the last given range does not reach the end of the total_size
    if current_start < layer_size:
        inverted_ranges.append((current_start, layer_size))

    return inverted_ranges


def _merge_ranges(
    given_ranges: List[Tuple[int, Union[int, None]]], layer_size: int
) -> List[Tuple[int, int]]:
    """
    Merges overlapping ranges and sorts the given ranges.

    This function takes a list of ranges and merges any overlapping ranges. The ranges are represented
    as tuples, where the first element is the start index (inclusive) and the second element is the end
    index (exclusive). The end index can be None, indicating that the range extends to the end of the
    sequence.

    Parameters:
    - given_ranges (List[Tuple[int, int | None]]): List of ranges to merge.
    - layer_size (int): The length of the layer. E.g., len(model.layer.weight)

    Returns:
    - List[Tuple[int, int]]: List of merged ranges, as start (inclusive) and end (exclusive) indices.
    """
    # End of each range can be determined now since we have the total size
    processed_ranges = [
        (start, end if end is not None else layer_size) for start, end in given_ranges
    ]
    for start, end in processed_ranges:
        if start < 0 or end > layer_size > 0 or start >= end:
            raise ValueError(f"invalid unfreeze range: start={start}, end={end}")

    # No need to merge if there's only one or no ranges
    if len(processed_ranges) <= 1:
        return processed_ranges

    sorted_ranges = sorted(processed_ranges)

    merged_ranges = [sorted_ranges[0]]
    for start, end in sorted_ranges[1:]:
        prev_start, prev_end = merged_ranges[-1]
        if start <= prev_end:
            merged_ranges[-1] = (prev_start, max(prev_end, end))
        else:
            merged_ranges.append((start, end))

    return merged_ranges


def _create_freeze_parameters_hook(ranges_to_freeze: List[Tuple[int, int]]) -> Callable:
    """
    Create a hook to freeze parameters in specified ranges by setting their gradients to zero.

    This function takes a list of tuples representing the ranges of indices to freeze. Each tuple should contain
    two integers representing the start and end indices of the range.

    Parameters:
    - ranges_to_freeze (List[Tuple[int, int]]): Ranges of indices to freeze.

    Returns:
    - Callable: A hook function to be used with `register_hook` on parameters.

    Example usage:
    ```
    ranges_to_freeze = [(0, 10), (20, 30)]
    hook = _create_freeze_parameters_hook(ranges_to_freeze)
    model.register_hook(hook)
    ```
    """

    def freeze_parameters_hook(gradients):
        for start, end in ranges_to_freeze:
            gradients[start:end].zero_()

    return freeze_parameters_hook


_BRACE_QUANTIFIER_RE = re.compile(r"\{(?:[0-9]+(?:,[0-9]*)?|,[0-9]*)\}")
# Like `re`, an escaped `)` does not end the comment.
_COMMENT_RE = re.compile(r"\(\?#(?:\\.|[^)\\])*\)", re.DOTALL)


def _escape_literal_dots(pattern: str) -> str:
    """
    Escape unescaped literal periods in a layer-name regex pattern while preserving:
    - already-escaped sequences (e.g. ``\\.``, ``\\\\``, ``\\[``),
    - character classes ``[...]`` (where ``.`` is already literal),
    - inline comments ``(?#...)``, and
    - quantified wildcard dots (``.*``, ``.+``, ``.?``, ``.{m,n}`` and their
      non-greedy/possessive variants).
    """
    result: List[str] = []
    in_char_class = False
    char_class_start = -1
    i = 0
    n = len(pattern)

    while i < n:
        ch = pattern[i]

        if ch == "\\":
            if i + 1 < n:
                result.append(pattern[i : i + 2])
                i += 2
            else:
                result.append(ch)
                i += 1
            continue

        if in_char_class:
            result.append(ch)
            # In Python regex, a `]` immediately after `[` or `[^` is literal.
            if ch == "]" and i > char_class_start:
                in_char_class = False
            i += 1
            continue

        comment = _COMMENT_RE.match(pattern, i)
        if comment:
            result.append(comment.group())
            i = comment.end()
            continue

        if ch == "[":
            in_char_class = True
            if i + 1 < n and pattern[i + 1] == "^":
                char_class_start = i + 2
            else:
                char_class_start = i + 1
            result.append(ch)
            i += 1
            continue

        if ch == ".":
            next_idx = i + 1
            is_quantified_wildcard = next_idx < n and (
                pattern[next_idx] in "*+?"
                or _BRACE_QUANTIFIER_RE.match(pattern, next_idx) is not None
            )
            result.append("." if is_quantified_wildcard else r"\.")
            i += 1
            continue

        result.append(ch)
        i += 1

    return "".join(result)


class LayerNamePattern:
    """
    Represents a regex pattern for layer names, potentially including a parameter index range.
    """

    def __init__(self, pattern: str, match_anywhere: bool = False):
        """
        Initializes a new instance of the LayerNamePattern class.

        Parameters:
        - pattern (str): The regex pattern for layer names, potentially including a parameter index range.
        - match_anywhere (bool, optional): If False (default), use ``re.Pattern.match`` (prefix match).
          If True, use ``re.Pattern.search`` (matches anywhere in the layer name).
        """
        self.raw_pattern = pattern
        self.match_anywhere = match_anywhere
        name_pattern, self.range = self._parse_pattern(pattern)
        self.name_regex = re.compile(_escape_literal_dots(name_pattern))

    def match(self, name: str) -> bool:
        """
        Checks if the given layer name matches the regex pattern.

        Parameters:
        - name (str): The layer name to check.

        Returns:
        - bool: True if the layer name matches the pattern, False otherwise.
        """
        matcher = (
            self.name_regex.search if self.match_anywhere else self.name_regex.match
        )
        return matcher(name) is not None

    def _parse_pattern(
        self, pattern: str
    ) -> Tuple[str, Union[Tuple[int, Union[int, None]], None]]:
        """
        Extracts the range pattern from the given pattern.

        Parameters:
        - pattern (str): The pattern to extract the range from.

        Returns:
        - Tuple[str, Tuple[int, int | None] | None]: A tuple containing the regex pattern to match the layer name without the range pattern and the range of layer indices to match, if specified.
        """
        match = re.match(r"^(.+)\[([0-9]*)(?::([0-9]*))?\]$", pattern)
        if not match:
            return pattern, None

        base_pattern, start_part, end_part = match.groups()

        if end_part is None and start_part.isdecimal():
            index = int(start_part)
            return base_pattern, (index, index + 1)

        # [:end] or [start:] or [start:end]
        start = int(start_part) if start_part else 0
        end = int(end_part) if end_part else None

        if end is not None and start >= end:
            raise ValueError(
                f"Invalid range in layer name pattern: {pattern}."
                "End of range must be greater than start."
            )
        return base_pattern, (start, end)
