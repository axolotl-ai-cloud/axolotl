"""GRPO forwards chat_template_kwargs from the top level and the `trl:` block."""

import pytest

from axolotl.core.trainers.grpo import GRPOStrategy
from axolotl.utils.dict import DictDefault


def _cfg(top_level: dict | None, trl: dict | None) -> DictDefault:
    return DictDefault(
        {
            "rl": "grpo",
            "context_parallel_size": 1,
            "chat_template_kwargs": top_level,
            "trl": {"max_completion_length": 64, "chat_template_kwargs": trl},
        }
    )


@pytest.mark.parametrize(
    "set_kwargs",
    [
        GRPOStrategy.set_training_args_kwargs,
        GRPOStrategy.set_async_training_args_kwargs,
    ],
    ids=["sync", "async"],
)
@pytest.mark.parametrize(
    "top_level, trl, expected",
    [
        ({"enable_thinking": False}, None, {"enable_thinking": False}),
        (None, {"enable_thinking": False}, {"enable_thinking": False}),
        (
            {"enable_thinking": True, "reasoning_effort": "low"},
            {"enable_thinking": False},
            {"enable_thinking": False, "reasoning_effort": "low"},
        ),
        (None, None, None),
    ],
    ids=["top_level", "trl", "trl_overrides_top_level", "unset"],
)
def test_chat_template_kwargs_reach_grpo_config(set_kwargs, top_level, trl, expected):
    kwargs = set_kwargs(_cfg(top_level, trl))

    assert kwargs.get("chat_template_kwargs") == expected
