"""Everything axolotl's async GRPO takes from TRL, in one place.

Async GRPO extends TRL's ``AsyncGRPOTrainer`` (``trl.trainer.async_grpo_trainer``):
it subclasses TRL's trainer, rollout loop, batcher and collator, imports private
names, swaps module globals while TRL builds its trainer and dataloader, and
replaces one module function for good. All of it goes through this module, so a TRL
upgrade starts here and with ``tests/core/test_trl_compat.py``, which pins the
source of every TRL function axolotl overrides or copies and fails, naming the
function, when an upgrade changes one.
"""

from __future__ import annotations

import contextlib
import functools
import math
from importlib.metadata import version
from itertools import chain, repeat
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.chat_template_utils import add_response_schema
from trl.generation.async_vllm_client import AsyncVLLMClient
from trl.trainer import async_grpo_trainer as trainer_module
from trl.trainer.async_grpo_trainer import (
    TREE_ATTENTION,
    AsyncRolloutLoop,
    DataCollatorForRollout,
    Rollout,
    RolloutGroup,
    RolloutQueueDataset,
    RolloutSample,
    TokenBudgetBatcher,
    TrainingSequence,
    TreeRow,
    TurnRecord,
    _chain_to_sequences as chain_to_sequences,
    _EmptyIterableDataset as EmptyIterableDataset,
    _iter_vllm_named_params as iter_vllm_named_params,
    register_tree_attention,
    save_lora_adapter,
    tree_attention,
)
from trl.trainer.utils import (
    is_async_callable,
    nanmax,
    nanmin,
    pad,
    print_prompt_completions_sample,
)

from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)

# The release the overrides and copies below were written against (pyproject's pin).
TRL_VERSION = "1.19.0"

# TRL code axolotl copies, re-implements or feeds rather than subclasses; the drift
# test pins these besides every TRL method an axolotl subclass overrides.
UPSTREAM = {
    "AsyncGRPOTrainer.__init__": "built with axolotl's model, loop_cls, loop kwargs "
    "and module-global swaps (AsyncVLLMClient, WeightTransferClient)",
    "AsyncGRPOTrainer.compute_loss": "copied into AsyncGRPOLossMixin, with the "
    "loss behind loss_type",
    "AsyncGRPOTrainer.get_train_dataloader": "its RolloutQueueDataset and token "
    "allowance set-up is repeated for the trainer-scored StepPlanner",
    "AsyncGRPOTrainer._log_step_metrics": "refills the token allowance that "
    "RolloutQueueDataset spends, which the StepPlanner path shares",
    "AsyncRolloutLoop.__init__": "AxolotlRolloutLoop sets the parser state TRL reads",
    "AsyncRolloutLoop._calculate_rewards": "re-implemented by AxolotlRolloutLoop."
    "_score_group, with the reward process pool and rollout-reward column",
    "AsyncRolloutLoop._score_group": "re-implemented by AxolotlRolloutLoop with "
    "reward weights, aggregation, scale_rewards and trainer-side scoring",
    "AsyncRolloutLoop._score_loop": "re-implemented by AxolotlRolloutLoop with "
    "concurrent scoring; it keeps TRL's token-allowance accounting",
    "AsyncRolloutLoop._repeat_iterator": "AxolotlRolloutLoop records each group's row",
    "AsyncRolloutLoop.generate_one_turn": "EBFT's loop copies its request with a "
    "per-prompt budget",
    "TreeRow.pack": "packs ChainRow and ScoredRow rows; compute_loss reads its keys; "
    "pack_sequences reads its layout",
    "TreeRow._walk": "ChainRow overrides it so no sample shares a token",
    "unpad_tree": "re-implemented by tree-recurrence's tree_kwargs_from_batch, "
    "which compute_loss reads the packed tree with",
    "AsyncGRPOConfig": "its defaults are mirrored in axolotl's validation "
    "(max_staleness, weight_sync_steps, top_k with top_p/min_p), and its "
    "dispatch_batches/split_batches carry the rollout stream's stop micro-batch to "
    "every rank",
    "RolloutQueueDataset.__iter__": "its staleness rule is applied ahead of it by "
    "SampleFilterQueue, which also takes the bare group ids it would count as dropped",
    "TokenBudgetBatcher.__iter__": "re-implemented by dispatch.FreshCarry, which "
    "re-checks the sample it carries into the next micro-batch for staleness; its "
    "oversize rule is applied ahead of it by SampleFilterQueue",
    "_EpochStopCallback.on_step_end": "counts the trained and dropped groups that "
    "RolloutProgress keeps",
    "AsyncGRPOTrainer._save_checkpoint": "resumes from the trained and dropped "
    "groups that RolloutProgress keeps",
    "_TrainBeginCallback.on_train_begin": "its cold weight sync must run in "
    "WeightSyncMixin._sync_weight",
    "_iter_vllm_named_params": "walked by the out-of-place merged weight sync",
    "save_lora_adapter": "retiring an adapter relinks the adapter_model.safetensors "
    "it writes",
    "_flash_attn": "replaced by tree_flash_attn",
    "_chain_to_sequences": "used by NeMo Gym's rollout loop",
}


def check_version() -> None:
    installed = version("trl")
    if installed != TRL_VERSION:
        LOG.warning_once(
            f"Async GRPO extends trl {TRL_VERSION}'s AsyncGRPOTrainer; "
            f"trl {installed} is installed. Re-check "
            "axolotl/core/trainers/async_grpo/trl_compat.py before trusting a run."
        )


def sampler_fields(sequence: TrainingSequence) -> dict[str, Any]:
    """The ``RolloutSample`` fields TRL's ``_score_group`` derives from a
    ``TrainingSequence``'s per-token sampler record."""
    tops = sequence.sampler_logprobs
    width = max(map(len, tops), default=0)
    shape = (len(tops), width)
    return {
        "sampling_mask": sequence.sampling_mask,
        "sampler_ids": np.fromiter(
            chain.from_iterable(
                chain(top, repeat(-1, width - len(top))) for top in tops
            ),
            dtype=np.int64,
            count=shape[0] * width,
        ).reshape(shape),
        "sampler_log_probs": np.fromiter(
            chain.from_iterable(
                chain(top.values(), repeat(-math.inf, width - len(top))) for top in tops
            ),
            dtype=np.float32,
            count=shape[0] * width,
        ).reshape(shape),
    }


def unsampled_fields(n_tokens: int) -> dict[str, Any]:
    """``sampler_fields`` of ``n_tokens`` tokens the sampler recorded nothing for."""
    return {
        "sampling_mask": [[] for _ in range(n_tokens)],
        "sampler_ids": np.full((n_tokens, 0), -1, dtype=np.int64),
        "sampler_log_probs": np.full((n_tokens, 0), -math.inf, np.float32),
    }


def unsampled_sequence_fields(n_tokens: int) -> dict[str, Any]:
    """The per-token sampler record a ``TrainingSequence`` requires, empty."""
    return {
        "sampling_mask": [[] for _ in range(n_tokens)],
        "sampler_logprobs": [{} for _ in range(n_tokens)],
    }


@contextlib.contextmanager
def patched_trainer_module(**replacements):
    """Swap globals of TRL's trainer module while TRL code reads them, e.g. the
    batcher classes its ``get_train_dataloader`` instantiates."""
    originals = {name: getattr(trainer_module, name) for name in replacements}
    try:
        for name, value in replacements.items():
            setattr(trainer_module, name, value)
        yield
    finally:
        for name, value in originals.items():
            setattr(trainer_module, name, value)


_trl_flash_attn = trainer_module._flash_attn


def install_runtime_patches() -> None:
    """Replace TRL's tree attention kernel loader, read at forward time.

    Unlike the swaps in ``patched_trainer_module``, this stays installed: TRL looks
    it up while training, not while building the trainer. It falls back to TRL's
    own, so installing it twice, or for TRL's own trainer, is harmless.
    """
    trainer_module._flash_attn = tree_flash_attn


@functools.cache
def tree_flash_attn():
    """TRL's kernel (FA3, or FA4 on Blackwell), or FA2's where it cannot load: FA4's
    CuTe DSL code fails to import under nvidia-cutlass-dsl releases it was not built
    against. On Blackwell an installed flash-attn-4, built against the installed
    CuTe DSL, comes first: TRL pins a hub snapshot that, under Python 3.14's lazy
    annotations, imports fine and then fails to compile."""
    installed = _installed_flash_attn4()
    if installed is not None:
        from axolotl.monkeypatch.attention.flash_attn_4_ops import install_fa4_ops

        install_fa4_ops(installed.module)
        return installed
    try:
        kernel = _trl_flash_attn()
    except Exception as err:  # pylint: disable=broad-exception-caught
        LOG.warning(
            f"Tree attention uses flash-attn2: TRL's kernel failed to load: {err!r}"
        )
        from kernels import get_kernel

        # Same varlen API, and it aligns the causal mask bottom-right like FA3.
        from axolotl.utils.hub_kernels import kernel_pin, pin_load_kwargs

        name = "tree-attention-fallback"
        return _WideValues(
            get_kernel(kernel_pin(name).repo_id, **pin_load_kwargs(name))
        )
    if str(getattr(kernel, "__version__", "")).startswith("4."):
        # FA4's CuTe kernels register no torch op, so selective checkpointing could
        # not save tree attention and would recompute it.
        from axolotl.monkeypatch.attention.flash_attn_4_ops import install_fa4_ops

        install_fa4_ops(kernel)
    return kernel


def _installed_flash_attn4():
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10):
        return None
    try:
        import flash_attn.cute as module
    except ImportError:
        return None
    return _InstalledFlashAttn4(module)


class _InstalledFlashAttn4:
    """flash-attn-4's varlen API behind TRL's FA3-style call: its fourth positional
    argument is ``qv``, and an unbounded window side is ``None`` rather than ``-1``."""

    __version__ = "4"

    def __init__(self, module):
        self.module = module

    def flash_attn_varlen_func(
        self,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        window_size=(-1, -1),
        **kwargs,
    ):
        return self.module.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            window_size=tuple(None if side < 0 else side for side in window_size),
            **kwargs,
        )


class _WideValues:
    """FA2's varlen kernel needs values as wide as the queries, which FA3 (and
    MLA's narrower value heads) do not; pad them and cut the output back."""

    def __init__(self, kernel):
        self.kernel = kernel

    def flash_attn_varlen_func(self, query, key, value, *args, **kwargs):
        width = value.shape[-1]
        if width < query.shape[-1]:
            value = F.pad(value, (0, query.shape[-1] - width))
        out = self.kernel.flash_attn_varlen_func(query, key, value, *args, **kwargs)
        if isinstance(out, tuple):
            return (out[0][..., :width], *out[1:])
        return out[..., :width]


__all__ = [
    "TREE_ATTENTION",
    "TRL_VERSION",
    "UPSTREAM",
    "AsyncGRPOConfig",
    "AsyncGRPOTrainer",
    "AsyncRolloutLoop",
    "AsyncVLLMClient",
    "DataCollatorForRollout",
    "EmptyIterableDataset",
    "Rollout",
    "RolloutGroup",
    "RolloutQueueDataset",
    "RolloutSample",
    "TokenBudgetBatcher",
    "TrainingSequence",
    "TreeRow",
    "TurnRecord",
    "add_response_schema",
    "chain_to_sequences",
    "check_version",
    "install_runtime_patches",
    "is_async_callable",
    "iter_vllm_named_params",
    "nanmax",
    "nanmin",
    "pad",
    "patched_trainer_module",
    "print_prompt_completions_sample",
    "register_tree_attention",
    "sampler_fields",
    "save_lora_adapter",
    "trainer_module",
    "tree_attention",
    "tree_flash_attn",
    "unsampled_fields",
    "unsampled_sequence_fields",
]
