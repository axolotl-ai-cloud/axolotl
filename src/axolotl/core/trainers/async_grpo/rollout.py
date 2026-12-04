"""Rollout-process extensions for TRL's async GRPO rollout loop.

Everything here runs inside the CUDA-free child process TRL's
``AsyncRolloutWorker`` spawns, so it keeps its imports light.
"""

from __future__ import annotations

import asyncio
import importlib
import multiprocessing as mp
import time
import warnings
from typing import Any

import numpy as np

from axolotl.core.trainers.async_grpo.trl_compat import (
    AsyncRolloutLoop,
    Rollout,
    RolloutGroup,
    RolloutSample,
    TrainingSequence,
    is_async_callable,
    print_prompt_completions_sample,
    sampler_fields,
)
from axolotl.utils.logging import get_logger
from axolotl.utils.reward_worker import reward_worker_main

LOG = get_logger(__name__)

# Key in `RolloutSample.metrics` carrying what the trainer needs to score a sample whose
# advantage is still pending; the trainer pops it before metrics are logged.
SCORE_PAYLOAD = "_trainer_score"
# Rows a sample's group produced, in its metrics until the trainer's sample filter
# takes it out, so the filter can tell when it has seen the whole group.
GROUP_ROWS = "_group_rows"
# Each reward column's value for the sample, in its metrics until the collator takes
# it out for the ``on_rollouts_scored`` hook.
SAMPLE_REWARDS = "_rewards"


def compute_group_advantages(
    rewards_per_func: np.ndarray,
    reward_weights: np.ndarray,
    aggregation: str = "sum_then_normalize",
    scale_rewards: str = "group",
) -> tuple[np.ndarray, np.ndarray]:
    """Return the weighted rewards and the advantages of one prompt group.

    Args:
        rewards_per_func: ``(num_funcs, group_size)`` rewards, NaN where a function
            did not score a completion.
        reward_weights: ``(num_funcs,)`` weight of each reward function.
        aggregation: ``sum_then_normalize`` normalizes the weighted sum;
            ``normalize_then_sum`` (GDPO) normalizes each function within the group
            before the weighted sum.
        scale_rewards: ``group`` divides by the group's standard deviation,
            ``none`` only centers.

    A completion no function scored keeps a NaN reward and a zero advantage. A group
    whose learning signal is constant gets exactly zero advantages, so it can be
    told apart from a group that merely has small ones.
    """
    weights = reward_weights[:, None]
    unscored = np.all(np.isnan(rewards_per_func), axis=0)
    rewards = np.nansum(rewards_per_func * weights, axis=0)
    rewards[unscored] = np.nan
    advantages = np.zeros_like(rewards)
    scored = ~unscored
    if not scored.any():
        return rewards, advantages

    if aggregation == "normalize_then_sum":
        per_func = rewards_per_func[:, scored]
        with warnings.catch_warnings():
            # A function that scored none of the group yields an all-NaN row.
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(per_func, axis=1, keepdims=True)
            std = np.nanstd(per_func, axis=1, keepdims=True)
        signal = np.nansum((per_func - mean) / (std + 1e-8) * weights, axis=0)
    else:
        signal = rewards[scored]

    if np.ptp(signal) == 0:
        return rewards, advantages
    centered = signal - signal.mean()
    if scale_rewards == "group":
        centered = centered / (signal.std() + 1e-8)
    advantages[scored] = centered
    return rewards, advantages


def _round_trip(conn, message):
    conn.send(message)
    try:
        return conn.recv()
    except EOFError as error:
        raise RuntimeError("A reward worker process exited mid-call") from error


class RewardProcessPool:
    """Long-lived processes that run synchronous reward functions.

    Each call runs on a worker's main thread, so CPU-bound rewards scale past the
    GIL and ``signal.alarm`` timeouts (math_verify) stay enabled; TRL's default
    ``asyncio.to_thread`` has to switch them off.
    """

    def __init__(self, reward_funcs: list, num_workers: int):
        ctx = mp.get_context("spawn")
        # TRL starts the rollout process as a daemon, and multiprocessing refuses to
        # let a daemon start children. The workers are daemons themselves and exit on
        # EOF when this process dies, so none outlives it.
        mp.current_process()._config["daemon"] = False  # type: ignore[attr-defined]
        self._workers = []
        for _ in range(num_workers):
            parent_conn, child_conn = ctx.Pipe()
            process = ctx.Process(
                target=reward_worker_main,
                args=(child_conn, reward_funcs),
                name="grpo-reward-worker",
                daemon=True,
            )
            process.start()
            child_conn.close()
            self._workers.append((parent_conn, process))
        self._idle: asyncio.Queue | None = None

    def __len__(self) -> int:
        return len(self._workers)

    async def call(self, func_index: int, kwargs: dict[str, Any]) -> list:
        if self._idle is None:
            self._idle = asyncio.Queue()
            for worker in self._workers:
                self._idle.put_nowait(worker)
        worker = await self._idle.get()
        try:
            ok, payload = await asyncio.to_thread(
                _round_trip, worker[0], (func_index, kwargs)
            )
        finally:
            self._idle.put_nowait(worker)
        if not ok:
            raise RuntimeError(
                f"Reward function raised in a worker process:\n{payload}"
            )
        return payload

    def close(self) -> None:
        for conn, process in self._workers:
            conn.close()
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
        self._workers = []


class AxolotlRolloutLoop(AsyncRolloutLoop):
    """TRL's rollout loop with GRPOTrainer's reward options and parallel scoring.

    Reads ``reward_weights``, ``multi_objective_aggregation``, ``scale_rewards``,
    ``reward_num_workers`` and ``skip_zero_advantage_batches`` from axolotl's config.
    Subclasses that score each rollout themselves set ``_provides_rollout_reward``
    and return the reward in ``Rollout.reward``; it is scored as one more reward
    column, named ``_rollout_reward_name``, after the reward functions.

    With ``trainer_scored``, the trainer adds reward columns that need the GPU, so
    this process scores its own columns but leaves the advantage pending: samples
    carry a NaN advantage and a payload under ``SCORE_PAYLOAD`` (the group's row
    count, the columns scored here and ``_trainer_score_payload``). Otherwise, with
    ``skip_zero_advantage_batches``, a group whose every advantage is zero is not
    sent: like TRL's loop, it scores to no sample and its bare id goes on the queue.
    """

    _provides_rollout_reward: bool = False
    _tokens_per_rollout: float
    _rollout_reward_name = "rollout_reward"
    # Whether completions are sampled through TRL's `generate_one_turn`, which records
    # the candidate set top-k/top-p sampled each token from and the sampler's top
    # log-probs score centering needs. Loops that call vLLM, or an agent, themselves
    # set this to False.
    _samples_through_trl = True

    def __init__(self, config, *, trainer_scored: bool = False, **kwargs):
        self._trainer_scored = trainer_scored
        super().__init__(config, **kwargs)
        replay = self.sampling_replay  # type: ignore[has-type]
        if replay and not self._samples_through_trl:
            LOG.warning(
                f"{type(self).__name__} does not record the candidate set top_k/top_p "
                "sampled each token from, so the trainer normalizes log-probs over the "
                "whole vocabulary and the policy/sampler ratio is biased."
            )
            # TRL would otherwise require vLLM's sampling-mask route at startup.
            self.sampling_replay = False
        # TRL always ends the names with a "rollout" column for `Rollout.reward`;
        # here it exists only for loops that set that reward.
        self.reward_func_names.pop()
        if self._provides_rollout_reward:
            self.reward_func_names.append(self._rollout_reward_name)
        # `generate_one` gets only the prompt; subclasses that need the whole row
        # look it up here by group.
        self._group_rows: dict[int, dict] = {}
        num_columns = len(self.reward_func_names)
        reward_weights = None if trainer_scored else config.reward_weights
        if reward_weights is None:
            reward_weights = [1.0] * num_columns
        if len(reward_weights) != num_columns:
            raise ValueError(
                f"reward_weights has {len(reward_weights)} entries but there are "
                f"{num_columns} reward sources ({self.reward_func_names})"
            )
        self._reward_weights = np.asarray(reward_weights, dtype=float)
        self._aggregation = config.multi_objective_aggregation
        self._scale_rewards = config.scale_rewards
        self._skip_zero_advantage = config.skip_zero_advantage_batches
        # Validates the options before any rollout is generated.
        compute_group_advantages(
            np.zeros((num_columns, 1)),
            self._reward_weights,
            self._aggregation,
            self._scale_rewards,
        )
        self._reward_pool = (
            RewardProcessPool(self.reward_funcs, config.reward_num_workers)
            if config.reward_num_workers > 1 and self.reward_funcs
            else None
        )

    async def generate_one(self, prompt, tools, group_id=0) -> Rollout:
        # Overridden so that TRL's check for a reward source passes: axolotl's trainer
        # checks it, counting the trainer-side scorers TRL does not know about.
        return await super().generate_one(prompt, tools, group_id=group_id)

    def _run(self) -> None:
        try:
            super()._run()
        finally:
            if self._reward_pool is not None:
                self._reward_pool.close()

    def _repeat_iterator(self):
        for group_id, row_index, row in super()._repeat_iterator():
            if row is not None:
                self._group_rows[group_id] = row
            yield group_id, row_index, row

    def _trainer_score_payload(
        self, group: RolloutGroup, index: int, sequence: TrainingSequence
    ) -> dict[str, Any]:
        """What the trainer's scorers need for one training row of rollout ``index``."""
        return {}

    async def _call_reward_func(self, func_index: int, kwargs: dict[str, Any]):
        func = self.reward_funcs[func_index]
        if is_async_callable(func):
            return await func(**kwargs)
        if self._reward_pool is not None:
            return await self._reward_pool.call(func_index, kwargs)
        return await asyncio.to_thread(func, **kwargs)

    async def _score_loop(self, stop_event: asyncio.Event) -> None:
        # Several groups score at once with a reward process pool; TRL's loop scores
        # one at a time.
        max_concurrent = len(self._reward_pool) if self._reward_pool else 1
        tasks: set[asyncio.Task] = set()
        try:
            while not stop_event.is_set():
                self._heartbeat_value.value = time.time()
                for task in [task for task in tasks if task.done()]:
                    tasks.discard(task)
                    task.result()
                if len(tasks) >= max_concurrent:
                    await asyncio.wait(
                        tasks, timeout=0.5, return_when=asyncio.FIRST_COMPLETED
                    )
                    continue
                try:
                    group = await asyncio.wait_for(
                        self._groups_to_score.get(), timeout=0.5
                    )
                except TimeoutError:
                    continue
                if group is None:
                    break
                tasks.add(asyncio.create_task(self._score_and_push(group)))
            if tasks:
                await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()

    async def _score_and_push(self, group: RolloutGroup) -> None:
        """TRL's ``_score_loop`` body for one group, metrics and token allowance
        accounting included."""
        wait_scoring = time.monotonic() - group.queued_at
        t0 = time.monotonic()
        samples = await self._score_group(group)
        now = time.monotonic()
        self._push_metrics(
            {
                "rollout/score_s": now - t0,
                "rollout/score_wait_s": wait_scoring,
                "rollout/score_queue_size": float(self._groups_to_score.qsize()),
                "rollout/concurrency": float(self._concurrency),
                "rollout/generated_tokens_per_s": (
                    float(
                        self._total_completion_tokens - self._pushed_completion_tokens  # type: ignore[has-type]
                    ),
                    now - self._pushed_at,  # type: ignore[has-type]
                ),
            }
        )
        self._pushed_completion_tokens = self._total_completion_tokens
        self._pushed_at = now

        # The trainer logs trainer-scored completions once they have advantages.
        if self.config.log_completions and samples and not self._trainer_scored:
            print_prompt_completions_sample(
                prompts=[s.prompt for s in samples],
                completions=[s.completion for s in samples],
                rewards={"reward": [s.metrics["reward_trained"] for s in samples]},
                advantages=[s.advantage for s in samples],
                step=self._total_groups_scored,
                num_samples=self.config.num_completions_to_print,
            )
        self._total_groups_scored += 1

        for item in samples or [group.group_id]:
            self._put_in_buffer(item)
        self._rollouts_unqueued -= self.config.num_generations
        tokens = sum(
            len(seq.input_ids) for seqs in group.completions_sequences for seq in seqs
        )
        tokens /= self.config.num_generations
        self._tokens_per_rollout = (
            tokens
            if not self._tokens_per_rollout
            else 0.9 * self._tokens_per_rollout + 0.1 * tokens
        )

    async def _score_group(self, group: RolloutGroup) -> list[RolloutSample]:
        self._group_rows.pop(group.group_id, None)
        kwargs = dict(
            completions=group.completions,
            prompts=group.prompts,
            completion_ids=group.completions_ids,
            **group.reward_kwargs,
        )
        all_rewards = list(
            await asyncio.gather(
                *[
                    self._call_reward_func(index, kwargs)
                    for index in range(len(self.reward_funcs))
                ]
            )
        )
        for name, rewards in zip(self.reward_func_names, all_rewards, strict=False):
            if len(rewards) != len(group.completions):
                raise ValueError(
                    f"The reward function '{name}' returned {len(rewards)} rewards, "
                    f"but {len(group.completions)} were expected (one per completion)."
                )
        for env_type in self._env_reward_types:
            all_rewards.append(
                [
                    r[1] if (r is not None and r[0] is env_type) else None
                    for r in group.env_rewards
                ]
            )
        if self._provides_rollout_reward:
            all_rewards.append(list(group.rollout_rewards))

        rewards_per_func = np.array(
            [[np.nan if r is None else r for r in column] for column in all_rewards],
            dtype=float,
        ).reshape(len(all_rewards), len(group.completions))
        num_completions = len(group.completions_ids)
        num_distinct = len({tuple(ids) for ids in group.completions_ids})
        self._rates["completions/duplicate_frac"][0] += num_completions - num_distinct
        self._rates["completions/duplicate_frac"][1] += num_completions
        for name, func_rewards in zip(
            self.reward_func_names, rewards_per_func, strict=True
        ):
            func_scored = func_rewards[~np.isnan(func_rewards)]
            if len(func_scored):
                self._rates[f"rewards/{name}/mean"][0] += float(func_scored.sum())
                self._rates[f"rewards/{name}/mean"][1] += len(func_scored)
        if self.tools or any(group.tool_call_counts):
            self._rates["tools/call_frequency"][0] += sum(group.tool_call_counts)
            self._rates["tools/call_frequency"][1] += len(group.tool_call_counts)
            self._rates["tools/failure_frequency"][0] += sum(group.tool_failure_counts)
            self._rates["tools/failure_frequency"][1] += sum(group.tool_call_counts)
        if self._trainer_scored:
            return self._pending_samples(group, rewards_per_func)
        rewards, advantages = compute_group_advantages(
            rewards_per_func,
            self._reward_weights,
            self._aggregation,
            self._scale_rewards,
        )
        scored_rewards = rewards[~np.isnan(rewards)]
        reward_std = float(scored_rewards.std()) if scored_rewards.size else np.nan
        # TRL's names: `reward` over every scored completion, `reward_trained` (per
        # sample) over those sent to the trainer.
        zero_signal = not advantages.any()
        self._rates["reward"][0] += float(scored_rewards.sum())
        self._rates["reward"][1] += scored_rewards.size
        self._rates["frac_zero_std_groups"][0] += zero_signal
        self._rates["frac_zero_std_groups"][1] += 1
        if zero_signal and scored_rewards.size:
            self._rates["reward_zero_std_groups"][0] += float(scored_rewards.mean())
            self._rates["reward_zero_std_groups"][1] += 1
        if zero_signal and self._skip_zero_advantage:
            return []

        used_columns = ~np.all(np.isnan(rewards_per_func), axis=1)
        group_std = {
            f"rewards/{name}/group_std": float(np.nanstd(column))
            for name, column, used in zip(
                self.reward_func_names, rewards_per_func, used_columns, strict=True
            )
            if used
        }
        samples = []
        for i, (prompt, completion, sequences, advantage, reward) in enumerate(
            zip(
                group.prompts,
                group.completions,
                group.completions_sequences,
                advantages,
                rewards,
                strict=True,
            )
        ):
            metrics = {
                "reward_trained": float(reward),
                "reward_group_std": reward_std,
                **group_std,
                SAMPLE_REWARDS: dict(
                    zip(
                        self.reward_func_names,
                        rewards_per_func[:, i].tolist(),
                        strict=True,
                    )
                ),
            }
            for seq in sequences:
                samples.append(
                    self._make_sample(
                        group, prompt, completion, seq, advantage, metrics
                    )
                )
        return samples

    def _pending_samples(
        self, group: RolloutGroup, rewards_per_func: np.ndarray
    ) -> list[RolloutSample]:
        group_rows = sum(len(sequences) for sequences in group.completions_sequences)
        samples = []
        for i, (prompt, completion, sequences) in enumerate(
            zip(
                group.prompts,
                group.completions,
                group.completions_sequences,
                strict=True,
            )
        ):
            for seq in sequences:
                payload = {
                    "group_rows": group_rows,
                    "reward_names": list(self.reward_func_names),
                    "rewards": rewards_per_func[:, i].tolist(),
                    **self._trainer_score_payload(group, i, seq),
                }
                metrics = {SCORE_PAYLOAD: payload}
                samples.append(
                    self._make_sample(
                        group, prompt, completion, seq, float("nan"), metrics
                    )
                )
        return samples

    @staticmethod
    def _make_sample(
        group, prompt, completion, seq, advantage, metrics
    ) -> RolloutSample:
        group_rows = sum(len(sequences) for sequences in group.completions_sequences)
        return RolloutSample(
            prompt=prompt,
            completion=completion,
            input_ids=np.asarray(seq.input_ids, dtype=np.int64),
            completion_mask=np.asarray(seq.completion_mask, dtype=np.int64),
            old_log_probs=np.asarray(seq.old_log_probs, dtype=np.float32),
            **sampler_fields(seq),
            advantage=float(advantage),
            model_version=group.model_version,
            group_id=group.group_id,
            metrics={**metrics, GROUP_ROWS: group_rows},
        )


def resolve_rollout_loop(fqn: str) -> type[AxolotlRolloutLoop]:
    module_name, _, attr = fqn.rpartition(".")
    loop_cls = getattr(importlib.import_module(module_name), attr, None)
    if not (isinstance(loop_cls, type) and issubclass(loop_cls, AxolotlRolloutLoop)):
        raise ValueError(f"rollout_loop {fqn!r} is not an AxolotlRolloutLoop subclass")
    return loop_cls
