"""GRPO Specific Strategy for training"""

import importlib
import inspect
import os
import warnings
from typing import Any, Callable

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from trl.trainer.grpo_trainer import RewardFunc

from axolotl.core.trainers.async_grpo.config import AxolotlAsyncGRPOConfig
from axolotl.core.trainers.async_grpo.trainer import AxolotlAsyncGRPOTrainer
from axolotl.core.trainers.grpo.args import AxolotlGRPOConfig, AxolotlMOPDConfig
from axolotl.core.trainers.grpo.mopd import AxolotlMOPDTrainer, zero_reward
from axolotl.core.trainers.grpo.trainer import (
    AxolotlGRPOContextParallelTrainer,
    AxolotlGRPOSequenceParallelTrainer,  # noqa: F401  deprecated alias, kept importable
    AxolotlGRPOTrainer,
)
from axolotl.integrations.base import PluginManager
from axolotl.utils.dict import DictDefault
from axolotl.utils.logging import get_logger
from axolotl.utils.schemas.trl import TRLConfig
from axolotl.utils.schemas.vllm import VllmConfig

LOG = get_logger(__name__)


class GRPOStrategy:
    """Strategy for GRPO training"""

    @staticmethod
    def is_async(cfg: DictDefault) -> bool:
        """`trl.async_prefetch` runs on TRL's AsyncGRPOTrainer."""
        return bool(cfg.trl and cfg.trl.async_prefetch)

    @classmethod
    def get_trainer_class(
        cls,
        context_parallel: bool = False,
        async_grpo: bool = False,
        sequence_parallel: bool | None = None,
        mopd: bool = False,
    ) -> (
        type[AxolotlGRPOTrainer]
        | type[AxolotlGRPOContextParallelTrainer]
        | type[AxolotlAsyncGRPOTrainer]
    ):
        if sequence_parallel is not None:
            warnings.warn(
                "`sequence_parallel` is deprecated; use `context_parallel`",
                DeprecationWarning,
                stacklevel=2,
            )
            context_parallel = context_parallel or sequence_parallel
        if context_parallel and async_grpo:
            raise ValueError(
                "context_parallel and async_grpo cannot both be enabled. "
                "Disable one of context_parallel_size > 1 or async_prefetch."
            )
        if mopd:
            return AxolotlMOPDTrainer
        if context_parallel:
            return AxolotlGRPOContextParallelTrainer
        if async_grpo:
            return AxolotlAsyncGRPOTrainer
        return AxolotlGRPOTrainer

    @classmethod
    def get_training_args_class(
        cls, async_grpo: bool = False, mopd: bool = False
    ) -> type[AxolotlGRPOConfig] | type[AxolotlAsyncGRPOConfig]:
        if mopd:
            return AxolotlMOPDConfig
        if async_grpo:
            return AxolotlAsyncGRPOConfig
        return AxolotlGRPOConfig

    @staticmethod
    def get_vllm_kwargs(trl: TRLConfig, vllm_cfg: VllmConfig | None) -> dict[str, Any]:
        """Map `trl.vllm_*` and the `vllm:` block onto TRL's vLLM training args.

        Unset values are omitted so TRL's defaults apply (notably colocate's 0.3 GPU
        memory utilization, which leaves room for training on the shared GPU).
        """
        kwargs: dict[str, Any] = {"use_vllm": True}
        if trl.vllm_mode:
            kwargs["vllm_mode"] = trl.vllm_mode
        if trl.vllm_mode == "colocate":
            if trl.vllm_enable_sleep_mode is not None:
                kwargs["vllm_enable_sleep_mode"] = trl.vllm_enable_sleep_mode
            if vllm_cfg:
                engine_kwargs = {
                    "vllm_gpu_memory_utilization": vllm_cfg.gpu_memory_utilization,
                    "vllm_tensor_parallel_size": vllm_cfg.tensor_parallel_size,
                    "vllm_max_model_length": vllm_cfg.max_model_len,
                }
                kwargs.update({k: v for k, v in engine_kwargs.items() if v is not None})
        server_host = trl.vllm_server_host or (vllm_cfg.host if vllm_cfg else None)
        if server_host:
            kwargs["vllm_server_host"] = server_host
        server_port = trl.vllm_server_port or (vllm_cfg.port if vllm_cfg else None)
        if server_port:
            kwargs["vllm_server_port"] = server_port
        if trl.vllm_server_timeout:
            kwargs["vllm_server_timeout"] = trl.vllm_server_timeout
        return kwargs

    @classmethod
    def get_chat_template_kwargs(cls, cfg: DictDefault) -> dict[str, Any] | None:
        """Top-level `chat_template_kwargs`, overridden per key by the `trl:` block's."""
        trl_kwargs = cfg.trl.chat_template_kwargs if cfg.trl else None
        return {**(cfg.chat_template_kwargs or {}), **(trl_kwargs or {})} or None

    @classmethod
    def set_training_args_kwargs(cls, cfg: DictDefault) -> dict[str, Any]:
        grpo_args_kwargs: dict[str, Any] = {}

        if not hasattr(cfg, "trl") or not cfg.trl:
            return grpo_args_kwargs

        trl: TRLConfig = cfg.trl  # type: ignore

        if trl.use_vllm:
            grpo_args_kwargs.update(cls.get_vllm_kwargs(trl, cfg.vllm))
            if trl.vllm_guided_decoding_regex:
                # TRL >=1.7 renamed guided decoding to structured outputs.
                grpo_args_kwargs["vllm_structured_outputs_regex"] = (
                    trl.vllm_guided_decoding_regex
                )

        if trl.num_generations:
            grpo_args_kwargs["num_generations"] = trl.num_generations
        if trl.generation_batch_size is not None:
            grpo_args_kwargs["generation_batch_size"] = trl.generation_batch_size

        if trl.sync_ref_model:
            grpo_args_kwargs["sync_ref_model"] = trl.sync_ref_model

            if trl.ref_model_mixup_alpha:
                grpo_args_kwargs["ref_model_mixup_alpha"] = trl.ref_model_mixup_alpha

            if trl.ref_model_sync_steps:
                grpo_args_kwargs["ref_model_sync_steps"] = trl.ref_model_sync_steps

        grpo_args_kwargs["max_completion_length"] = trl.max_completion_length
        grpo_args_kwargs["log_completions"] = trl.log_completions
        grpo_args_kwargs["num_completions_to_print"] = trl.num_completions_to_print

        if cfg.context_parallel_size > 1:
            grpo_args_kwargs["context_parallel_size"] = cfg.context_parallel_size

        if trl.importance_sampling_level is not None:
            grpo_args_kwargs["importance_sampling_level"] = (
                trl.importance_sampling_level
            )

        if trl.reward_weights:
            grpo_args_kwargs["reward_weights"] = trl.reward_weights

        if trl.scale_rewards is not None:
            grpo_args_kwargs["scale_rewards"] = trl.scale_rewards

        if trl.loss_type is not None:
            grpo_args_kwargs["loss_type"] = trl.loss_type
        if trl.mask_truncated_completions is not None:
            grpo_args_kwargs["mask_truncated_completions"] = (
                trl.mask_truncated_completions
            )

        if trl.temperature is not None:
            grpo_args_kwargs["temperature"] = trl.temperature
        if trl.top_p is not None:
            grpo_args_kwargs["top_p"] = trl.top_p
        if trl.top_k is not None:
            grpo_args_kwargs["top_k"] = trl.top_k
        if trl.min_p is not None:
            grpo_args_kwargs["min_p"] = trl.min_p
        if trl.repetition_penalty is not None:
            grpo_args_kwargs["repetition_penalty"] = trl.repetition_penalty

        if trl.num_iterations is not None:
            grpo_args_kwargs["num_iterations"] = trl.num_iterations
        if trl.epsilon is not None:
            grpo_args_kwargs["epsilon"] = trl.epsilon
        if trl.epsilon_high is not None:
            grpo_args_kwargs["epsilon_high"] = trl.epsilon_high

        if trl.use_liger_loss is not None:
            if trl.use_liger_loss:
                LOG.warning(
                    "`trl.use_liger_loss` is deprecated by TRL and no longer selects "
                    "Liger's fused GRPO loss: GRPO scores tokens with TRL's fused LM "
                    "head, so only Liger's layer kernels apply."
                )
            grpo_args_kwargs["use_liger_kernel"] = trl.use_liger_loss

        if trl.multi_objective_aggregation is not None:
            grpo_args_kwargs["multi_objective_aggregation"] = (
                trl.multi_objective_aggregation
            )

        # Entropy regularization (TRL >= 1.8)
        if trl.entropy_coef is not None:
            grpo_args_kwargs["entropy_coef"] = trl.entropy_coef
        if trl.use_adaptive_entropy is not None:
            grpo_args_kwargs["use_adaptive_entropy"] = trl.use_adaptive_entropy
        if trl.entropy_target is not None:
            grpo_args_kwargs["entropy_target"] = trl.entropy_target
        if trl.entropy_coef_delta is not None:
            grpo_args_kwargs["entropy_coef_delta"] = trl.entropy_coef_delta
        if trl.entropy_coef_min is not None:
            grpo_args_kwargs["entropy_coef_min"] = trl.entropy_coef_min
        if trl.entropy_coef_max is not None:
            grpo_args_kwargs["entropy_coef_max"] = trl.entropy_coef_max

        # Bidirectional vLLM importance-sampling clip (TRL >= 1.6)
        if trl.vllm_importance_sampling_clip_min is not None:
            grpo_args_kwargs["vllm_importance_sampling_clip_min"] = (
                trl.vllm_importance_sampling_clip_min
            )
        if trl.vllm_importance_sampling_clip_max is not None:
            grpo_args_kwargs["vllm_importance_sampling_clip_max"] = (
                trl.vllm_importance_sampling_clip_max
            )

        if trl.log_multimodal is not None:
            grpo_args_kwargs["log_multimodal"] = trl.log_multimodal

        if trl.vllm_importance_sampling_correction is not None:
            grpo_args_kwargs["vllm_importance_sampling_correction"] = (
                trl.vllm_importance_sampling_correction
            )
        if trl.vllm_importance_sampling_mode is not None:
            grpo_args_kwargs["vllm_importance_sampling_mode"] = (
                trl.vllm_importance_sampling_mode
            )
        if trl.vllm_importance_sampling_cap is not None:
            grpo_args_kwargs["vllm_importance_sampling_cap"] = (
                trl.vllm_importance_sampling_cap
            )
        if trl.off_policy_mask_threshold is not None:
            grpo_args_kwargs["off_policy_mask_threshold"] = (
                trl.off_policy_mask_threshold
            )
        if trl.use_bias_correction_kl is not None:
            grpo_args_kwargs["use_bias_correction_kl"] = trl.use_bias_correction_kl

        if trl.vllm_merge_check_interval is not None:
            grpo_args_kwargs["vllm_merge_check_interval"] = (
                trl.vllm_merge_check_interval
            )

        chat_template_kwargs = cls.get_chat_template_kwargs(cfg)
        if chat_template_kwargs:
            grpo_args_kwargs["chat_template_kwargs"] = chat_template_kwargs

        return grpo_args_kwargs

    @classmethod
    def set_async_training_args_kwargs(cls, cfg: DictDefault) -> dict[str, Any]:
        """Map the `trl:` block onto AxolotlAsyncGRPOConfig (TRL's AsyncGRPOConfig)."""
        trl: TRLConfig = cfg.trl  # type: ignore
        vllm_cfg: VllmConfig | None = cfg.vllm
        host = trl.vllm_server_host or (vllm_cfg.host if vllm_cfg else None)
        if not host or host in ("0.0.0.0", "::"):  # nosec B104
            # A bind-all address is where the server listens, not where to reach it.
            host = "localhost"
        port = trl.vllm_server_port or (vllm_cfg.port if vllm_cfg else None) or 8000
        kwargs: dict[str, Any] = {"vllm_server_base_url": f"http://{host}:{port}"}

        scale_rewards = trl.scale_rewards
        if isinstance(scale_rewards, bool):
            scale_rewards = "group" if scale_rewards else "none"
        optional = {
            "vllm_server_timeout": trl.vllm_server_timeout,
            "num_generations": trl.num_generations,
            "max_completion_length": trl.max_completion_length,
            "temperature": trl.temperature,
            "top_p": trl.top_p,
            "top_k": trl.top_k,
            "min_p": trl.min_p,
            "chat_template_kwargs": cls.get_chat_template_kwargs(cfg),
            "loss_type": trl.loss_type,
            "epsilon": trl.epsilon,
            "epsilon_high": trl.epsilon_high,
            "log_completions": trl.log_completions,
            "num_completions_to_print": trl.num_completions_to_print,
            "weight_sync_steps": trl.weight_sync_steps,
            "max_staleness": trl.max_staleness,
            "rollout_worker_timeout": trl.rollout_worker_timeout,
            "max_tool_calling_iterations": trl.max_tool_calling_iterations,
            "router_aux_loss_coef": trl.router_aux_loss_coef,
            "max_concurrent_rollouts": trl.max_concurrent_rollouts,
            "token_budget": trl.token_budget,
            "scoring_token_budget": trl.scoring_token_budget,
            "reward_weights": trl.reward_weights,
            "multi_objective_aggregation": trl.multi_objective_aggregation,
            "scale_rewards": scale_rewards,
            "mask_truncated_completions": trl.mask_truncated_completions,
            "skip_zero_advantage_batches": trl.skip_zero_advantage_batches,
            "reward_num_workers": trl.reward_num_workers,
            "vllm_importance_sampling_mode": trl.vllm_importance_sampling_mode,
            "vllm_importance_sampling_cap": trl.vllm_importance_sampling_cap,
            "vllm_importance_sampling_clip_min": trl.vllm_importance_sampling_clip_min,
            "vllm_importance_sampling_clip_max": trl.vllm_importance_sampling_clip_max,
            "num_sampler_logprobs": trl.num_sampler_logprobs,
            "vllm_merge_check_interval": trl.vllm_merge_check_interval,
        }
        kwargs.update(
            {key: value for key, value in optional.items() if value is not None}
        )
        return kwargs

    @classmethod
    def set_trainer_args(cls, cfg: DictDefault) -> list[Any]:
        trainer_args = []
        reward_funcs = [
            cls.get_reward_func(reward_func_fqn)
            for reward_func_fqn in (cfg.trl.reward_funcs if cfg.trl else None) or []
        ]
        reward_funcs.extend(PluginManager.get_instance().get_reward_funcs(cfg))
        if reward_funcs:
            trainer_args.append(reward_funcs)
        elif cfg.mopd:
            if cfg.mopd.reward_weight:
                raise ValueError(
                    "`mopd.reward_weight > 0` requires `trl.reward_funcs`."
                )
            trainer_args.append([zero_reward])

        return trainer_args

    @classmethod
    def set_trainer_kwargs(cls, cfg: DictDefault) -> dict[str, Any]:
        trainer_kwargs = {}
        if cfg.trl and cfg.trl.reward_processing_classes:
            trainer_kwargs["reward_processing_classes"] = (
                cfg.trl.reward_processing_classes
            )
        if cfg.trl and cfg.trl.rollout_func:
            trainer_kwargs["rollout_func"] = cls.get_rollout_func(cfg.trl.rollout_func)
        if cfg.mopd:
            trainer_kwargs["mopd_config"] = cfg.mopd

        return trainer_kwargs

    @classmethod
    def get_collator(cls, *args, **kwargs):
        # No data collation is needed in GRPO, handled by trl's trainer __init__
        return None

    @classmethod
    def get_blocklist_args_kwargs(cls) -> list[str]:
        return [
            "dataset_num_proc",
            "max_length",
            "include_tokens_per_second",
            "max_prompt_length",
        ]

    @classmethod
    def get_reward_func(cls, reward_func_fqn: str) -> RewardFunc:
        """
        Returns the reward function from the given fully qualified name, or the path to the reward function model.

        Args:
            reward_func_fqn (str): Fully qualified name of the reward function (e.g. r1_grpo.gsm8k_transform),
                or a HF hub path to the reward model.

        Returns:
            A callable that accepts prompts and completions and returns rewards, or a
                path to a reward model.

        Raises:
            ValueError: If the reward function does not accept at least two arguments.
        """
        try:
            # use importlib to dynamically load the reward function from the module
            reward_func_module_name = reward_func_fqn.split(".")[-1]
            reward_func_module = importlib.import_module(
                ".".join(reward_func_fqn.split(".")[:-1])
            )
            reward_func = getattr(reward_func_module, reward_func_module_name)
            if not len(inspect.signature(reward_func).parameters) >= 2:
                raise ValueError(
                    "Reward function must accept at least two arguments: prompts: list and completions: list"
                )
            return reward_func
        except ModuleNotFoundError as exc:
            # the user has passed a string (ideally indicating the path of a reward model)
            # check if it's a local dir path and not empty dir to a reward model
            pretrained_log_msg = f"Reward function {reward_func_fqn} is a pre-trained model path - if this is unexpected, please check the reward function path."
            if os.path.isdir(reward_func_fqn) and os.listdir(reward_func_fqn):
                LOG.info(pretrained_log_msg)
                return reward_func_fqn
            try:
                snapshot_download(reward_func_fqn, repo_type="model")
                LOG.info(pretrained_log_msg)
                return reward_func_fqn
            except (HfHubHTTPError, LocalEntryNotFoundError):
                raise ValueError(
                    f"Reward function {reward_func_fqn} not found."
                ) from exc

    @classmethod
    def get_rollout_func(cls, rollout_func_fqn: str) -> Callable[..., Any]:
        """
        Returns the rollout function from the given fully qualified name.

        Args:
            rollout_func_fqn (str): Fully qualified name of the rollout function
                                    (e.g. my_module.my_rollout_func)

        Returns:
            The rollout function.
        """
        try:
            rollout_func_module_name = rollout_func_fqn.split(".")[-1]
            rollout_func_module = importlib.import_module(
                ".".join(rollout_func_fqn.split(".")[:-1])
            )
            rollout_func = getattr(rollout_func_module, rollout_func_module_name)

            if not callable(rollout_func):
                raise ValueError(
                    f"Rollout function {rollout_func_fqn} must be callable"
                )

            return rollout_func

        except ModuleNotFoundError as exc:
            raise ValueError(f"Rollout function {rollout_func_fqn} not found.") from exc
