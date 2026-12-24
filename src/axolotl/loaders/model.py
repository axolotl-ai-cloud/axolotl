"""
Model loader class implementation for loading, configuring, and patching various models.
"""

from __future__ import annotations

import itertools
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import cached_property
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

import peft
import torch
import torch.distributed as dist
import transformers
import transformers.modeling_utils
from accelerate import init_empty_weights
from accelerate.parallelism_config import ParallelismConfig
from accelerate.utils.memory import clear_device_cache
from peft import (
    PeftConfig,
    PeftMixedModel,
    PeftModel,
    PeftModelForCausalLM,
    prepare_model_for_kbit_training,
)
from torch.distributed import DeviceMesh
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AwqConfig,
    BitsAndBytesConfig,
    GPTQConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.integrations.accelerate import expand_device_map
from transformers.integrations.deepspeed import (
    HfTrainerDeepSpeedConfig,
    is_deepspeed_zero3_enabled,
)

from axolotl.common.architectures import MOE_ARCH_BLOCK
from axolotl.integrations.base import PluginManager
from axolotl.loaders.adapter import load_adapter, read_saved_adapter_config
from axolotl.loaders.constants import MULTIMODAL_AUTO_MODEL_MAPPING
from axolotl.loaders.patch_manager import PatchManager
from axolotl.loaders.utils import (
    get_linear_embedding_layers,
    get_module_class_from_name,
    load_model_config,
    materialize_trainable_meta_params,
)
from axolotl.model_support import get_model_support, resolve_model_support
from axolotl.telemetry.errors import send_errors
from axolotl.utils.activation_checkpointing import (
    checkpointing_config,
    checkpointing_kwargs,
    enable_activation_checkpointing,
    fsdp_checkpointing_enabled,
    hf_checkpointing_enabled,
    offload_placement,
)
from axolotl.utils.bench import log_gpu_memory_usage
from axolotl.utils.dict import DictDefault
from axolotl.utils.distributed import (
    build_parallelism_config,
    get_device_count,
    get_device_type,
    init_distributed_state,
)
from axolotl.utils.fp32_norms import (
    _matches_norm_class,
    get_fp32_norm_patterns,
    tag_model_fp32_norms,
)
from axolotl.utils.logging import get_logger
from axolotl.utils.model_shard_quant import load_sharded_model_quant
from axolotl.utils.precision.fsdp2 import policy_mapping
from axolotl.utils.schemas.enums import RLType
from axolotl.utils.schemas.peft import VALUE_INDEPENDENT_LORA_INIT

if TYPE_CHECKING:
    from transformers import ProcessorMixin

LOG = get_logger(__name__)


def check_tensor_parallel_adapter_support(native_nvfp4_prepared) -> None:
    """Adapters under TP exist only for native NVFP4 bases (``torchao_tp_lora``); on a bf16
    base PEFT sizes the LoRA factors from the already-sharded weight, so every rank trains
    a different shard-local adapter and the save writes one shard.

    Takes the result of ``prepare_native_nvfp4_tp_lora`` (or a bool for the all-or-nothing
    case). A partially quantized checkpoint whose unquantized modules are still in the
    ``tp_plan`` is rejected too: those LoRA modules would get plain PEFT on a TP-sharded base.
    """
    skipped = tuple(getattr(native_nvfp4_prepared, "skipped", ()))
    if skipped:
        shown = ", ".join(skipped[:5]) + (", ..." if len(skipped) > 5 else "")
        raise ValueError(
            "tensor_parallel_size > 1 with an adapter (lora/qlora) requires every LoRA "
            "target to sit on a native NVFP4 weight; these targets are TP-sharded but not "
            f"NVFP4 (e.g. modules_to_not_convert): {shown}. Drop them from "
            "lora_target_modules or use FSDP (dp_shard_size) / context_parallel_size instead"
        )
    if native_nvfp4_prepared:
        return
    raise ValueError(
        "tensor_parallel_size > 1 with an adapter (lora/qlora) is only supported for "
        "native NVFP4 base models; use FSDP (dp_shard_size) or context_parallel_size instead"
    )


def check_tensor_parallel_rl_adapter_support(cfg) -> None:
    """DPO/IPO/KTO hand TRL the peft config and TRL wraps the already TP-sharded model, after
    the loader could install ``torchao_tp_lora``, so even an NVFP4 base ends up shard-local."""
    if not cfg.adapter or (cfg.tensor_parallel_size or 1) <= 1:
        return
    if cfg.rl in [RLType.DPO, RLType.IPO, RLType.KTO] and not cfg.merge_lora:
        raise ValueError(
            f"tensor_parallel_size > 1 with an adapter is not supported for rl: {cfg.rl}; "
            "the trainer applies PEFT to the TP-sharded model itself, so every rank would "
            "train a shard-local adapter. Use FSDP (dp_shard_size) or "
            "context_parallel_size instead"
        )


def _is_native_nvfp4_quantization_config(config) -> bool:
    quant_type = getattr(config, "quant_type", None)
    if type(quant_type).__name__ == "NVFP4WeightOnlyConfig":
        return True
    if not isinstance(config, dict):
        return False
    pending = [config]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if value.get("_type") == "NVFP4WeightOnlyConfig":
                return True
            pending.extend(value.values())
    return False


def _nf4_shape_stand_in(original):
    def forward(self, data, *args, **kwargs):
        if args or kwargs:
            return original(self, data, *args, **kwargs)
        return torch.zeros((), dtype=self.dtype, device=data.device).expand(self.shape)

    return forward


@contextmanager
def _nf4_shape_stand_ins() -> Iterator[None]:
    """Answer shape, dtype and device queries on packed weights without dequantizing.

    PEFT reads ``base_layer.weight`` around twenty times per targeted module while it
    builds the LoRA layers, and on a staged NF4 model every read dequantizes the whole
    tensor on rank zero. Nothing in that path needs the values, so hand back a
    zero-storage view of the right shape instead.

    The stand-in is installed on the parametrization classes, not their instances:
    adapter creation may deepcopy modules (``peft_layer_replication``), and a copy
    would carry an instance-level override past the end of this scope.
    """
    from axolotl.utils.nf4 import BnbNF4Parametrization, TorchaoNF4Parametrization

    originals = [
        (cls, cls.forward) for cls in (BnbNF4Parametrization, TorchaoNF4Parametrization)
    ]
    try:
        for cls, original in originals:
            cls.forward = _nf4_shape_stand_in(original)  # type: ignore[method-assign]
        yield
    finally:
        for cls, original in originals:
            cls.forward = original  # type: ignore[method-assign]


def should_convert_embedding_dtypes(cfg: DictDefault) -> bool:
    """Whether the post-quantization pass converts modules back to `torch_dtype`."""
    fsdp_enabled = cfg.fsdp_config is not None or cfg.fsdp is not None
    qlora_and_fsdp_enabled = fsdp_enabled and cfg.adapter == "qlora"
    needs_fa2_dtype = bool(cfg.adapter or fsdp_enabled)

    return bool(
        # LlamaRMSNorm layers are in fp32 after kbit_training or full finetune, so
        # we need to convert them back to fp16/bf16 for flash-attn compatibility.
        ((needs_fa2_dtype or cfg.attn_needs_dtype_cast) and not qlora_and_fsdp_enabled)
        or (
            # CCE requires embedding layers to be in fp16/bf16 for backward pass
            cfg.cut_cross_entropy
        )
    )


def should_skip_peft_embedding_upcast(cfg: DictDefault) -> bool:
    """Whether PEFT's kbit preparation should leave the embeddings alone.

    Upcasting them there is pure peak memory whenever the later conversion back to
    `torch_dtype` reverts it, so skip it then unless the user asked otherwise.
    """
    if not cfg.adapter:
        return False
    if cfg.embeddings_skip_upcast is not None:
        return bool(cfg.embeddings_skip_upcast)
    return should_convert_embedding_dtypes(cfg)


def no_split_module_classes(model) -> list[str]:
    """Module class names a device map must keep on one device (transformers stores them as a set)."""
    return sorted(getattr(model, "_no_split_modules", None) or ())


def warn_replicated_experts_under_tp(model, tp_size: int) -> bool:
    """Warn when tensor parallelism left routed experts whole on every TP rank.

    transformers 5.25 moved routed experts from the MoE TP plans to an EP plan, so
    `tensor_parallel_size` no longer shards them: the math is unchanged, but each TP
    rank holds every expert.
    """
    from torch.distributed.tensor import DTensor

    from axolotl.integrations.expert_parallel.shard import _detect_experts_modules

    replicated = sorted(
        {
            type(module).__name__
            for _, module in _detect_experts_modules(model)
            if not isinstance(module.down_proj, DTensor)
        }
    )
    if not replicated:
        return False
    LOG.warning(
        "tensor_parallel_size=%d does not shard the routed experts of %s: transformers "
        "keeps MoE experts out of tensor-parallel plans, so every TP rank holds a full "
        "copy of them (results are unaffected, memory is not saved). To split the "
        "experts across GPUs, use `expert_parallel_size` instead of tensor parallelism.",
        tp_size,
        ", ".join(replicated),
    )
    return True


class ModelLoader:
    """Manages model configuration, initialization and application of patches during
    model loading.

    This class orchestrates the entire process of loading a model from configuration to
    final preparation. It handles device mapping, quantization, attention mechanisms,
    adapter integration, and various optimizations.

    The loading process includes:
        - Loading and validating model configuration
        - Applying monkey patches for optimizations / fixes
        - Setting up device mapping (including multi-GPU configurations)
        - Configuring quantization
        - Setting attention mechanisms (Flash Attention, SDPA, etc.)
        - Loading and initializing the model
        - Applying adapters (LoRA, QLoRA, etc.)

    Attributes:
        model: The loaded model instance (available after load() is called).
        model_kwargs: Dictionary of keyword arguments passed to model initialization.
        base_model: Name or path of the base model to load.
        model_type: Type of model to load (e.g., `AutoModelForCausalLM`).
        model_config: Configuration object for the model.
        auto_model_loader: class used for loading the model (default:
            `AutoModelForCausalLM`).
    """

    use_parallel_config: bool | None = False
    parallelism_config: ParallelismConfig | None = None
    device_mesh: DeviceMesh | None = None

    @property
    def plugin_manager(self) -> PluginManager:
        return PluginManager.get_instance()

    def __init__(
        self,
        cfg: DictDefault,
        tokenizer: PreTrainedTokenizerBase,
        *,
        processor: ProcessorMixin | None = None,
        inference: bool = False,
        reference_model: bool = False,
        **kwargs,
    ):
        """Initializes the ModelLoader.

        Args:
            cfg: Configuration dictionary with model and training settings.
            tokenizer: Tokenizer instance associated with the model.
            processor: Optional processor for multimodal models. Defaults to None.
            inference: Whether the model is being loaded for inference mode. Defaults
                to False.
            reference_model: Whether this is a reference model (used in setups like DPO
                training). Defaults to False.
            **kwargs: Additional keyword arguments (ignored).
        """
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.processor = processor
        self.inference: bool = inference
        self.reference_model: bool = reference_model

        # Init model kwargs
        self.model_kwargs: dict[str, Any] = {}
        if cfg.overrides_of_model_kwargs:
            for key, val in cfg.overrides_of_model_kwargs.items():
                self.model_kwargs[key] = val

        # Init model
        self.model: PreTrainedModel | PeftModel | PeftMixedModel
        self.base_model = cfg.base_model
        self.model_type = cfg.type_of_model

        # Init model config
        self.model_config = load_model_config(cfg)
        self.auto_model_loader = AutoModelForCausalLM

        # Initialize the patch manager
        self.patch_manager = PatchManager(
            cfg=cfg,
            model_config=self.model_config,
            inference=inference,
            tokenizer=tokenizer,
            processor=self.processor,
            reference_model=reference_model,
        )

    @cached_property
    def has_flash_attn(self) -> bool:
        """Check if flash attention is installed."""
        return find_spec("flash_attn") is not None

    @property
    def is_fsdp_enabled(self):
        """Property that determines if FSDP is enabled."""
        return self.cfg.fsdp_config is not None or self.cfg.fsdp is not None

    @property
    def is_qlora_and_fsdp_enabled(self):
        """Property that determines if FSDP with QLoRA is enabled."""
        return self.is_fsdp_enabled and self.cfg.adapter == "qlora"

    @send_errors
    def load(self) -> tuple[PreTrainedModel | PeftModelForCausalLM, PeftConfig | None]:
        """Load and prepare the model with all configurations and patches.

        Returns:
            A tuple with the loaded model and its LoRA configuration (if applicable).
        """
        # Initial setup and patches
        self.patch_manager.apply_pre_model_load_patches()
        self._apply_pre_model_load_setup()

        # Build the model
        self.plugin_manager.pre_model_load(self.cfg)
        self.patch_manager.apply_post_plugin_pre_model_load_patches()

        skip_move_to_device = self._build_model()
        if getattr(self, "_native_nvfp4_zero3_loading", False):
            self.model._axolotl_native_nvfp4_zero3_dynamic_allowed = True
        from axolotl.utils.nf4_loading import nf4_phase

        staged_nf4 = getattr(self.model, "_axolotl_staged_nf4", False)
        with nf4_phase("NF4 post-load configuration", enabled=staged_nf4):
            self.patch_manager.apply_post_model_build_patches(self.model)

            self.plugin_manager.post_model_build(self.cfg, self.model)

            # Post-build model configuration
            self._apply_post_model_load_setup()

        with nf4_phase("NF4 adapter initialization", enabled=staged_nf4):
            # Load adapters (LoRA, etc.)
            self.plugin_manager.pre_lora_load(self.cfg, self.model)
            lora_config = self._load_adapters()
            self.plugin_manager.post_lora_load(self.cfg, self.model)
            self._apply_lora_merge_aware()
            self._materialize_trainable_meta_params()
            # after materialization so every rank (not just rank 0) holds its own draw
            self._reinit_lora_from_seed(lora_config)

        with nf4_phase("NF4 post-adapter configuration", enabled=staged_nf4):
            # Apply remaining patches and finalize
            self._apply_post_lora_load_setup(skip_move_to_device)
            self.patch_manager.apply_post_model_load_patches(self.model)
            self.plugin_manager.post_model_load(self.cfg, self.model)
            if (
                (self.cfg.tensor_parallel_size or 1) > 1
                and self.device_mesh is not None
                and not self.is_fsdp_enabled
                and not self.cfg.adapter
            ):
                from axolotl.monkeypatch.accelerate.tp import (
                    replicate_plain_params_for_tp,
                )

                replicate_plain_params_for_tp(self.model, self.device_mesh["tp"])
        quantizer = getattr(self.model, "hf_quantizer", None)
        if (
            self.cfg.adapter in ("lora", "qlora")
            and quantizer is not None
            and quantizer.quantization_config.quant_method == "torchao"
        ):
            from axolotl.monkeypatch.torchao_lora import (
                enable_native_nvfp4_lora_training,
            )

            enable_native_nvfp4_lora_training(self.model)
        if self.cfg.lora_fp32_gradients:
            from axolotl.utils.lora_precision import upcast_lora_parameters

            self.model._axolotl_lora_fp32_gradients = True
            if not self.cfg.deepspeed:
                upcast_lora_parameters(self.model)
        # FSDP2 needs one dtype per shard group and DeepSpeed keeps its own fp32 master copy
        if (
            not self.inference
            and self.cfg.peft_autocast_adapter_dtype is not False
            and not self.cfg.deepspeed
            and not self.is_fsdp_enabled
        ):
            from axolotl.utils.lora_precision import upcast_modules_to_save

            upcast_modules_to_save(
                self.model, get_linear_embedding_layers(self.cfg.model_config_type)
            )
        if self.cfg.fp32_norms:
            tag_model_fp32_norms(self.model, self.cfg)
        if (mapping := policy_mapping(self.cfg.fsdp_config)) is not None:
            self.model._axolotl_fsdp2_mp_policy = mapping

        return self.model, lora_config

    def _apply_pre_model_load_setup(self):
        """Apply patches and setup configurations before model loading."""
        if self.use_parallel_config is not None:
            self.use_parallel_config = (
                self.cfg.fsdp_config
                or (self.cfg.tensor_parallel_size and self.cfg.tensor_parallel_size > 1)
                or (
                    self.cfg.context_parallel_size
                    and self.cfg.context_parallel_size > 1
                )
            )

        if self.use_parallel_config:
            self._set_parallel_config()
        self._set_auto_model_loader()
        self._set_device_map_config()
        if self.cfg.revision_of_model:
            self.model_kwargs["revision"] = self.cfg.revision_of_model
        if self.cfg.use_kernels:
            self.model_kwargs["use_kernels"] = self.cfg.use_kernels
            if "allow_all_kernels" not in self.model_kwargs:
                self.model_kwargs["allow_all_kernels"] = self.cfg.use_kernels
        else:
            # from_pretrained kernelizes by default; keep hub kernels opt-in
            self.model_kwargs.setdefault("use_kernels", False)
        self._set_quantization_config()
        self._set_attention_config()
        self._check_model_requirements()

        self._patch_quantized_init()

    @staticmethod
    def _patch_quantized_init():
        from axolotl.monkeypatch.quantized_init import (
            patch_transformers_skip_quantized_init,
        )

        patch_transformers_skip_quantized_init()

    def _apply_post_model_load_setup(self):
        """Configure the model after it has been loaded."""
        # Handle PeftModel if needed
        if (
            isinstance(self.model, (peft.PeftModel, peft.PeftModelForCausalLM))
            and not self.is_qlora_and_fsdp_enabled
        ):
            self.model = self.model.merge_and_unload()

        self._configure_experts_implementation()
        self._apply_selective_checkpointing()
        self._apply_activation_checkpointing()
        self._configure_fsdp_activation_checkpointing()
        self._resize_token_embeddings()
        self._reinitialize_classification_head()
        self._adjust_model_config()
        self._configure_embedding_dtypes()
        self._configure_qat()
        log_gpu_memory_usage(LOG, "Memory usage after model load", 0)

    def _reinitialize_classification_head(self):
        """Re-init an uninitialized reward / PRM classification head.

        The ``score``/``classifier`` head is missing from a base-LM checkpoint, so
        transformers allocates it with ``torch.empty`` and is then supposed to
        initialize it. But transformers 5.8's ``_init_weights`` does
        ``init.normal_(module.weight.float(), ...)`` — the ``.float()`` copy makes
        this a no-op on a ``bfloat16`` head, leaving uninitialized memory: harmless
        zeros on some allocators, NaN/inf garbage on others (→ NaN grads, 0 loss).
        Detect that state and initialize the head ourselves.
        """
        if not (self.cfg.reward_model or self.cfg.process_reward_model):
            return

        head = getattr(self.model, "score", None) or getattr(
            self.model, "classifier", None
        )
        if not isinstance(head, torch.nn.Linear):
            return

        weight = head.weight
        # A freshly-initialized head is all-zero (benign) or garbage (huge/non-finite);
        # a head loaded from a real reward checkpoint is finite and reasonably scaled.
        looks_uninitialized = (
            not torch.isfinite(weight).all()
            or weight.abs().max() > 100
            or bool((weight == 0).all())
        )
        if not looks_uninitialized:
            return

        std = getattr(self.model.config, "initializer_range", 0.02) or 0.02
        with torch.no_grad():
            weight.normal_(mean=0.0, std=std)
            if head.bias is not None:
                head.bias.zero_()
        LOG.info(
            f"Re-initialized {type(self.model).__name__} classification head "
            f"(std={std})."
        )

    def _configure_experts_implementation(self):
        impl = self.cfg.experts_implementation
        if impl is None:
            return

        if impl in ("scattermoe", "sonicmoe"):
            model_classes = {
                type(m) for m in self.model.modules() if isinstance(m, PreTrainedModel)
            }
            if not any(cls._can_set_experts_implementation() for cls in model_classes):
                LOG.warning(
                    f"experts_implementation={impl!r} requested, but no submodule of "
                    f"{type(self.model).__name__} uses transformers' ExpertsInterface "
                    "(@use_experts_implementation). The kernel will NOT be applied; "
                    "training falls back to the model's native experts path."
                )

        self.model.set_experts_implementation(impl)

    def _selective_checkpointing_kwargs(self) -> dict | None:
        sac = checkpointing_config(self.cfg).selective
        if sac is None:
            return None
        sac_kwargs = sac if isinstance(sac, dict) else {}
        return {
            "save": sac_kwargs.get("save"),
            "save_sliding_window": bool(sac_kwargs.get("save_sliding_window")),
            "recompute_layer_types": sac_kwargs.get("recompute_layer_types"),
            "offload": offload_placement(self.cfg, "selective") == "cpu",
            "save_modules": sac_kwargs.get("save_modules"),
            "save_matmul_min_k": sac_kwargs.get("save_matmul_min_k"),
        }

    def _apply_selective_checkpointing(self):
        sac_kwargs = self._selective_checkpointing_kwargs()
        # FSDP's checkpoint wrapper takes the policy from _configure_fsdp_activation_checkpointing
        if sac_kwargs is None or fsdp_checkpointing_enabled(self.cfg):
            return

        from axolotl.monkeypatch.selective_checkpointing import (
            apply_selective_checkpointing,
        )

        apply_selective_checkpointing(self.model, **sac_kwargs)

    def _configure_fsdp_activation_checkpointing(self):
        """Attach the block's settings for FSDP2's checkpoint wrapper to the model."""
        if not fsdp_checkpointing_enabled(self.cfg):
            return
        if hasattr(self.model, "_enable_split_checkpointing"):
            raise ValueError(
                "DiffusionGemma checkpoints only its feed-forward halves through "
                "transformers' checkpointing; set activation_checkpointing.implementation: "
                "hf"
            )

        from axolotl.utils.activation_checkpointing import (
            FSDPCheckpointing,
            set_fsdp_checkpointing,
        )

        checkpoint_kwargs = dict(checkpointing_config(self.cfg).get("kwargs") or {})
        every_n_layers = checkpoint_kwargs.pop("every_n_layers", 1)
        context_fn = None
        sac_kwargs = self._selective_checkpointing_kwargs()
        if sac_kwargs is not None:
            from axolotl.monkeypatch.selective_checkpointing import (
                build_selective_checkpointing,
            )

            context_fn = build_selective_checkpointing(self.model, **sac_kwargs)
        set_fsdp_checkpointing(
            self.model,
            FSDPCheckpointing(
                context_fn=context_fn,
                checkpoint_kwargs=checkpoint_kwargs,
                every_n_layers=every_n_layers,
                offload_inputs=offload_placement(self.cfg, "hidden_states") == "cpu",
            ),
        )

    def _apply_activation_checkpointing(self):
        if (
            offload_placement(self.cfg, "hidden_states") == "cpu"
            and checkpointing_config(self.cfg).reentrant
        ):
            from axolotl.monkeypatch.activation_offload_checkpoint import (
                patch_hidden_states_offload,
            )

            patch_hidden_states_offload()

    def _resize_token_embeddings(self):
        """Resize token embeddings if needed."""
        embeddings_len = (
            math.ceil(len(self.tokenizer) / 32) * 32
            if self.cfg.resize_token_embeddings_to_32x
            else len(self.tokenizer)
        )
        if hasattr(self.model, "get_input_embeddings") and (
            self.model.get_input_embeddings().num_embeddings < embeddings_len
            or (
                self.model.get_input_embeddings().num_embeddings > embeddings_len
                and self.cfg.shrink_embeddings
            )
        ):
            resize_kwargs = {}
            if self.cfg.mean_resizing_embeddings is not None and (
                self.model_config.model_type != "llava"
            ):
                resize_kwargs["mean_resizing"] = self.cfg.mean_resizing_embeddings
            self.model.resize_token_embeddings(embeddings_len, **resize_kwargs)
        else:
            self.model.tie_weights()

    def _adjust_model_config(self):
        # enc-dec position tables are fixed at build time; raising the config desyncs them
        if (
            hasattr(self.model, "config")
            and not getattr(self.model.config, "is_encoder_decoder", False)
            and hasattr(self.model.config, "max_position_embeddings")
            and self.model.config.max_position_embeddings
            and self.cfg.sequence_len > self.model.config.max_position_embeddings
        ):
            LOG.warning(
                "increasing model.config.max_position_embeddings from "
                f"{self.model.config.max_position_embeddings} to {self.cfg.sequence_len}"
            )
            self.model.config.max_position_embeddings = self.cfg.sequence_len

        if (
            hasattr(self.model, "config")
            and hasattr(self.model.config, "bos_token_id")
            and self.model.config.bos_token_id
            and self.model.config.bos_token_id != self.tokenizer.bos_token_id
        ):
            self.model.config.bos_token_id = self.tokenizer.bos_token_id

        if (
            hasattr(self.model, "config")
            and hasattr(self.model.config, "eos_token_id")
            and self.model.config.eos_token_id
            and self.model.config.eos_token_id != self.tokenizer.eos_token_id
        ):
            if not isinstance(self.model.config.eos_token_id, list):
                self.model.config.eos_token_id = self.tokenizer.eos_token_id
            elif (
                self.tokenizer.eos_token_id is not None
                and self.tokenizer.eos_token_id not in self.model.config.eos_token_id
            ):
                self.model.config.eos_token_id = [
                    *self.model.config.eos_token_id,
                    self.tokenizer.eos_token_id,
                ]

        self._sync_generation_config_eos()

    def _sync_generation_config_eos(self):
        """Make generation stop on the tokenizer eos and the configured eot tokens."""
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is None or self.tokenizer.eos_token_id is None:
            return

        existing = generation_config.eos_token_id
        if existing is None:
            existing = []
        elif isinstance(existing, int):
            existing = [existing]
        eos_ids = list(existing)

        candidates = [self.tokenizer.eos_token_id]
        # mistral-common strategies ignore eot_tokens, so they are not trained
        if not self.cfg.tokenizer_use_mistral_common:
            for token in self.cfg.eot_tokens or []:
                token_ids = self.tokenizer.encode(token, add_special_tokens=False)
                if len(token_ids) == 1:
                    candidates.append(token_ids[0])
        for token_id in candidates:
            if token_id not in eos_ids:
                eos_ids.append(token_id)

        if eos_ids != existing:
            LOG.info(
                f"Setting generation_config.eos_token_id from "
                f"{generation_config.eos_token_id} to {eos_ids}"
            )
            generation_config.eos_token_id = (
                eos_ids[0] if len(eos_ids) == 1 else eos_ids
            )

    def _should_convert_embedding_dtypes(self) -> bool:
        """Whether the post-quantization pass converts modules back to `torch_dtype`."""
        return should_convert_embedding_dtypes(self.cfg)

    def _configure_embedding_dtypes(self):
        """Configure embedding module dtypes."""
        # Get embedding modules
        embedding_modules = get_linear_embedding_layers(self.cfg.model_config_type)

        should_convert = self._should_convert_embedding_dtypes()

        # An upcast the conversion below would immediately revert is pure peak memory:
        # the `.to()` holds an fp32 and a `torch_dtype` copy of the embeddings at once.
        upcast_embeddings = not should_convert and not (
            self.cfg.load_in_4bit and self.cfg.embeddings_skip_upcast
        )
        if upcast_embeddings or not self.is_fsdp_enabled:
            self._convert_embedding_modules_dtype(
                embedding_modules if upcast_embeddings else [],
                dist_dtype=torch.float32,
                before_kbit_train_or_finetune=True,
            )

        # Handle DeepSpeed Zero3
        if (
            is_deepspeed_zero3_enabled()
            or os.getenv("ACCELERATE_DEEPSPEED_ZERO_STAGE") == "3"
        ):
            self._set_z3_leaf_modules()

        # Apply activation checkpointing if needed
        if self.plugin_manager.is_lora_like(
            self.cfg.adapter
        ) and hf_checkpointing_enabled(self.cfg):
            enable_activation_checkpointing(self.model, checkpointing_kwargs(self.cfg))

        self._prepare_model_for_quantization()

        if should_convert:
            LOG.info("Converting modules to %s", self.cfg.torch_dtype)
            self._convert_embedding_modules_dtype(
                embedding_modules=embedding_modules,
                dist_dtype=self.cfg.torch_dtype,
                before_kbit_train_or_finetune=False,
            )

    def _configure_qat(self):
        """Configure QAT."""
        if self.cfg.qat:
            from axolotl.utils.quantization import prepare_model_for_qat

            prepare_model_for_qat(
                self.model,
                self.cfg.qat.weight_dtype,
                self.cfg.qat.group_size,
                self.cfg.qat.activation_dtype,
                self.cfg.qat.quantize_embedding,
            )

    def _reject_value_dependent_saved_adapter_init(self) -> None:
        """`check_staged_nf4` rejects value-dependent inits from the config, but PEFT re-runs
        the saved adapter's own init on load, so `lora_model_dir` can still request one."""
        if not self.cfg.lora_model_dir:
            return
        saved = read_saved_adapter_config(self.cfg.lora_model_dir, from_hub=True)
        if saved is None:
            raise ValueError(
                f"Could not read adapter_config.json for {self.cfg.lora_model_dir}, so "
                "its LoRA init cannot be checked; CPU-staged NF4 cannot resume an adapter "
                "saved with a value-dependent init."
            )
        if bool(saved.get("loftq_config")) or (
            saved.get("init_lora_weights", True) not in VALUE_INDEPENDENT_LORA_INIT
        ):
            raise ValueError(
                f"The adapter in {self.cfg.lora_model_dir} was saved with a "
                "value-dependent LoRA init "
                f"({saved.get('init_lora_weights')!r}), which CPU-staged NF4 cannot "
                "resume: PEFT re-runs that init on load and a packed base weight cannot "
                "take the residual write-back. Convert the adapter with PEFT's "
                "`path_initial_model_for_weight_conversion` before resuming."
            )

    def _load_adapters(self) -> PeftConfig | None:
        """Load LoRA or other adapters."""
        staged = getattr(self.model, "_axolotl_staged_nf4", False)
        if staged:
            self._reject_value_dependent_saved_adapter_init()
        with _nf4_shape_stand_ins() if staged else nullcontext():
            return self._build_adapters()

    def _apply_lora_merge_aware(self):
        # DPO/IPO/KTO adapters are built inside the trainer; the RL builder installs those.
        if (
            not self.cfg.lora_merge_aware
            or self.cfg.merge_lora
            or self.inference
            or self.reference_model
            or not isinstance(self.model, PeftModel)
        ):
            return
        from axolotl.monkeypatch.lora_merge_aware import configure_lora_merge_aware

        configure_lora_merge_aware(self.cfg, self.model)

    def _reinit_lora_from_seed(self, lora_config: PeftConfig | None) -> None:
        """Per-module seeded draws keep a seed's adapter init identical across parallel layouts;
        expert parallelism sizes the expert adapter locally, which would otherwise shift PEFT's
        RNG stream for every later module."""
        if (
            lora_config is None
            or self.cfg.lora_model_dir
            or getattr(lora_config, "init_lora_weights", None) is not True
        ):
            return
        from axolotl.loaders.adapter import reinit_lora_from_seed

        reinit_lora_from_seed(self.model, self._lora_init_seed())

    def _lora_init_seed(self) -> int:
        """Nothing seeds torch before model load, so an unseeded run's ``torch.initial_seed()``
        differs per process; every rank must draw the same adapter for its experts. The value
        travels through the process group's store: no collective, so no device to get wrong
        before the loader has pinned one."""
        if self.cfg.seed is not None:
            return int(self.cfg.seed)
        seed = torch.initial_seed()
        if dist.is_available() and dist.is_initialized():
            store = dist.distributed_c10d._get_default_store()
            key = "axolotl/lora_init_seed"
            if dist.get_rank() == 0:
                store.set(key, str(seed))
            seed = int(store.get(key))
        return seed

    def _build_adapters(self) -> PeftConfig | None:
        """Build the adapter, or only its config for a reference model."""
        lora_config = None
        if not self.reference_model or self.cfg.lora_model_dir:
            check_tensor_parallel_rl_adapter_support(self.cfg)
            # If we're not loading the reference model, then we're loading the model
            # for training. Then, the DPO trainer doesn't want the PEFT model loaded
            # over it, it just wants the LoRA / PEFT config.
            if (
                self.cfg.adapter
                and self.cfg.rl in [RLType.DPO, RLType.IPO, RLType.KTO]
                and not self.cfg.merge_lora
            ):
                _, lora_config = load_adapter(
                    self.model,
                    self.cfg,
                    self.cfg.adapter,
                    inference=False,
                    config_only=True,
                )
            else:
                self.model, lora_config = load_adapter(
                    self.model, self.cfg, self.cfg.adapter
                )
                if (self.cfg.tensor_parallel_size or 1) > 1:
                    from axolotl.monkeypatch.torchao_tp_lora import (
                        prepare_native_nvfp4_tp_lora,
                    )

                    prepared = prepare_native_nvfp4_tp_lora(
                        self.model,
                        merge_aware=self.cfg.get("nvfp4_merge_aware") is not False,
                    )
                    if self.cfg.adapter:
                        check_tensor_parallel_adapter_support(prepared)
                elif not self.cfg.merge_lora:
                    from axolotl.integrations.kernels.merge_aware_setup import (
                        configure_native_merge_aware,
                    )

                    configure_native_merge_aware(
                        self.cfg,
                        self.model,
                        sharded_backend=(
                            "FSDP"
                            if self.is_fsdp_enabled
                            else "DeepSpeed"
                            if self.cfg.deepspeed
                            else None
                        ),
                    )

        return lora_config

    def _materialize_trainable_meta_params(self):
        """Non-rank-0 loads onto meta and PEFT follows the base layer's device; the adapter
        draw that follows needs real storage on every rank."""
        if not (
            self.cfg.fsdp_config and self.cfg.fsdp_config.cpu_ram_efficient_loading
        ):
            return
        # staged NF4 loads on global rank 0 only, so on other nodes local rank 0 is meta too
        if getattr(self.model, "_axolotl_staged_nf4", False):
            rank = (
                dist.get_rank()
                if dist.is_initialized()
                else int(os.getenv("RANK", "0"))
            )
        else:
            rank = int(os.getenv("LOCAL_RANK", "0"))
        if rank != 0:
            materialize_trainable_meta_params(self.model)

    def _keep_no_placement_params_on_cpu(self):
        """Stop the offloaded ``_no_placement_params`` being pulled back into VRAM.

        These land in host RAM on their own (Qwen3.8-Flash-Next's n-gram table arrives as
        128 checkpoint shards that transformers concatenates on CPU) and the model gathers
        rows on whatever device the weight sits on. What drags them onto the accelerator is
        ``Accelerator.prepare_model``, which skips its ``model.to(device)`` for a quantized
        model carrying an ``hf_device_map`` but does not get one from transformers when the
        map is a single device.

        That skip is accelerate 1.13.0's ``accelerator.py`` L1824 branch shadowing the
        ``model.to(self.device)`` at L1864, so an accelerate bump that reorders the two
        silently pulls the table back into VRAM.
        ``tests/loaders/test_ple_offload_accelerate_contract.py`` fails if that happens.
        """
        suffixes = getattr(self.model, "_no_placement_params", None) or []
        targets = [
            name
            for name, param in self.model.named_parameters()
            if any(name.endswith(suffix) for suffix in suffixes)
            and param.device.type == "cpu"
        ]
        if not targets:
            LOG.warning(
                "ple_cpu_offload is set but no `_no_placement_params` of %s are in host "
                "RAM, so there is nothing to keep there.",
                self.cfg.model_config_type,
            )
            return

        if not hasattr(self.model, "hf_device_map"):
            self.model.hf_device_map = {"": int(os.environ.get("LOCAL_RANK", 0))}
        LOG.info("ple_cpu_offload: keeping %s in host RAM", ", ".join(targets))

    def _apply_post_lora_load_setup(self, skip_move_to_device: bool):
        """Apply final optimizations and patches."""
        if self.cfg.ple_cpu_offload:
            self._keep_no_placement_params_on_cpu()

        # Place model on accelerator
        if (
            self.cfg.ddp
            and not self.cfg.load_in_8bit
            and not (self.cfg.rl and self.cfg.load_in_4bit)
            and not skip_move_to_device
            # would drag the offloaded table onto the accelerator with everything else
            and not self.cfg.ple_cpu_offload
        ):
            self.model.to(f"{str(get_device_type())}:{self.cfg.local_rank}")

        if get_device_count() > 1 and int(os.getenv("WORLD_SIZE", "1")) == 1:
            self.model.is_parallelizable = True
            self.model.model_parallel = True

        if not any(
            param.requires_grad
            for _, param in self.model.named_parameters(recurse=True)
        ):
            LOG.warning("There are no parameters that require gradient updates")

        if self.cfg.flash_optimum:
            from optimum.bettertransformer import BetterTransformer

            self.model = BetterTransformer.transform(self.model)

        if self.cfg.adapter is not None:
            log_gpu_memory_usage(LOG, "after adapters", self.model.device)

        for _ in range(3):
            clear_device_cache(garbage_collection=True)

    def _set_parallel_config(self):
        """Set parallelism configuration (DP, FSDP, TP, CP) in PartialState/Accelerator"""
        parallelism_config, device_mesh = build_parallelism_config(self.cfg)
        if parallelism_config:
            self.parallelism_config = parallelism_config
            self.device_mesh = device_mesh

    def _set_auto_model_loader(self):
        """Set `self.auto_model_loader`. Defaults to `transformers.AutoModelForCausalLM`
        (set at `__init__`). Registered model profiles can select another loader;
        unregistered multimodal models use the legacy mapping.
        """
        support = get_model_support(self.model_config.model_type)
        resolved_support = (
            resolve_model_support(support) if support is not None else None
        )
        auto_model_provider = (
            resolved_support.strategies.auto_model_cls
            if resolved_support is not None
            else None
        )
        auto_model_loader = (
            auto_model_provider() if auto_model_provider is not None else None
        )
        profile_conflicts_with_multimodal_run = (
            auto_model_loader is not None
            and self.cfg.is_multimodal
            and resolved_support is not None
            and not resolved_support.is_multimodal
        )
        if profile_conflicts_with_multimodal_run:
            LOG.warning(
                "Model support for %s is not multimodal but this run is; "
                "ignoring its auto-model class %s in favor of the multimodal "
                "mapping.",
                self.model_config.model_type,
                auto_model_loader.__name__,
            )
            auto_model_loader = None
        if auto_model_loader is not None:
            self.auto_model_loader = auto_model_loader
        elif self.cfg.is_multimodal:
            auto_model_loader = MULTIMODAL_AUTO_MODEL_MAPPING.get(
                self.model_config.model_type, AutoModelForImageTextToText
            )
            # transformers' names mapping stores class names as strings
            if isinstance(auto_model_loader, str):
                auto_model_loader = AutoModelForImageTextToText
            self.auto_model_loader = auto_model_loader

    def _set_device_map_config(self):
        """Setup `device_map` according to config"""
        device_map = self.cfg.device_map
        max_memory = self.cfg.max_memory

        if self.cfg.gpu_memory_limit:
            gpu_memory_limit = (
                str(self.cfg.gpu_memory_limit) + "GiB"
                if isinstance(self.cfg.gpu_memory_limit, int)
                else self.cfg.gpu_memory_limit
            )

            max_memory = {}
            num_device = get_device_count()
            for i in range(num_device):
                max_memory[i] = gpu_memory_limit
            max_memory["cpu"] = "256GiB"  # something sufficiently large to fit anything

        if max_memory is not None:
            # Based on https://github.com/togethercomputer/OpenChatKit/blob/main/inference/bot.py
            from accelerate import infer_auto_device_map

            with init_empty_weights():
                model_canvas = self.auto_model_loader.from_config(
                    self.model_config,
                    trust_remote_code=self.cfg.trust_remote_code or False,
                )
            model_canvas.tie_weights()
            device_map = infer_auto_device_map(
                model_canvas,
                max_memory=max_memory,
                no_split_module_classes=no_split_module_classes(model_canvas),
                dtype=self.cfg.torch_dtype,
            )
            # We can discard max_memory now as we have a device map set up
            max_memory = None

        self.model_kwargs["torch_dtype"] = self.cfg.torch_dtype
        self.model_kwargs["dtype"] = self.cfg.torch_dtype

        is_ds_zero3 = is_deepspeed_zero3_enabled()

        # FSDP requires control over device placement, so don't set device_map when FSDP is enabled
        if self.is_fsdp_enabled:
            # For QLoRA + FSDP, we still need to set device_map to "auto" for proper initialization
            if self.is_qlora_and_fsdp_enabled:
                self.model_kwargs["device_map"] = {
                    "": int(os.environ.get("LOCAL_RANK", 0))
                }
            # For other FSDP cases, don't set device_map at all
        elif not is_ds_zero3:
            self.model_kwargs["device_map"] = device_map

            # quantize_moe_experts quantizes expert weights on-the-fly during loading,
            # so the actual VRAM usage is much less than bf16 estimates.
            # When device_map is "auto", accelerate's infer_auto_device_map computes
            # the device map at bf16 size (before quantization), causing it to offload
            # layers to CPU, which BnB then rejects. Force single-GPU placement to
            # prevent this. Only applies to the non-FSDP, non-ZeRO3 path (DDP/single).
            if getattr(self.cfg, "quantize_moe_experts", False) and device_map in (
                "auto",
                None,
            ):
                self.model_kwargs["device_map"] = {
                    "": int(os.environ.get("LOCAL_RANK", 0))
                }

            cur_device = get_device_type()
            if "mps" in str(cur_device):
                self.model_kwargs["device_map"] = "mps:0"
            elif "npu" in str(cur_device):
                self.model_kwargs["device_map"] = "npu:0"

            if self.cfg.ple_cpu_offload:
                self._map_no_placement_params_to_cpu()

        # TODO: can we put the reference model on it's own gpu? I think we have to move
        # logits around to calculate loss
        # if cfg.rl:
        #     if torch.cuda.device_count() > 1:
        #         if reference_model:
        #             model_kwargs["device_map"] = "cuda:" + str(
        #                 torch.cuda.current_device() + 1
        #             )
        #         else:
        #             model_kwargs["device_map"] = "cuda:" + str(torch.cuda.current_device())

    def _model_loader_class(self):
        """The class ``_build_model`` loads the model with outside its staged paths."""
        if (
            self.model_type
            and self.model_type != "AutoModelForCausalLM"
            and not self.cfg.trust_remote_code
            and not self.cfg.gptq
        ):
            # Use model type from transformers
            return getattr(transformers, self.model_type)
        # Use auto model loader (handles gptq and default cases)
        return self.auto_model_loader

    def _map_no_placement_params_to_cpu(self):
        """Leave the ``_no_placement_params`` out of a single-device map so they load into
        host RAM: transformers concatenates a sharded no-placement table on CPU, then moves
        it wherever the map places its name, and ``{"": 0}`` places every name.

        Every other module is named, all on the one device, so transformers attaches no
        dispatch hooks.
        """
        device_map = self.model_kwargs.get("device_map")
        if device_map in (None, "auto"):
            device_map = {"": int(os.environ.get("LOCAL_RANK", 0))}
        if not isinstance(device_map, dict) or set(device_map) != {""}:
            return
        device = device_map[""]
        loader_cls = self._model_loader_class()
        with init_empty_weights():
            if loader_cls is self.auto_model_loader:
                model_canvas = loader_cls.from_config(
                    self.model_config,
                    trust_remote_code=self.cfg.trust_remote_code or False,
                )
            else:
                model_canvas = loader_cls._from_config(self.model_config)
        suffixes = getattr(model_canvas, "_no_placement_params", None) or []
        skipped = {
            name
            for name, _ in model_canvas.named_parameters()
            if any(name.endswith(suffix) for suffix in suffixes)
        }
        if not skipped:
            return

        covering: dict[str, int | str] = {}

        def cover(module, prefix):
            # transformers matches map keys as unanchored prefixes, so a key such as
            # `layers.1` would also claim `layers.10.*`: never emit a prefix of a skip
            for name, child in module.named_children():
                key = prefix + name
                if any(target.startswith(key) for target in skipped):
                    cover(child, f"{key}.")
                else:
                    covering[key] = device
            for name, _ in itertools.chain(
                module.named_parameters(recurse=False),
                module.named_buffers(recurse=False),
            ):
                key = prefix + name
                if not any(target.startswith(key) for target in skipped):
                    covering[key] = device

        cover(model_canvas, "")
        names = [name for name, _ in model_canvas.named_parameters()]
        names += [name for name, _ in model_canvas.named_buffers()]
        on_cpu = {
            name
            for name, placed in expand_device_map(covering, names).items()
            if placed == "cpu"
        }
        if on_cpu != skipped:
            raise ValueError(
                f"ple_cpu_offload could not build a device map that keeps only "
                f"{sorted(skipped)} in host RAM"
            )
        self.model_kwargs["device_map"] = covering

    def _set_quantization_config(self):
        """Set up quantization config (bitsandbytes, awq, gptq, etc.)"""

        if self.cfg.model_quantization_config == "Mxfp4Config":
            from transformers import Mxfp4Config

            mxfp4_kwargs = {}
            if self.cfg.model_quantization_config_kwargs:
                mxfp4_kwargs = self.cfg.model_quantization_config_kwargs
            self.model_kwargs["quantization_config"] = Mxfp4Config(**mxfp4_kwargs)

        if self.cfg.model_quantization_config == "FineGrainedFP8Config":
            from transformers import FineGrainedFP8Config

            fp8_kwargs = {}
            if self.cfg.model_quantization_config_kwargs:
                fp8_kwargs = self.cfg.model_quantization_config_kwargs
            self.model_kwargs["quantization_config"] = FineGrainedFP8Config(
                **fp8_kwargs
            )

        if self.cfg.gptq:
            if not hasattr(self.model_config, "quantization_config"):
                LOG.warning(
                    "model config does not contain quantization_config information"
                )
            else:
                if self.cfg.gptq_disable_exllama is not None:
                    self.model_config.quantization_config["disable_exllama"] = (
                        self.cfg.gptq_disable_exllama
                    )
                self.model_kwargs["quantization_config"] = GPTQConfig(
                    **self.model_config.quantization_config
                )
        if (
            self.plugin_manager.is_lora_like(self.cfg.adapter)
            and hasattr(self.model_config, "quantization_config")
            and self.model_config.quantization_config["quant_method"]
            in ["gptq", "awq", "bitsandbytes"]
        ):
            if self.model_config.quantization_config["quant_method"] == "gptq":
                self.model_kwargs["quantization_config"] = GPTQConfig(
                    **self.model_config.quantization_config
                )
            elif self.model_config.quantization_config["quant_method"] == "awq":
                self.model_kwargs["quantization_config"] = AwqConfig(
                    **self.model_config.quantization_config
                )
            elif (
                self.model_config.quantization_config["quant_method"] == "bitsandbytes"
            ):
                self.model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    **self.model_config.quantization_config
                )
        elif (
            self.cfg.adapter != "lora"
            and self.plugin_manager.is_lora_like(self.cfg.adapter)
            and self.cfg.load_in_4bit
        ):
            bnb_config = {
                "load_in_4bit": True,
                "llm_int8_threshold": 6.0,
                "llm_int8_has_fp16_weight": False,
                "bnb_4bit_compute_dtype": self.cfg.torch_dtype,
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_quant_storage": torch.bfloat16,
            }
            if self.cfg.model_config_type in [
                "jamba",
                "qwen2_moe",
                "nemotron_h",
            ] and not (self.cfg.deepspeed or self.is_fsdp_enabled):
                # for some reason, this causes the loss to be off by an order of magnitude
                # but deepspeed needs this still in bfloat16
                bnb_config["bnb_4bit_quant_storage"] = torch.float32
            from axolotl.utils.nf4 import bnb_4bit_skip_modules

            # An explicit skip list replaces the default output-head skip.
            skip_modules = bnb_4bit_skip_modules(self.cfg.model_config_type)
            if skip_modules is not None:
                bnb_config["llm_int8_skip_modules"] = skip_modules

            if self.cfg.bnb_config_kwargs:
                bnb_config.update(self.cfg.bnb_config_kwargs)

            self.model_kwargs["quantization_config"] = BitsAndBytesConfig(
                **bnb_config,
            )
        elif self.cfg.adapter == "lora" and self.cfg.load_in_8bit:
            bnb_config = {
                "load_in_8bit": True,
            }
            # Exclude mamba blocks from int8 quantization for jamba
            if self.cfg.model_config_type == "jamba":
                bnb_config["llm_int8_skip_modules"] = ["mamba"]
            if self.cfg.model_config_type == "falcon_h1":
                # output projection cannot be quantized for Falcon-H1 models
                bnb_config["llm_int8_skip_modules"] = ["out_proj"]
            if self.cfg.model_config_type == "cohere_asr_v2":
                from axolotl.utils.nf4 import architecture_skip_modules

                bnb_config["llm_int8_skip_modules"] = list(
                    architecture_skip_modules(self.cfg.model_config_type)
                )
            self.model_kwargs["quantization_config"] = BitsAndBytesConfig(
                **bnb_config,
            )

    def _set_attention_config(self):
        # fp8 replaces sdpa post-load (load as sdpa).
        _LOAD_TIME_OVERRIDE = {"fp8": "sdpa", "varlen": "eager"}
        if self.cfg.attn_implementation:
            hf_impl = _LOAD_TIME_OVERRIDE.get(
                self.cfg.attn_implementation, self.cfg.attn_implementation
            )
            hf_impl = self._resolve_flash_attention_4(hf_impl)
            hf_impl = self._gemma4_hybrid_attention(hf_impl)
            self.model_kwargs["attn_implementation"] = hf_impl
            self.model_config._attn_implementation = hf_impl

        if self.cfg.low_cpu_mem_usage:
            self.model_kwargs["low_cpu_mem_usage"] = True

    def _gemma4_hybrid_attention(self, hf_impl):
        """Gemma 4 multimodal classes refuse flash attention; scope it to the text config."""
        if not self.cfg.gemma4_hybrid_attn_impl or self.model_config.model_type not in (
            "gemma4",
            "gemma4_unified",
        ):
            return hf_impl
        return {"": "sdpa", "text_config": hf_impl}

    def _resolve_flash_attention_4(self, hf_impl):
        """Prefer native FA4 over the FA2 path when FA4 is installed and usable.

        transformers dispatches ``flash_attention_4`` natively; ``flash_attention_2`` only
        reaches FA4 when the FA2 library is present, otherwise it resolves to an
        unregistered hub kernel. Upgrade to the native name so FA4 is actually used.
        """
        if hf_impl not in (
            "flash_attention_2",
            "flash_attention_3",
            "flash_attention_4",
        ):
            return hf_impl

        from axolotl.monkeypatch.attention.flash_attn_4 import configure_fa4, fa4_usable

        if hf_impl == "flash_attention_4":
            configure_fa4()
            return hf_impl

        # Ring attention only substitutes the `flash_attention_2` dispatch key.
        if (self.cfg.context_parallel_size or 1) > 1:
            LOG.info(
                "Not upgrading %s to Flash Attention 4: ring attention only "
                "supports the flash attention 2 backend.",
                hf_impl,
            )
            return hf_impl

        if fa4_usable(self.model_config):
            configure_fa4()
            LOG.info("Flash Attention 4 enabled (upgraded from %s).", hf_impl)
            return "flash_attention_4"
        return hf_impl

    def _check_model_requirements(self):
        if self.cfg.model_config_type in ["lfm2-vl", "lfm2"]:
            from transformers.utils.import_utils import is_causal_conv1d_available

            if is_causal_conv1d_available():
                raise ImportError(
                    "The 'causal-conv1d' package is installed but causes compatibility issues with LFM2 models. "
                    "Please uninstall it by running: `pip uninstall -y causal-conv1d`"
                )

    def _configure_zero3_memory_efficient_loading(
        self,
    ) -> HfTrainerDeepSpeedConfig | None:
        """
        Set the deepspeed config to load the model into RAM first before moving to VRAM.

        IMPORTANT
        ==========

        We need to return `hf_ds_cfg` as it needs to exist before model loading for zero3.
        HfTrainerDeepSpeedConfig is a class that is used to configure the DeepSpeed training.
        It is not passed anywhere in the model loading function, just need to exist.
        """
        hf_ds_cfg = None

        if os.getenv("ACCELERATE_DEEPSPEED_ZERO_STAGE") == "3":
            hf_ds_cfg = HfTrainerDeepSpeedConfig(self.cfg.deepspeed)
            hf_ds_cfg.fill_match(
                "train_micro_batch_size_per_gpu", self.cfg.micro_batch_size
            )
            hf_ds_cfg.fill_match(
                "gradient_accumulation_steps", self.cfg.gradient_accumulation_steps
            )
            hf_ds_cfg.fill_match(
                "train_batch_size",
                int(os.getenv("WORLD_SIZE", "1"))
                * self.cfg.micro_batch_size
                * self.cfg.gradient_accumulation_steps,
            )
            if "device_map" in self.model_kwargs:
                del self.model_kwargs["device_map"]

            transformers.modeling_utils.is_deepspeed_zero3_enabled = lambda: True
            transformers.integrations.deepspeed.is_deepspeed_zero3_enabled = lambda: (
                True
            )

        return hf_ds_cfg

    def _load_model_from_config(self, model_loader_class=None) -> PreTrainedModel:
        """
        Load model with random initialization using from_config.

        Uses the selected loader when provided; otherwise falls back to the auto loader.
        """
        loader = model_loader_class or self.auto_model_loader
        if loader in [AutoModelForCausalLM, AutoModelForImageTextToText]:
            model = loader.from_config(
                config=self.model_config,
                trust_remote_code=self.cfg.trust_remote_code or False,
            )
        else:
            model = loader(config=self.model_config)

        return model

    def _load_model_from_pretrained(self, model_loader_class=None) -> PreTrainedModel:
        """Load model from pretrained weights."""
        loader = model_loader_class or self.auto_model_loader
        kwargs = {
            "config": self.model_config,
            "trust_remote_code": self.cfg.trust_remote_code or False,
            **self.model_kwargs,
        }
        quantization_config = self.model_kwargs.get(
            "quantization_config",
            getattr(self.model_config, "quantization_config", None),
        )
        if (
            self.cfg.tensor_parallel_size or 1
        ) > 1 and _is_native_nvfp4_quantization_config(quantization_config):
            from axolotl.monkeypatch.torchao_tp import (
                native_nvfp4_tp_checkpoint_loading,
            )

            with native_nvfp4_tp_checkpoint_loading(self.device_mesh):
                return loader.from_pretrained(self.base_model, **kwargs)
        return loader.from_pretrained(self.base_model, **kwargs)

    def _build_model(self) -> bool:
        """Load model, with load strategy depending on config."""
        from axolotl.loaders.nf4 import load_nf4_model, uses_staged_nf4
        from axolotl.monkeypatch.bnb_large_tensors import patch_bnb_large_tensors

        if self.cfg.load_in_4bit:
            patch_bnb_large_tensors()
        if uses_staged_nf4(self.cfg):
            self.model_kwargs["device_map"] = {"": "cpu"}
            if self.cfg.fsdp_config:
                init_distributed_state()
            kwargs = dict(self.model_kwargs)
            kwargs["trust_remote_code"] = self.cfg.trust_remote_code or False
            self.model = load_nf4_model(
                self.auto_model_loader, self.model_config, kwargs, self.cfg
            )
            self.model._moe_experts_quantized = bool(self.cfg.quantize_moe_experts)
            if not self.cfg.fsdp_config:
                self.model.to(
                    f"{str(get_device_type())}:{int(os.environ.get('LOCAL_RANK', 0))}"
                )
            return True

        skip_move_to_device = False

        if self.cfg.tensor_parallel_size > 1:
            from transformers.distributed import DistributedConfig

            # transformers requires tp_size * fsdp_size == world_size; the data axes (dp_shard,
            # dp_replicate, cp) all count as its "fsdp" size, and TP is still applied on our mesh's
            # `tp` dim only.
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            self.model_kwargs["distributed_config"] = DistributedConfig(
                tp_size=self.cfg.tensor_parallel_size,
                tp_plan="auto",
                fsdp_size=max(1, world_size // self.cfg.tensor_parallel_size),
            )
            self.model_kwargs["device_mesh"] = self.device_mesh
            if "device_map" in self.model_kwargs:
                del self.model_kwargs["device_map"]  # not compatible with `tp_plan`
            # the TP load places shards by mesh coordinate while later index-less "cuda"
            # allocations follow the current device, which nothing else sets before training
            if torch.accelerator.is_available():
                torch.accelerator.set_device_index(int(os.environ.get("LOCAL_RANK", 0)))

        if self.is_fsdp_enabled:
            if self.cfg.fsdp_config.cpu_ram_efficient_loading:
                skip_move_to_device = True
                # transformers' non-rank-0 meta gate needs an initialized process group; the
                # mesh build normally provides one, pure EP builds no mesh (no-op if already up)
                init_distributed_state()
                # Don't delete device_map for QLoRA + FSDP - it was set correctly in
                # _set_device_map
                if (
                    "device_map" in self.model_kwargs
                    and not self.is_qlora_and_fsdp_enabled
                ):
                    del self.model_kwargs["device_map"]
            elif self.is_qlora_and_fsdp_enabled:
                skip_move_to_device = True

            if (
                self.cfg.tensor_parallel_size <= 1
                and self.cfg.fsdp_config.cpu_ram_efficient_loading
            ):
                # setting device_map for TP is not supported
                local_rank = int(os.getenv("LOCAL_RANK", "0"))
                if local_rank == 0:
                    self.model_kwargs["device_map"] = "cpu"
                else:
                    self.model_kwargs["device_map"] = "meta"

        if (
            self.is_qlora_and_fsdp_enabled
            and self.cfg.fsdp_config.cpu_ram_efficient_loading
            and (
                self.cfg.model_config_type == "dbrx"
                or self.cfg.qlora_sharded_model_loading
            )
        ):
            if self.cfg.reinit_weights:
                LOG.warning(
                    "reinit_weights is not supported with sharded quantized loading. "
                    "Loading from pretrained weights instead."
                )
            quant_storage = self.cfg.torch_dtype
            quantization_config = getattr(
                self.model_config, "quantization_config", None
            )
            quantization_config = (
                quantization_config or self.model_kwargs["quantization_config"]
            )
            self.model = load_sharded_model_quant(
                self.base_model,
                self.model_config,
                self.cfg,
                quant_storage=quant_storage,
                quantization_config=quantization_config,
            )
            skip_move_to_device = True
        else:
            # Transformers stores only a weakref, so keep this local through from_pretrained.
            _ = self._configure_zero3_memory_efficient_loading()
            self._native_nvfp4_zero3_loading = _ is not None

            model_loader_class = self._model_loader_class()

            self.model_kwargs["dtype"] = self.model_kwargs["torch_dtype"]
            if self.cfg.reinit_weights:
                self.model = self._load_model_from_config(model_loader_class)
            else:
                self.model = self._load_model_from_pretrained(model_loader_class)

        if self.cfg.use_onebitllms:
            try:
                from onebitllms import replace_linear_with_bitnet_linear
            except ImportError as exc:
                raise ImportError(
                    "The 'onebitllms' package is required for use_onebitllms. "
                    "Install it with: `uv pip install onebitllms`"
                ) from exc

            self.model = replace_linear_with_bitnet_linear(self.model)

        if is_deepspeed_zero3_enabled():
            skip_move_to_device = True

        if self.cfg.tensor_parallel_size > 1:
            # workaround for upstream 4.54.0 not setting _tp_size or _device_mesh
            # TODO(wing): remove once 4.54.1 is released
            if self.model._tp_size != self.cfg.tensor_parallel_size:
                self.model._tp_size = self.cfg.tensor_parallel_size
                self.model._device_mesh = self.model_kwargs["device_mesh"]
            warn_replicated_experts_under_tp(self.model, self.cfg.tensor_parallel_size)

        if self.cfg.experimental_skip_move_to_device is not None:
            skip_move_to_device = self.cfg.experimental_skip_move_to_device

        return skip_move_to_device

    def _set_z3_leaf_modules(self):
        from deepspeed.utils import set_z3_leaf_modules

        moe_type = self.cfg.model_config_type_text or self.cfg.model_config_type
        if moe_type in MOE_ARCH_BLOCK:
            moe_blocks = MOE_ARCH_BLOCK[moe_type]
            moe_blocks = [moe_blocks] if isinstance(moe_blocks, str) else moe_blocks
            set_z3_leaf_modules(
                self.model,
                [
                    get_module_class_from_name(self.model, module_name)
                    for module_name in moe_blocks
                ],
            )

    def _prepare_model_for_quantization(self):
        """Prepare loaded model for quantization."""
        skip_prepare_model_for_kbit_training = False
        if self.cfg.model_config_type == "qwen" and self.cfg.adapter == "lora":
            # Qwen doesn't play nicely with LoRA if this is enabled
            skip_prepare_model_for_kbit_training = True

        loftq_bits = (
            self.cfg.peft
            and self.cfg.peft.loftq_config
            and self.cfg.peft.loftq_config.loftq_bits
        )
        if self.cfg.adapter == "lora" and loftq_bits:
            skip_prepare_model_for_kbit_training = True

        if (
            self.is_qlora_and_fsdp_enabled
            or (self.is_fsdp_enabled and self.cfg.fsdp_config.cpu_ram_efficient_loading)
            or is_deepspeed_zero3_enabled()
        ):
            # Make sure everything is in the same dtype
            skip_prepare_model_for_kbit_training = True

        if getattr(self.model, "_moe_experts_quantized", False) or getattr(
            self.model, "_axolotl_staged_nf4", False
        ):
            # Parametrized expert tensors dequantize on access — would OOM.
            skip_prepare_model_for_kbit_training = True

        if (
            not skip_prepare_model_for_kbit_training
            and self.plugin_manager.is_lora_like(self.cfg.adapter)
            and (self.cfg.load_in_8bit or self.cfg.load_in_4bit)
        ):
            LOG.info("converting PEFT model w/ prepare_model_for_kbit_training")
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=hf_checkpointing_enabled(self.cfg),
            )

    def _convert_embedding_modules_dtype(
        self,
        embedding_modules: list[str],
        dist_dtype: torch.dtype,
        before_kbit_train_or_finetune: bool,
    ):
        dest = {"dtype": dist_dtype}
        if self.cfg.lora_on_cpu:
            dest["device"] = "cpu"
        fp32_norm_patterns = get_fp32_norm_patterns(self.cfg)
        for name, module in self.model.named_modules():
            if fp32_norm_patterns and _matches_norm_class(module, fp32_norm_patterns):
                module.to(torch.float32)
            elif "norm" in name:
                module.to(dist_dtype)
            if before_kbit_train_or_finetune:
                if name.endswith(".gate"):
                    module.to(dist_dtype)
                if self.model_config.model_type == "btlm":
                    # don't upcast lm_head for btlm
                    continue
            if any(m in name for m in embedding_modules) and hasattr(module, "weight"):
                module.to(**dest)
