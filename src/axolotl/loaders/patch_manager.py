"""Patch manager class implementation to complement `axolotl.loaders.ModelLoader`.

Applies pre- and post-model load patches for various fixes and optimizations.
"""

from __future__ import annotations

import importlib.util
import os
from functools import cached_property
from typing import TYPE_CHECKING

import addict
import torch
from accelerate.utils.memory import clear_device_cache
from transformers import (
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.modeling_flash_attention_utils import is_flash_attn_available

from axolotl.model_support import (
    ModelHookContext,
    ModelHookPhase,
    Unsupported,
    check_capability,
    get_model_support,
    get_model_support_for_cfg,
    resolve_model_support,
    run_model_support_hooks,
)
from axolotl.monkeypatch.models.recurrent_support import (
    packs_async_grpo_rollouts,
    trains_on_packed_rows,
)
from axolotl.monkeypatch.multipack import (
    SUPPORTED_MULTIPACK_MODEL_TYPES,
    patch_for_multipack,
)
from axolotl.utils.activation_checkpointing import (
    checkpointing_config,
    fsdp_checkpointing_enabled,
    offload_placement,
)
from axolotl.utils.dict import DictDefault
from axolotl.utils.logging import get_logger

if TYPE_CHECKING:
    from transformers import ProcessorMixin

LOG = get_logger(__name__)


def rl_trainer_builds_adapter(cfg) -> bool:
    """DPO, IPO and KTO hand TRL the LoRA config and TRL builds the PeftModel in the trainer."""
    from axolotl.utils.schemas.enums import RLType

    return bool(cfg.adapter) and cfg.rl in (RLType.DPO, RLType.IPO, RLType.KTO)


class PatchManager:
    """Manages the application of patches during the model loading process."""

    @staticmethod
    def apply_pre_config_load_patches(cfg: DictDefault):
        """
        Apply patches that must be set up before config loading.
        This is for patches that intercept remote code loading from HuggingFace,
        which needs to be in place before AutoConfig.from_pretrained() is called.

        Args:
            cfg: Configuration dictionary with model and training settings.
        """
        support = get_model_support_for_cfg(cfg)
        run_model_support_hooks(
            support,
            ModelHookPhase.BEFORE_CONFIG_LOAD,
            ModelHookContext(cfg=cfg, inference=cfg.inference),
        )

    @staticmethod
    def apply_pre_tokenizer_load_patches(cfg: DictDefault):
        """
        Apply patches that must be set up before tokenizer loading.
        This is for patches that intercept remote code loading from HuggingFace,
        which needs to be in place before AutoTokenizer.from_pretrained() is called.

        Args:
            cfg: Configuration dictionary with model and training settings.
        """
        support = get_model_support_for_cfg(cfg)
        run_model_support_hooks(
            support,
            ModelHookPhase.BEFORE_TOKENIZER_LOAD,
            ModelHookContext(cfg=cfg, inference=cfg.inference),
        )

    def __init__(
        self,
        cfg: DictDefault,
        model_config: PretrainedConfig | addict.Dict,
        inference: bool = False,
        tokenizer: PreTrainedTokenizerBase | None = None,
        processor: ProcessorMixin | None = None,
        reference_model: bool = False,
    ):
        """Initialize the `PatchManager`.

        Args:
            cfg: Configuration dictionary with model and training settings.
            model_config: Configuration object for the model.
            inference: Whether the model is being loaded for inference mode.
        """
        self.cfg = cfg
        self.model_config = model_config
        self.inference = inference
        self.tokenizer = tokenizer
        self.processor = processor
        self.reference_model = reference_model

    def _hook_context(self, model: PreTrainedModel | None = None) -> ModelHookContext:
        return ModelHookContext(
            cfg=self.cfg,
            model_config=self.model_config,
            tokenizer=self.tokenizer,
            processor=self.processor,
            model=model,
            inference=self.inference,
            reference_model=self.reference_model,
        )

    @cached_property
    def has_flash_attn(self) -> bool:
        """Check if flash attention is installed."""
        return importlib.util.find_spec("flash_attn") is not None

    def apply_pre_model_load_patches(self):
        """Apply pre-model load patches based on config."""
        from axolotl.integrations.kernels.plugin import _fix_sonicmoe_hub_version
        from axolotl.monkeypatch.kernels_sigstore import patch_sigstore_trust_lock

        patch_sigstore_trust_lock()
        # `experts_implementation: sonicmoe` loads the kernel without the kernels plugin
        _fix_sonicmoe_hub_version()
        self._deactivate_hf_async_load()
        self._apply_parallel_weight_conversion()
        self._apply_torchao_patches()
        self._apply_transformers_patches()
        # self._apply_flex_attention_patches()
        self._apply_flash_attention_patches()
        self._apply_chunked_cross_entropy_patch()
        self._apply_sageattn_patches()
        self._apply_fsdp_patches()
        self._apply_adapter_patches()
        # Must precede fused-RoPE patches: re-parses ``Attention.forward``
        # via ``inspect.getsource``; the QKV regex misses on a patched body.
        self._apply_self_attention_lora_patch()
        self._apply_model_support_registrations()
        self._apply_model_support_pre_load_hook()
        self._apply_causal_conv1d_hub_patch()
        self._apply_model_specific_patches()
        self._apply_fp8_patches()
        self._apply_flash_attention_peft_patches()
        self._patch_attention()
        self._apply_multipack_patches()
        self._apply_sdpa_varlen_patch()
        self._apply_large_head_attention_patch()
        self._patch_loss_llama()
        self._patch_llama_derived_model()
        self._apply_mistral_cross_entropy_patch()
        self._apply_fsdp2_bnb_patches()
        self._apply_patch_deepspeed_zero3()
        self._apply_apertus_patches()
        self._apply_trl_vllm_patches()

    def apply_post_plugin_pre_model_load_patches(self):
        """Apply post plugin-pre_model_load load patches based on config."""
        self._apply_tiled_mlp(self.cfg.model_config_type)
        self._apply_moe_expert_quantization_patch()

    @staticmethod
    def _apply_torchao_patches():
        from axolotl.monkeypatch.torchao_optim import patch_torchao_optim_state_8bit

        patch_torchao_optim_state_8bit()

    def _apply_transformers_patches(self):
        from axolotl.monkeypatch.transformers.trainer_loss_calc import (
            patch_evaluation_loop,
            patch_maybe_log_save_evaluate,
        )
        from axolotl.monkeypatch.transformers_num_parameters import (
            patch_num_parameters,
        )

        patch_evaluation_loop()
        patch_maybe_log_save_evaluate()
        patch_num_parameters()

    def apply_post_model_build_patches(self, model: PreTrainedModel):
        """Apply patches right after model build, before post-load setup."""
        support = get_model_support(self.cfg.model_config_type)
        run_model_support_hooks(
            support,
            ModelHookPhase.AFTER_BASE_MODEL_BUILD,
            self._hook_context(model),
        )

        if self.cfg.model_config_type == "nemotron_h":
            # Runs after model build so a re-registration during checkpoint
            # construction cannot clobber the fix.
            self._fix_nemotron_h_conversion_mapping()

        # Gemma 4 hybrid attention runs here in post-build (NOT post-load):
        # the per-layer ``self_attn.config._attn_implementation="sdpa"``
        # override needs to walk the raw model tree, which is broken by
        # the post-load PEFT wrapping. The accompanying
        # ``patch_gemma4_hybrid_mask`` monkey-patch is module-level and
        # installation-time-independent, so both halves of the fix live
        # cleanly in the same call even though one is instance-scoped
        # and the other is module-scoped.
        self._apply_gemma_hybrid_attention(model)
        self._apply_gemma4_loss_kwargs()
        self._finalize_moe_expert_quantization(model)

    def _apply_model_support_registrations(self):
        support = get_model_support(self.cfg.model_config_type)
        if support is None:
            return
        registrations = resolve_model_support(support).registrations

        conversions_provider = registrations.weight_conversions
        conversions = (
            conversions_provider() if conversions_provider is not None else None
        )
        if conversions:
            from axolotl.utils.weight_conversions import register_weight_conversions

            for key, entries in conversions.items():
                entries = list(entries)
                register_weight_conversions(key, entries)
                self._warn_irreversible_weight_transforms(key, entries)

        patch_provider = registrations.patch_mappings
        patch_mapping = patch_provider() if patch_provider is not None else None
        if patch_mapping:
            from transformers.monkey_patching import register_patch_mapping

            register_patch_mapping(dict(patch_mapping), overwrite=True)

    @staticmethod
    def _warn_irreversible_weight_transforms(key: str, transforms: list) -> None:
        """``save_pretrained(save_original_format=True)`` reverses registered
        conversions; surface irreversible entries at registration instead of at
        save time."""
        for transform in transforms:
            problems = []
            if getattr(transform, "quantization_operation", None) is not None:
                problems.append("a quantization operation")
            for operation in getattr(transform, "operations", None) or ():
                try:
                    _ = operation.reverse_op
                except Exception:  # pylint: disable=broad-exception-caught
                    problems.append(f"no reverse for {type(operation).__name__}")
            if problems:
                LOG.warning(
                    "Weight conversion registered for %s cannot be reversed at save "
                    "time (%s); saving will fail or emit the converted (non-original) "
                    "checkpoint layout.",
                    key,
                    "; ".join(problems),
                )

    def _apply_model_support_pre_load_hook(self):
        support = get_model_support(self.cfg.model_config_type)
        if self.cfg.fused_attn_kernel:
            check_capability(support, "fused_attn_kernel", self.cfg.model_config_type)
        run_model_support_hooks(
            support,
            ModelHookPhase.BEFORE_MODEL_BUILD,
            self._hook_context(),
        )

    def apply_post_model_load_patches(self, model: PreTrainedModel):
        """Apply patches that require the model instance."""
        support = get_model_support(self.cfg.model_config_type)
        run_model_support_hooks(
            support,
            ModelHookPhase.AFTER_ADAPTER_LOAD,
            self._hook_context(model),
        )
        self._apply_llama_flash_attn_patches(model)
        self._apply_lora_kernel_patch(model)
        self._apply_scaling_softmax_patch(model)
        self._apply_fp8_attention_patches(model)
        self._apply_tiled_mlp_post_load(model)
        self._apply_tree_packing(model)

    def _apply_tree_packing(self, model: PreTrainedModel):
        """Make a recurrent model's mixers follow async GRPO's prefix trie."""
        if not packs_async_grpo_rollouts(self.cfg):
            return
        from axolotl.monkeypatch.models.tree_packing import packing_support

        support = packing_support(model)
        LOG.info(f"Async GRPO packs {support.mode}: {support.reason}")

    def _apply_gemma4_loss_kwargs(self):
        # Flip accepts_loss_kwargs True so the Trainer normalizes loss by
        # num_items_in_batch under grad accumulation (must run before trainer init).
        if self.cfg.model_config_type not in ("gemma4", "gemma4_unified"):
            return
        from axolotl.monkeypatch.gemma4_loss_kwargs import (
            patch_gemma4_accepts_loss_kwargs,
        )

        patch_gemma4_accepts_loss_kwargs()

    def _apply_gemma_hybrid_attention(self, model: PreTrainedModel):
        """Apply hybrid attention: FA2 for sliding window layers, SDPA for global layers.

        Gemma 4 has global (full_attention) layers with head_dim=512
        which exceeds flash attention's supported size. This patch loads the model
        with flash_attention_2 for the sliding window layers (head_dim=256), then
        gives each global layer a shallow-copied config with _attn_implementation="sdpa".

        We also install :func:`axolotl.monkeypatch.gemma4_hybrid_mask.patch_gemma4_hybrid_mask`
        which fixes the corresponding mask construction inside
        ``Gemma4TextModel.forward``. Without it, the per-layer SDPA config
        override is not enough — the forward still builds a 2D FA2-format mask
        at the model level and the SDPA layers crash at long context lengths
        with ``RuntimeError: The expanded size of the tensor ... must match``.
        """
        if not self.cfg.gemma4_hybrid_attn_impl:
            return

        import copy

        from axolotl.monkeypatch.attention.large_head import (
            resolve_large_head_policy,
            set_large_head_packed,
            set_large_head_policy,
        )
        from axolotl.monkeypatch.gemma4_hybrid_mask import (
            GLOBAL_PACKED_SDPA,
            patch_gemma4_hybrid_mask,
        )

        patch_gemma4_hybrid_mask()
        # Gemma-4 global layers reuse the generic large-head router. Default policy 'sdpa' (flash is
        # opt-in via large_head_attention / the deprecated flash_attn_d512), preserving prior default.
        set_large_head_policy(resolve_large_head_policy(self.cfg))
        set_large_head_packed(bool(self.cfg.sample_packing))

        # Navigate to the module that has 'layers' - varies by model structure:
        # Gemma4ForConditionalGeneration -> .model (Gemma4Model) -> .language_model (Gemma4TextModel) -> .layers
        # Gemma4ForCausalLM -> .model (Gemma4TextModel) -> .layers
        layers = None
        config_source = None
        for candidate in [model, getattr(model, "model", None)]:
            if candidate is None:
                continue
            # Check direct layers
            if hasattr(candidate, "layers"):
                layers = candidate.layers
                config_source = candidate
                break
            # Check language_model.layers (multimodal wrapper)
            lang_model = getattr(candidate, "language_model", None)
            if lang_model is not None and hasattr(lang_model, "layers"):
                layers = lang_model.layers
                config_source = lang_model
                break

        if layers is None:
            LOG.warning(
                "gemma4_hybrid_attn_impl: could not find decoder layers in model, skipping"
            )
            return

        config = getattr(config_source, "config", self.model_config)
        layer_types = getattr(config, "layer_types", None)
        if layer_types is None:
            LOG.warning(
                "gemma4_hybrid_attn_impl: model config has no 'layer_types', skipping. "
                "This feature requires a model with mixed sliding/global attention layers."
            )
            return

        patched_count = 0
        for layer_idx, layer in enumerate(layers):
            if layer_types[layer_idx] != "sliding_attention":
                # Global / full_attention layer (head_dim=512, FA2 can't serve it). Use the
                # packing-aware SDPA impl: it rebuilds the block-diagonal mask from position_ids so
                # the layer respects document boundaries under sample packing (plain "sdpa" gets a
                # None mask here and would attend across packed documents).
                attn_module = getattr(layer, "self_attn", None)
                if attn_module is not None and hasattr(attn_module, "config"):
                    sdpa_config = copy.copy(attn_module.config)
                    sdpa_config._attn_implementation = GLOBAL_PACKED_SDPA
                    attn_module.config = sdpa_config
                    patched_count += 1

        LOG.info(
            "gemma4_hybrid_attn_impl: patched %d global layers to use packing-aware SDPA "
            "(remaining %d sliding layers use flash_attention_2)",
            patched_count,
            len(layers) - patched_count,
        )

    def _apply_flash_attention_patches(self):
        """Apply patches related to Flash Attention."""
        if self.cfg.attn_implementation == "xformers":
            from axolotl.monkeypatch.attention import register_xformers_attn

            register_xformers_attn()

            if self.cfg.sample_packing:
                # Also patch FA2 slot for legacy code paths that use it directly
                from axolotl.monkeypatch.attention import patch_xformers_attn_over_fa2

                patch_xformers_attn_over_fa2()

        if self.cfg.attn_implementation == "sage":
            from axolotl.monkeypatch.attention import register_sage_attn

            register_sage_attn()

    def _apply_fp8_attention_patches(self, model):
        """Apply FP8 low-precision attention via torchao."""
        if self.cfg.attn_implementation == "fp8":
            from axolotl.monkeypatch.attention.fp8_attn import patch_fp8_attention

            patch_fp8_attention(model)

    def _apply_chunked_cross_entropy_patch(self):
        if self.cfg.chunked_cross_entropy:
            from axolotl.monkeypatch.loss.chunked import patch_chunked_ce_loss_fn

            if self.cfg.chunked_cross_entropy_num_chunks:
                patch_chunked_ce_loss_fn(self.cfg.chunked_cross_entropy_num_chunks)
            else:
                patch_chunked_ce_loss_fn()

    def _apply_fsdp_patches(self):
        """Apply patches for FSDP configurations."""
        if self.cfg.fsdp_config:
            from axolotl.monkeypatch.accelerate.fsdp2 import (
                patch_initialize_missing_keys_for_fsdp,
            )

            patch_initialize_missing_keys_for_fsdp()

            # Only for adapter (frozen-base) runs: this patch leaves non-rank-0 base params on meta
            # (FSDP broadcasts rank-0's weights into them), which avoids world_size× CPU
            # materialization of large unrecognized-quantizer (NVFP4-modelopt) checkpoints. Those are
            # always trained with a frozen base, so no base optimizer state exists. For a FULL
            # fine-tune the base params DO carry optimizer state, and leaving them on meta deadlocks
            # the FSDP2 optimizer-state all-gather at checkpoint save (rank-0 real DTensors vs
            # non-rank-0 meta) — so fall back to the stock materialize-to-cpu path there.
            if self.cfg.fsdp_config.cpu_ram_efficient_loading and self.cfg.adapter:
                from axolotl.monkeypatch.accelerate.fsdp2 import (
                    patch_move_missing_keys_meta_for_fsdp,
                )

                patch_move_missing_keys_meta_for_fsdp()

        if self.cfg.context_parallel_size > 1 or self.cfg.fsdp_config:
            from axolotl.monkeypatch.accelerate.parallelism_config import (
                patch_parallelism_config,
            )

            patch_parallelism_config()
        if (
            self.cfg.fsdp_config
            and self.cfg.adapter
            and fsdp_checkpointing_enabled(self.cfg)
        ):
            from axolotl.monkeypatch.peft.state_dict import (
                patch_peft_checkpoint_wrapper_prefixes,
            )

            patch_peft_checkpoint_wrapper_prefixes()
        if self.cfg.fsdp_config:
            from axolotl.monkeypatch.accelerate.float8_fsdp import patch_float8_fsdp
            from axolotl.monkeypatch.accelerate.fsdp2 import (
                patch_accelerate_fsdp2,
                patch_tied_keys_for_meta_device,
            )

            patch_accelerate_fsdp2()
            from axolotl.monkeypatch.accelerate.fsdp2_checkpoint import (
                patch_fsdp2_full_checkpoint,
                patch_sharded_adapter_state,
            )

            patch_fsdp2_full_checkpoint()
            patch_sharded_adapter_state()
            # FSDP2 sharding for any torchao Float8Tensor weights (no-op without torchao)
            patch_float8_fsdp()
            if self.cfg.fsdp_config.cpu_ram_efficient_loading:
                patch_tied_keys_for_meta_device()
            if self.cfg.rl:
                from axolotl.monkeypatch.trainer.trl import patch_trl_prepare_fsdp2

                patch_trl_prepare_fsdp2()

    def _apply_adapter_patches(self):
        """Apply patches for adapter configurations."""
        from axolotl.loaders.model import should_skip_peft_embedding_upcast

        if should_skip_peft_embedding_upcast(self.cfg):
            from axolotl.loaders.utils import get_linear_embedding_layers
            from axolotl.monkeypatch.peft.utils import patch_peft_prep_code

            patch_peft_prep_code(
                get_linear_embedding_layers(self.cfg.model_config_type)
            )

    def _apply_flex_attention_patches(self):
        """Apply patches for flexible attention."""
        if self.cfg.attn_implementation == "flex_attention":
            from axolotl.monkeypatch.attention.flex_attn import (
                patch_flex_wrapper,
            )

            flex_attn_compile_kwargs = self.cfg.flex_attn_compile_kwargs or {}
            patch_flex_wrapper(**flex_attn_compile_kwargs)

    def _apply_sageattn_patches(self):
        """Apply patches for SageAttention."""
        if self.cfg.attn_implementation == "sage":
            from axolotl.monkeypatch.attention.sage_attn import patch_sageattn

            patch_sageattn()

    _FUSED_ATTN_KERNEL_SUPPORTED = (
        "qwen3",
        "qwen3_moe",
        "qwen3_vl",
        "qwen3_vl_text",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "gemma4",
        "gemma4_text",
        "gemma4_unified",
        "gemma4_unified_text",
    )

    @staticmethod
    def _warn_if_fused_attn_unsupported(cfg):
        """Warn when ``fused_attn_kernel`` targets an unsupported
        ``model_config_type`` (derived post-schema by ``normalize_config()``)."""
        if not getattr(cfg, "fused_attn_kernel", False):
            return
        mct = getattr(cfg, "model_config_type", None)
        support = get_model_support(mct)
        check_capability(support, "fused_attn_kernel", mct)
        resolved = resolve_model_support(support)
        if resolved is not None and "fused_attn_kernel" in resolved.capabilities:
            return
        if mct and mct not in PatchManager._FUSED_ATTN_KERNEL_SUPPORTED:
            LOG.warning(
                "`fused_attn_kernel: true` is set but model_config_type=%r is not "
                "in the supported set %s. The flag is a silent no-op for this "
                "model. Remove the flag or use one of the supported model families.",
                mct,
                sorted(PatchManager._FUSED_ATTN_KERNEL_SUPPORTED),
            )

    def _apply_causal_conv1d_hub_patch(self):
        """Short causal convs on the hub kernel when the package is missing."""
        if getattr(self.cfg, "use_kernels", None):
            # kernelize maps these through transformers' own hub mapping
            return
        from axolotl.monkeypatch.models.causal_conv1d_hub import patch_causal_conv1d

        patch_causal_conv1d(self.cfg.model_config_type)

    def _apply_model_specific_patches(self):
        """Apply patches specific to model architectures."""
        self._warn_if_fused_attn_unsupported(self.cfg)

        if getattr(self.cfg, "use_kernels", None):
            from axolotl.monkeypatch.kernelize_fixes import patch_kernelize_fixes

            patch_kernelize_fixes()

        if (
            self.cfg.model_config_type == "llama4"
            and self.cfg.llama4_linearized_experts
        ):
            from axolotl.monkeypatch.models.llama4.modeling import (
                patch_llama4_linearized_modeling,
            )

            patch_llama4_linearized_modeling()

        # packed rows (multipack, async GRPO) and flattened batches mark document
        # boundaries with position_ids restarting at 0; recurrent mixers need
        # that threaded into their kernels as seq_idx / cu_seqlens.
        packed_boundaries_needed = trains_on_packed_rows(self.cfg)
        if packs_async_grpo_rollouts(self.cfg):
            from axolotl.monkeypatch.models.tree_packing import hooked_model_types

            # tree-recurrence's hooks follow async GRPO's trie through the stock
            # forwards, which the packing patches would replace
            if self.cfg.model_config_type in hooked_model_types():
                packed_boundaries_needed = False

        if self.cfg.model_config_type == "nemotron_h":
            from axolotl.monkeypatch.models.nemotron_h.modeling import (
                guard_nemotron_h_fused_scan,
                patch_nemotron_h_modeling_packing,
            )

            # The fused Mamba2 kernel applies out_proj itself, which a
            # quantized weight cannot serve; guard it for every run.
            guard_nemotron_h_fused_scan()

            if packed_boundaries_needed:
                patch_nemotron_h_modeling_packing(
                    kernels_enabled=bool(getattr(self.cfg, "use_kernels", False))
                )

        if self.cfg.model_config_type == "falcon_h1" and packed_boundaries_needed:
            from axolotl.monkeypatch.models.falcon_h1.modeling import (
                patch_falcon_h1_modeling_packing,
            )

            patch_falcon_h1_modeling_packing()

        if (
            self.cfg.model_config_type == "granitemoehybrid"
            and packed_boundaries_needed
        ):
            from axolotl.monkeypatch.models.granitemoehybrid.modeling import (
                patch_granitemoehybrid_modeling_packing,
            )

            patch_granitemoehybrid_modeling_packing()

        if packed_boundaries_needed:
            self._apply_linear_attention_packing_patches()
            self._apply_ssm_packing_patches()

        # Patches requiring CUDA
        if torch.cuda.is_available():
            if (
                self.cfg.model_config_type in ["qwen3_5", "qwen3_5_moe"]
                and self.cfg.is_multimodal
                and self.cfg.attn_uses_flash_lib
            ):
                from axolotl.monkeypatch.models.qwen3_5.modeling import (
                    patch_qwen3_5_vlm_flash_attention,
                )

                patch_qwen3_5_vlm_flash_attention()

            if self.cfg.model_config_type in (
                "gemma4",
                "gemma4_text",
                "gemma4_unified",
                "gemma4_unified_text",
            ):
                # Shared-KV side channel when activation checkpointing (PR #3611).
                needs_shared_kv_workaround = (not self.inference) and bool(
                    checkpointing_config(self.cfg).enabled
                    or offload_placement(self.cfg, "all") != "none"
                )
                if self.cfg.model_config_type in (
                    "gemma4_unified",
                    "gemma4_unified_text",
                ):
                    from axolotl.monkeypatch.models.gemma4_unified.fused_attn import (
                        patch_gemma4_unified_fused_attn as patch_fused_attn,
                    )
                else:
                    from axolotl.monkeypatch.models.gemma4.fused_attn import (
                        patch_gemma4_fused_attn as patch_fused_attn,
                    )
                patch_fused_attn(
                    install_shared_kv_workaround=needs_shared_kv_workaround
                )

            if self.cfg.fused_attn_kernel and self.cfg.model_config_type == "qwen3":
                from axolotl.monkeypatch.models.qwen3.fused_attn import (
                    patch_qwen3_fused_attn,
                )

                patch_qwen3_fused_attn()

            if self.cfg.fused_attn_kernel and self.cfg.model_config_type == "qwen3_moe":
                from axolotl.monkeypatch.models.qwen3_moe.fused_attn import (
                    patch_qwen3_moe_fused_attn,
                )

                patch_qwen3_moe_fused_attn()

            if self.cfg.fused_attn_kernel and self.cfg.model_config_type in (
                "qwen3_vl",
                "qwen3_vl_text",
            ):
                from axolotl.monkeypatch.models.qwen3_vl.fused_attn import (
                    patch_qwen3_vl_fused_attn,
                )

                patch_qwen3_vl_fused_attn()

            if self.cfg.fused_attn_kernel and self.cfg.model_config_type in (
                "qwen3_5",
                "qwen3_5_text",
            ):
                from axolotl.monkeypatch.models.qwen3_5.fused_attn import (
                    patch_qwen3_5_fused_attn,
                )

                patch_qwen3_5_fused_attn()

            if self.cfg.fused_attn_kernel and self.cfg.model_config_type in (
                "qwen3_5_moe",
                "qwen3_5_moe_text",
            ):
                from axolotl.monkeypatch.models.qwen3_5_moe.fused_attn import (
                    patch_qwen3_5_moe_fused_attn,
                )

                patch_qwen3_5_moe_fused_attn()

    # model types whose mixers accept seq_idx through kwargs but whose model
    # forward never derives it from position_ids
    _SEQ_IDX_INJECTED_MODELS = {
        "lfm2": ("transformers.models.lfm2.modeling_lfm2", "Lfm2Model"),
        "lfm2_moe": ("transformers.models.lfm2_moe.modeling_lfm2_moe", "Lfm2MoeModel"),
        "bamba": ("transformers.models.bamba.modeling_bamba", "BambaModel"),
    }

    _SSM_PACKING_PATCHES = {
        "mamba": "patch_mamba_modeling_packing",
        "mamba2": "patch_mamba2_modeling_packing",
        "falcon_mamba": "patch_falcon_mamba_modeling_packing",
    }

    def _apply_ssm_packing_patches(self):
        """Thread packed-document boundaries into the pure-SSM Mamba family."""
        if getattr(self.model_config, "mamba_backend", None) == "fla":
            return
        patch_name = self._SSM_PACKING_PATCHES.get(self.cfg.model_config_type)
        if patch_name is None:
            return

        from axolotl.monkeypatch.models.mamba import modeling as mamba_modeling

        getattr(mamba_modeling, patch_name)(
            kernels_enabled=bool(getattr(self.cfg, "use_kernels", False))
        )

    # hub-wrapped kernels that must take seq_idx for the injection to mean anything
    _SEQ_IDX_KERNELS = (
        "causal_conv1d_fn",
        "mamba2_split_conv1d_scan_combined",
        "mamba2_chunk_scan",
    )

    def _apply_linear_attention_packing_patches(self):
        """Thread packed-document boundaries into GatedDeltaNet / short-conv mixers.

        Applied whenever position_ids carry document boundaries (sample packing
        or batch flattening), and regardless of CUDA availability: the patched
        forwards raise if the varlen kernels are missing, which beats the stock
        forwards silently mixing state across documents.
        """
        model_type = self.cfg.model_config_type

        if model_type == "qwen3_next":
            from axolotl.monkeypatch.models.qwen3_next.modeling import (
                patch_qwen3_next_modeling_packing,
            )

            patch_qwen3_next_modeling_packing(
                torch_compile=bool(self.cfg.torch_compile),
            )

        if model_type in ("qwen3_5", "qwen3_5_text"):
            from axolotl.monkeypatch.models.qwen3_5.modeling import (
                patch_qwen3_5_modeling_packing,
            )

            patch_qwen3_5_modeling_packing(
                torch_compile=bool(self.cfg.torch_compile),
            )

        if model_type in ("qwen3_5_moe", "qwen3_5_moe_text"):
            from axolotl.monkeypatch.models.qwen3_5.modeling import (
                patch_qwen3_5_moe_modeling_packing,
            )

            patch_qwen3_5_moe_modeling_packing(
                torch_compile=bool(self.cfg.torch_compile),
            )

        if model_type in self._SEQ_IDX_INJECTED_MODELS:
            import importlib

            from axolotl.monkeypatch.models.mamba_utils import (
                patch_model_forward_seq_idx,
                require_seq_idx_kernels,
            )

            module_name, cls_name = self._SEQ_IDX_INJECTED_MODELS[model_type]
            module = importlib.import_module(module_name)
            require_seq_idx_kernels(
                module,
                self._SEQ_IDX_KERNELS,
                model_type,
                bool(getattr(self.cfg, "use_kernels", False)),
            )
            patch_model_forward_seq_idx(getattr(module, cls_name))
            LOG.info("Applied %s sample packing patch (seq_idx injection)", model_type)

    @staticmethod
    def _fix_nemotron_h_conversion_mapping():
        """Remove the spurious embedding→embeddings WeightRenaming from the
        nemotron_h checkpoint conversion mapping.

        transformers registers:
            WeightRenaming("embedding.weight", "embeddings.weight")
        to handle a legacy checkpoint variant. Released checkpoints already use
        ``backbone.embeddings.weight``, and the rename's reverse (applied on
        save) turns it back into ``backbone.embedding.weight`` when merging
        LoRA adapters into the base model.
        """
        try:
            from transformers.conversion_mapping import (
                WeightRenaming,
                get_checkpoint_conversion_mapping,
                register_checkpoint_conversion_mapping,
            )
        except ImportError:
            return

        mapping = get_checkpoint_conversion_mapping("nemotron_h")
        if mapping is None:
            return

        filtered = [
            entry
            for entry in mapping
            if not (
                isinstance(entry, WeightRenaming)
                and entry.source_patterns == ["embedding.weight"]
                and entry.target_patterns == ["embeddings.weight"]
            )
        ]
        if len(filtered) != len(mapping):
            register_checkpoint_conversion_mapping(
                "nemotron_h", filtered, overwrite=True
            )
            LOG.info(
                "Removed embedding→embeddings WeightRenaming from nemotron_h "
                "checkpoint conversion mapping"
            )

    def _apply_fp8_patches(self):
        """Apply patches for FP8 support."""
        if self.cfg.fp8:
            from axolotl.monkeypatch.accelerate.float8_moe_filter import (
                patch_fp8_exclude_moe_router,
            )
            from axolotl.monkeypatch.trainer_accelerator_args import (
                patch_create_accelerate_code_for_fp8,
            )
            from axolotl.utils.schemas.fp8 import resolve_fp8_recipe

            fp8_recipe = resolve_fp8_recipe(self.cfg.get("fp8_config"))
            patch_create_accelerate_code_for_fp8(
                enable_fsdp_float8_all_gather=self.cfg.fp8_enable_fsdp_float8_all_gather,
                fp8_recipe=fp8_recipe,
            )
            patch_fp8_exclude_moe_router()

    def _apply_flash_attention_peft_patches(self):
        """Apply patches for Flash Attention with PEFT."""
        if self.cfg.adapter:
            from axolotl.monkeypatch.transformers_fa_utils import (
                patch_fa_peft_integration,
            )

            patch_fa_peft_integration()

    def _apply_mistral_cross_entropy_patch(self):
        """Apply Mistral cross entropy patch if configured."""
        if (
            self.cfg.model_config_type == "mistral"
            and self.cfg.flash_attn_cross_entropy_loss
        ):
            from axolotl.monkeypatch.mistral_attn_hijack_flash import (
                patch_mistral_cross_entropy,
            )

            patch_mistral_cross_entropy()

    def _require_lora_kernels_supported(self):
        """Reject fused LoRA kernels on devices that cannot run them."""
        from axolotl.utils.schemas.validation import lora_kernel_accelerator_available

        if not lora_kernel_accelerator_available():
            raise ValueError(
                "LoRA kernels require a CUDA or XPU device. Set "
                "lora_mlp_kernel: false, lora_qkv_kernel: false, "
                "lora_o_kernel: false, and lora_embedding_kernel: false."
            )
        if importlib.util.find_spec("bitsandbytes") is None:
            raise ValueError(
                "LoRA kernels require bitsandbytes. Set lora_mlp_kernel: false, "
                "lora_qkv_kernel: false, lora_o_kernel: false, and "
                "lora_embedding_kernel: false."
            )

    def _apply_self_attention_lora_patch(self):
        """Apply self-attention LoRA patches if configured."""
        if self.cfg.lora_qkv_kernel or self.cfg.lora_o_kernel:
            check_capability(
                get_model_support(self.cfg.model_config_type),
                "lora_kernels",
                self.cfg.model_config_type,
                feature="LoRA QKV/O kernels",
                hint="Set lora_qkv_kernel: false and lora_o_kernel: false.",
            )
            self._require_lora_kernels_supported()
            from axolotl.monkeypatch.lora_kernels import patch_self_attn_lora

            patch_self_attn_lora(self.cfg)

    def _apply_large_head_attention_patch(self):
        """Generic head_dim>256 capability for plain SDPA models. Gemma-4's hybrid path routes its
        globals through its own impl, so skip the generic sdpa wrapper there to avoid double-wiring."""
        from axolotl.monkeypatch.attention.large_head import (
            resolve_large_head_policy,
            set_large_head_packed,
            set_large_head_policy,
            unpatch_sdpa_large_head,
        )

        policy = resolve_large_head_policy(self.cfg)
        # Always (re)set the policy global from this run's config so a long-lived process can't
        # inherit a previous run's stale auto/triton_flash policy on an sdpa run.
        set_large_head_policy(policy)
        set_large_head_packed(bool(self.cfg.sample_packing))
        from axolotl.monkeypatch.attention.large_head import (
            patch_flex_large_head,
            unpatch_flex_large_head,
        )

        # FlexAttention: only BlockMasks carrying segment metadata (packed encoder/canvas global
        # layers) are routed; everything else stays on flex.
        if policy != "sdpa" and self.cfg.attn_implementation == "flex_attention":
            patch_flex_large_head()
        else:
            unpatch_flex_large_head()
        if policy == "sdpa" or self.cfg.gemma4_hybrid_attn_impl:
            unpatch_sdpa_large_head()
            return
        from axolotl.monkeypatch.attention.large_head import patch_sdpa_large_head

        patch_sdpa_large_head(policy)

    def _apply_sdpa_varlen_patch(self):
        """Route packed-row SDPA through cu_seqlens ``varlen_attn`` (no 4D mask).

        Auto-enabled for ``sdpa`` + ``sample_packing`` when the varlen kernel can serve
        the model (torch >= 2.10, head_dim <= 256, no sliding window). Opt in/out
        explicitly with ``sdpa_varlen``. When varlen is unavailable/unsuitable, stock SDPA
        stays and packing is still isolated via the dropped-mask block-diagonal path.
        """
        # False -> explicit opt-out; True -> explicit opt-in; None -> auto for sdpa packing.
        if self.cfg.sdpa_varlen is False:
            return
        explicit = self.cfg.sdpa_varlen is True
        auto = (
            self.cfg.sdpa_varlen is None
            and self.cfg.attn_implementation == "sdpa"
            and self.cfg.sample_packing
        )
        if not (explicit or auto):
            return

        support = get_model_support(self.cfg.model_config_type)
        resolved = resolve_model_support(support) if support is not None else None
        capability = resolved.capabilities.get("sdpa_varlen") if resolved else None
        if isinstance(capability, Unsupported):
            if explicit:
                LOG.warning(
                    "sdpa_varlen is not supported for model_type=%s.%s Keeping stock SDPA.",
                    self.cfg.model_config_type,
                    f" {capability.reason}" if capability.reason else "",
                )
            return

        from axolotl.monkeypatch.attention.sdpa_varlen import (
            _VARLEN_MAX_HEAD_DIM,
            patch_sdpa_varlen,
            varlen_available,
        )

        if not varlen_available():
            return  # torch < 2.10; block-diagonal packing path is correct

        # Every call would fall back anyway, and patching drops the shared 4D mask.
        half = self.cfg.torch_dtype in (torch.float16, torch.bfloat16)
        if not (half and torch.cuda.is_available()):
            if explicit:
                LOG.info(
                    "sdpa_varlen: varlen_attn needs CUDA fp16/bf16; keeping stock SDPA "
                    "(packing still isolated via the block-diagonal mask)."
                )
            return

        def _attr(name):
            mc = self.model_config
            return mc.get(name) if isinstance(mc, dict) else getattr(mc, name, None)

        head_dim = _attr("head_dim")
        if not head_dim and _attr("hidden_size") and _attr("num_attention_heads"):
            head_dim = _attr("hidden_size") // _attr("num_attention_heads")
        # MLA (DeepSeek-V3, Ling 3.0, ...) pairs wider query/key heads with a
        # shorter value head, which the single-head_dim varlen layout cannot express.
        qk_head_dim = _attr("qk_head_dim") or (
            (_attr("qk_nope_head_dim") or 0) + (_attr("qk_rope_head_dim") or 0)
        )
        v_head_dim = _attr("v_head_dim")
        mismatched_head_dims = bool(
            qk_head_dim and v_head_dim and qk_head_dim != v_head_dim
        )
        sliding = _attr("sliding_window")
        layer_types = _attr("layer_types")
        uses_sliding = bool(sliding) and (
            any(lt == "sliding_attention" for lt in layer_types)
            if layer_types
            else True
        )

        if (
            (head_dim and head_dim > _VARLEN_MAX_HEAD_DIM)
            or uses_sliding
            or mismatched_head_dims
        ):
            if explicit:
                LOG.info(
                    "sdpa_varlen: model has head_dim > %d, a sliding window, or "
                    "query/value heads of different width; keeping stock SDPA "
                    "(packing still isolated via the block-diagonal mask).",
                    _VARLEN_MAX_HEAD_DIM,
                )
            return

        patch_sdpa_varlen()

    def _apply_multipack_patches(self):
        """Apply multipack patches if necessary."""
        if (
            self.cfg.model_config_type in SUPPORTED_MULTIPACK_MODEL_TYPES
            and self.cfg.attn_supports_packing
            and self.cfg.sample_packing
        ):
            # Get automap config if it exists
            auto_map_config = None
            if isinstance(self.model_config, dict) and "auto_map" in self.model_config:
                auto_map_config = self.model_config["auto_map"]
            elif hasattr(self.model_config, "auto_map"):
                auto_map_config = self.model_config.auto_map

            # Determine if the model has remote code
            if auto_map_config is not None:
                has_remote_code = "AutoModelForCausalLM" in auto_map_config
            else:
                has_remote_code = False

            if has_remote_code:
                has_remote_code = bool(self.cfg.trust_remote_code)

            patch_for_multipack(
                self.cfg.model_config_type,
                model_name=self.cfg.base_model,
                has_remote_code=has_remote_code,
            )

        if self.cfg.sample_packing:
            from axolotl.monkeypatch.data.batch_dataset_fetcher import (
                apply_multipack_dataloader_patch,
            )

            LOG.info("Applying multipack dataloader patch for sample packing...")
            apply_multipack_dataloader_patch()

    def _apply_fsdp2_bnb_patches(self):
        """Apply FSDP2 BNB patches."""
        if self.cfg.fsdp_config and (self.cfg.load_in_4bit or self.cfg.load_in_8bit):
            from axolotl.monkeypatch.fsdp2_qlora import (
                apply_init_dtype_attrs_patch,
                apply_init_sharded_param_patch,
                apply_init_unsharded_param_patch,
                apply_linear8bitlt_save_patch,
            )

            apply_init_sharded_param_patch()
            apply_init_unsharded_param_patch()
            apply_init_dtype_attrs_patch()
            if self.cfg.load_in_8bit:
                apply_linear8bitlt_save_patch()

    def _deactivate_hf_async_load(self):
        """Load weights synchronously so they can be converted and not OOM."""
        if self.cfg.load_in_4bit or self.cfg.load_in_8bit:
            os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"

    def _apply_moe_expert_quantization_patch(self):
        """Patch transformers weight loading and PEFT for MoE expert quantization."""
        has_target_params = bool(getattr(self.cfg, "lora_target_parameters", None))

        if not self.cfg.quantize_moe_experts and not has_target_params:
            return

        from axolotl.loaders.nf4 import uses_staged_nf4
        from axolotl.monkeypatch.moe_quant import (
            patch_peft_target_parameters_matching,
        )

        if self.cfg.quantize_moe_experts and not uses_staged_nf4(self.cfg):
            from axolotl.monkeypatch.moe_quant import patch_moe_quantization_on_load

            patch_moe_quantization_on_load(self.cfg)

        patch_peft_target_parameters_matching()

    def _finalize_moe_expert_quantization(self, model: PreTrainedModel):
        """Log quantization results and set model flag for downstream use."""
        model._moe_experts_quantized = False
        if self.cfg.quantize_moe_experts:
            from axolotl.monkeypatch.moe_quant import get_moe_quantized_count

            count = get_moe_quantized_count()
            if count > 0:
                model._moe_experts_quantized = True
                LOG.info(
                    "Quantized %d MoE expert parameter(s) to %s during model loading",
                    count,
                    "4-bit" if self.cfg.load_in_4bit else "8-bit",
                )
                clear_device_cache(garbage_collection=True)

    def _apply_tiled_mlp(self, model_type: str):
        if self.cfg.tiled_mlp:
            from axolotl.monkeypatch.tiled_mlp import (
                patch_tiled_mlp,
            )

            patch_tiled_mlp(
                model_type,
                use_original_mlp=self.cfg.tiled_mlp_use_original_mlp,
                cfg_num_shards=self.cfg.tiled_mlp_num_shards,
                use_scattermoe=bool(self.cfg.use_scattermoe),
            )

    def _apply_tiled_mlp_post_load(self, model):
        """Re-wrap MoE block instances after kernels have installed their forward.

        Needed only when scattermoe-lora is active — ``model.kernelize()``
        binds ``HFScatterMoEGatedMLP.forward`` per instance, which shadows
        the class-level tiled patch. See
        :func:`axolotl.monkeypatch.tiled_mlp.patch_tiled_mlp_moe_instances`.
        """
        if not (self.cfg.tiled_mlp and self.cfg.use_scattermoe):
            return
        from axolotl.monkeypatch.tiled_mlp import patch_tiled_mlp_moe_instances

        patch_tiled_mlp_moe_instances(
            model,
            self.cfg.model_config_type,
            cfg_num_shards=self.cfg.tiled_mlp_num_shards,
        )

    def _apply_parallel_weight_conversion(self):
        """Parallel stack/cat in transformers' expert-fusing converters; off with AXOLOTL_PARALLEL_CONVERT=0."""
        if os.environ.get("AXOLOTL_PARALLEL_CONVERT", "1") == "0":
            return
        from axolotl.monkeypatch.parallel_weight_conversion import (
            patch_parallel_weight_conversion,
        )

        patch_parallel_weight_conversion()

    def _patch_attention(self):
        """Apply attention-specific patches based on model type."""
        if not (
            self.cfg.attn_uses_flash_lib and hasattr(self.model_config, "model_type")
        ):
            return

        if self.model_config.model_type == "btlm":
            from axolotl.monkeypatch.btlm_attn_hijack_flash import (
                replace_btlm_attn_with_flash_attn,
            )

            replace_btlm_attn_with_flash_attn(self.cfg.base_model)

        if self.model_config.model_type == "stablelm_epoch" and self.cfg.sample_packing:
            from axolotl.monkeypatch.stablelm_attn_hijack_flash import (
                replace_stablelm_attn_with_flash_attn,
            )

            replace_stablelm_attn_with_flash_attn(self.cfg.base_model)

        if self.model_config.model_type in ("mistral3", "llava"):
            from axolotl.monkeypatch.models.pixtral.modeling_flash_attention_utils import (
                apply_patch_is_packed_sequence,
            )

            apply_patch_is_packed_sequence()

    def _patch_loss_llama(self):
        """Patch loss functions and other optimizations for LLaMA models."""
        if not self.cfg.is_llama_derived_model:
            return

        if self.cfg.flash_attn_cross_entropy and self.has_flash_attn:
            from axolotl.monkeypatch.llama_attn_hijack_flash import (
                patch_fa_llama_cross_entropy,
            )

            patch_fa_llama_cross_entropy()

    def _patch_llama_xformers_attention(self):
        """Apply xformers attention patches for LLaMA models."""
        from axolotl.monkeypatch.llama_attn_hijack_xformers import (
            hijack_llama_attention,
        )

        LOG.info("Patching with xformers attention...")
        hijack_llama_attention()

    def _patch_llama_derived_model(self):
        """Modify all llama derived models in one block."""
        if (
            self.cfg.is_llama_derived_model
            and self.cfg.attn_implementation == "xformers"
            and not (
                self.cfg.model_config_type in SUPPORTED_MULTIPACK_MODEL_TYPES
                and self.cfg.attn_supports_packing
                and self.cfg.sample_packing
            )
        ):
            self._patch_llama_xformers_attention()

    def _apply_llama_flash_attn_patches(self, model):
        """Apply LLaMA-specific flash attention patches."""

        if (
            self.model_config.model_type
            in ["llama", "llama4", "ernie4_5", "ernie4_5_moe"]
            and not self.cfg.trust_remote_code
            and not self.cfg.gptq
            and self.cfg.attn_uses_flash_lib
            and is_flash_attn_available()
            and not self.inference
        ):
            try:
                # TODO(MengqingCao): split these patches separately
                from axolotl.monkeypatch.llama_attn_hijack_flash import (
                    is_xformers_swiglu_available,
                    replace_llama_mlp_with_swiglu,
                )

                if self.cfg.flash_attn_fuse_mlp and is_xformers_swiglu_available():
                    LOG.info("Patching with SwiGLU...")
                    replace_llama_mlp_with_swiglu(model)
            except ImportError as e:
                LOG.warning(f"Flash Attention patches not applied: {e}")

    def _apply_lora_kernel_patch(self, model):
        """Apply LoRA kernel patches."""
        if (
            self.cfg.lora_mlp_kernel
            or self.cfg.lora_qkv_kernel
            or self.cfg.lora_o_kernel
            or self.cfg.lora_embedding_kernel
        ):
            self._require_lora_kernels_supported()
            from peft import PeftModel

            from axolotl.monkeypatch.lora_kernels import apply_lora_kernel_patches

            if not isinstance(model, PeftModel) and rl_trainer_builds_adapter(self.cfg):
                # TRL wraps the adapter inside the trainer; the builder patches it then
                LOG.info(
                    "Deferring the fused LoRA kernel patch to the RL trainer build"
                )
                return
            apply_lora_kernel_patches(model=model, cfg=self.cfg)

    def _apply_patch_deepspeed_zero3(self):
        try:
            from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

            from axolotl.monkeypatch.deepspeed_utils import apply_deepspeed_patches

            if offload_placement(self.cfg, "all") == "cpu" and (
                is_deepspeed_zero3_enabled()
                or os.getenv("ACCELERATE_DEEPSPEED_ZERO_STAGE") == "3"
            ):
                apply_deepspeed_patches()
        except ImportError as e:
            LOG.warning(f"DeepSpeed patches not applied: {e}")

    def _apply_apertus_patches(self):
        """Apply patches for Apertus model."""
        if self.cfg.model_config_type == "apertus":
            from axolotl.monkeypatch.models.apertus.activation import (
                patch_apertus_xielu_activation,
            )

            patch_apertus_xielu_activation()

    def _apply_trl_vllm_patches(self):
        """Apply TRL vLLM patches: batched weight sync, NaN logprobs fix, scalar
        handling, and colocate engine kwargs."""
        if (
            self.cfg.rl
            and getattr(self.cfg, "trl", None)
            and getattr(self.cfg.trl, "use_vllm", False)
        ):
            from axolotl.monkeypatch.trainer.trl_vllm import (
                colocate_vllm_engine_kwargs,
                patch_trl_vllm,
                patch_vllm_colocate_engine_kwargs,
            )

            patch_trl_vllm()
            if getattr(self.cfg.trl, "vllm_mode", None) == "colocate":
                patch_vllm_colocate_engine_kwargs(
                    colocate_vllm_engine_kwargs(getattr(self.cfg, "vllm", None))
                )

    def _apply_scaling_softmax_patch(self, model: PreTrainedModel):
        """Apply Scaling Softmax (SSMax) patch.  Ref: https://arxiv.org/abs/2501.19399"""
        if self.cfg.scaling_softmax:
            from axolotl.monkeypatch.scaled_softmax_attn import (
                patch_scaled_softmax_attention,
            )

            patch_scaled_softmax_attention(
                scaling_factor_init=self.cfg.scaling_softmax_factor or 0.43,
                bias=self.cfg.scaling_softmax_bias or 0.0,
                model=model,
            )
