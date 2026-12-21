"""Mistral 5 (NemoChonk) model support (Gated DeltaProduct + DSA attention + latent MoE)."""

from axolotl.model_support.base import ModelSupport, Unsupported
from axolotl.model_support.profile import (
    ModelHookContext,
    ModelHookPhase,
    ModelHooks,
    ModelProfile,
)
from axolotl.model_support.registry import register_model_support
from axolotl.model_support.templates import IMAGE_TEXT_TO_TEXT, VANILLA_CAUSAL_LM


def _before_model_build(context: ModelHookContext) -> None:
    from axolotl.monkeypatch.models.mistral5_nemochonk.conversion_mapping import (
        register_mistral5_expert_dequantize,
    )
    from axolotl.monkeypatch.models.mistral5_nemochonk.modeling import (
        patch_mistral5_nemochonk_modeling,
    )
    from axolotl.monkeypatch.models.recurrent_support import trains_on_packed_rows

    cfg = context.cfg
    patch_mistral5_nemochonk_modeling(packing=trains_on_packed_rows(cfg))
    register_mistral5_expert_dequantize(
        cfg.model_quantization_config == "FineGrainedFP8Config"
        and bool((cfg.model_quantization_config_kwargs or {}).get("dequantize"))
    )


_CAPABILITIES = {
    "lora_kernels": Unsupported(
        "The Gated DeltaProduct projections are named as in qwen3_5, so the "
        "linear-attention kernel rewrite matches on name but not on the "
        "DeltaProduct forward; the MLPs are non-gated softcapped relu²."
    ),
    "sdpa_varlen": Unsupported(
        "The DSA indexer turns its top-k into the attention mask, which the "
        "varlen path drops."
    ),
    "context_parallel": Unsupported(
        "The DSA indexer and the Gated DeltaProduct state only see the local "
        "shard's tokens under context parallelism."
    ),
    "liger": Unsupported(
        "Liger has no Mistral 5 patch, and its RMSNorm drops the grouped "
        "gated norm's group_size."
    ),
}

_HOOKS = ModelHooks(
    by_phase={ModelHookPhase.BEFORE_MODEL_BUILD: (_before_model_build,)}
)


@register_model_support
class Mistral5NemochonkSupport(ModelSupport):
    """Descriptor for mistral5_nemochonk (Mistral 5 Nano / Flash)."""

    model_types = ("mistral5_nemochonk",)
    profile = ModelProfile(
        family=IMAGE_TEXT_TO_TEXT, capabilities=_CAPABILITIES, hooks=_HOOKS
    )


@register_model_support
class Mistral5NemochonkTextSupport(ModelSupport):
    """Descriptor for text-only mistral5_nemochonk_text checkpoints (Mistral5NemochonkForCausalLM)."""

    model_types = ("mistral5_nemochonk_text",)
    profile = ModelProfile(
        family=VANILLA_CAUSAL_LM, capabilities=_CAPABILITIES, hooks=_HOOKS
    )
