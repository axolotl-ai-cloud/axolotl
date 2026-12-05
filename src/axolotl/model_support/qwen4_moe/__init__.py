"""Qwen4-MoE model support (Qwen4-Exp's hybrid GDN/QSA + MoE + n-gram PLE)."""

from axolotl.model_support.base import ModelSupport, Unsupported
from axolotl.model_support.profile import (
    ModelHookContext,
    ModelHookPhase,
    ModelHooks,
    ModelProfile,
    ModelStrategyOverrides,
)
from axolotl.model_support.registry import register_model_support
from axolotl.model_support.templates import IMAGE_TEXT_TO_TEXT


def _get_processing_strategy_cls() -> type:
    from axolotl.processing_strategies import Qwen3_5ProcessingStrategy

    return Qwen3_5ProcessingStrategy


def _before_model_build(context: ModelHookContext) -> None:
    from axolotl.monkeypatch.models.qwen4_exp.modeling import (
        patch_qwen4_family_packing,
    )
    from axolotl.monkeypatch.models.recurrent_support import packing_patch_needed

    if packing_patch_needed(context.cfg):
        patch_qwen4_family_packing(
            "transformers.models.qwen4_moe.modeling_qwen4_moe", "Qwen4Moe"
        )


@register_model_support
class Qwen4MoeSupport(ModelSupport):
    """Descriptor for Qwen4-MoE."""

    model_types = ("qwen4_moe", "qwen4_moe_text")
    profile = ModelProfile(
        family=IMAGE_TEXT_TO_TEXT,
        capabilities={
            "lora_kernels": Unsupported(
                "The GDN projections are named as in qwen3_5, so the linear-attention "
                "kernel rewrite matches on name but not on Qwen4Moe's forward."
            ),
            "sdpa_varlen": Unsupported(
                "The QSA layers overlay the indexer's token mask onto the causal "
                "mask, so the 4D mask cannot be dropped: varlen's mask builder "
                "returns None and the indexer has no mask to read."
            ),
            "liger": Unsupported(
                "FusedRMSNormGated hardcodes a silu gate, but Qwen4Moe's gate is "
                "configurable and Qwen4-35B-A3B sets output_gate_type=sigmoid; "
                "and LigerRMSNorm drops Qwen4MoeTextRMSNorm's group_size, which the "
                "hyper-connection and PLE norms rely on."
            ),
        },
        strategies=ModelStrategyOverrides(
            processing_strategy_cls=_get_processing_strategy_cls,
        ),
        hooks=ModelHooks(
            by_phase={
                ModelHookPhase.BEFORE_MODEL_BUILD: (_before_model_build,),
            }
        ),
    )
