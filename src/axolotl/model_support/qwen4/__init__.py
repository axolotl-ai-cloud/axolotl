"""Qwen4 model support (hybrid GDN/QSA + dense MLP)."""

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
        patch_qwen4_family_packing("transformers.models.qwen4.modeling_qwen4", "Qwen4")


@register_model_support
class Qwen4Support(ModelSupport):
    """Descriptor for Qwen4."""

    model_types = ("qwen4", "qwen4_text")
    profile = ModelProfile(
        family=IMAGE_TEXT_TO_TEXT,
        capabilities={
            "lora_kernels": Unsupported(
                "The GDN projections are named as in qwen3_5, so the linear-attention "
                "kernel rewrite matches on name but not on Qwen4's forward."
            ),
            "sdpa_varlen": Unsupported(
                "The QSA layers overlay the indexer's token mask onto the causal "
                "mask, so the 4D mask cannot be dropped: varlen's mask builder "
                "returns None and the indexer has no mask to read."
            ),
            "liger": Unsupported(
                "FusedRMSNormGated hardcodes a silu gate, but Qwen4's gate follows "
                "output_gate_type; and LigerRMSNorm drops Qwen4TextRMSNorm's "
                "group_size, which the hyper-connection norm relies on."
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
