"""Dequantize Mistral 5's stacked MXFP4 experts when loading with ``dequantize=True``.

The FP8 quantizer attaches its dequantize op only to ``*.weight`` params and to a model's
per-expert converters. The transformers-format checkpoint already stacks the experts into
``mlp.experts.{up,down}_proj`` with a ``*_scale_inv`` companion, so without a converter they
load still packed and fail the shape check.
"""

MODEL_TYPE = "mistral5_nemochonk_text"

_UPSTREAM: dict[str, list | None] = {}


def _dequantize_op():
    from transformers.core_model_loading import ConversionOps, _IdentityOp
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    class DequantizeStackedExperts(ConversionOps):
        """``(packed experts, scales) -> dequantized experts`` in the target param's dtype."""

        def convert(
            self,
            input_dict,
            source_patterns,
            target_patterns,
            full_layer_name=None,
            model=None,
            **kwargs,
        ):
            weight, scale = (
                value[0] if isinstance(value, list) else value
                for value in (input_dict[pattern] for pattern in source_patterns)
            )
            dequantize = Fp8Dequantize(None)
            dtype = dequantize._get_target_dtype(model, full_layer_name)
            return {
                target_patterns[0]: dequantize._dequantize_one(
                    weight, scale, output_dtype=dtype
                )
            }

        @property
        def reverse_op(self):
            return _IdentityOp()

    return DequantizeStackedExperts()


def register_mistral5_expert_dequantize(enabled: bool) -> None:
    """Add (``enabled``) or drop the stacked-expert dequantize converters for this process."""
    from transformers.conversion_mapping import (
        get_checkpoint_conversion_mapping,
        register_checkpoint_conversion_mapping,
    )
    from transformers.core_model_loading import WeightConverter

    if MODEL_TYPE not in _UPSTREAM:
        if not enabled:
            return
        _UPSTREAM[MODEL_TYPE] = get_checkpoint_conversion_mapping(MODEL_TYPE)
    mapping = list(_UPSTREAM[MODEL_TYPE] or [])
    if enabled:
        mapping += [
            WeightConverter(
                source_patterns=[
                    rf"mlp\.experts\.{proj}$",
                    rf"mlp\.experts\.{proj}_scale_inv$",
                ],
                target_patterns=f"mlp.experts.{proj}",
                operations=[_dequantize_op()],
            )
            for proj in ("up_proj", "down_proj")
        ]
    register_checkpoint_conversion_mapping(MODEL_TYPE, mapping, overwrite=True)
