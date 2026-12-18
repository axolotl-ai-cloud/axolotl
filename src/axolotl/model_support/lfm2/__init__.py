"""Model support for Liquid AI's LFM2 causal language models."""

from axolotl.model_support.base import ModelSupport, Unsupported
from axolotl.model_support.profile import ModelProfile
from axolotl.model_support.registry import register_model_support
from axolotl.model_support.templates import VANILLA_CAUSAL_LM


@register_model_support
class Lfm2Support(ModelSupport):
    """Use native PEFT for the LFM2 hybrid attention and short-convolution stack."""

    model_types = ("lfm2",)
    profile = ModelProfile(
        family=VANILLA_CAUSAL_LM,
        capabilities={
            "lora_kernels": Unsupported(
                "LFM2 uses a different QKV projection layout and exposes "
                "the attention output projection as out_proj."
            ),
        },
    )
