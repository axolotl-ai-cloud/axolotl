"""Enums for Axolotl input config"""

from enum import Enum

import torch
from pydantic import GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, core_schema


class TorchAOQuantDType(Enum):
    int4 = torch.int4
    int8 = torch.int8
    float8_e4m3fn = torch.float8_e4m3fn
    nvfp4 = "nvfp4"
    mxfp4 = "mxfp4"
    ternary = "ternary"

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: type, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        schema = dict(handler(source))
        schema["serialization"] = core_schema.plain_serializer_function_ser_schema(
            lambda value: value.name,
            return_schema=core_schema.str_schema(),
            when_used="json",
        )
        return schema

    @classmethod
    def __get_pydantic_json_schema__(
        cls, _schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        names = [dtype.name for dtype in cls]
        if handler.mode == "validation":
            names.extend(["fp8", "float8"])
        return {"type": "string", "enum": names, "title": cls.__name__}

    def from_string(str):
        if str == "int4":
            return TorchAOQuantDType.int4
        if str == "int8":
            return TorchAOQuantDType.int8
        if str in ["float8_e4m3fn", "fp8", "float8"]:
            return TorchAOQuantDType.float8_e4m3fn
        if str == "nvfp4":
            return TorchAOQuantDType.nvfp4
        if str == "mxfp4":
            return TorchAOQuantDType.mxfp4
        if str == "ternary":
            return TorchAOQuantDType.ternary


class RLType(str, Enum):
    """RL trainer type configuration subset"""

    DPO = "dpo"
    GDPO = "gdpo"
    GRPO = "grpo"
    IPO = "ipo"
    ORPO = "orpo"
    KTO = "kto"
    SIMPO = "simpo"
    EBFT = "ebft"


# TRL scores these trainers' tokens with its fused LM head (`add_fused_lm_head`),
# which runs the backbone and reads `lm_head.weight` without the CausalLM forward.
# EBFT does too, on the GRPO trainers, except in strided mode.
FUSED_LM_HEAD_RL_TYPES = frozenset(
    {RLType.DPO, RLType.IPO, RLType.KTO, RLType.GRPO, RLType.GDPO, RLType.EBFT}
)


def rl_uses_fused_lm_head(cfg) -> bool:
    """Whether the config's RL trainer scores tokens with TRL's fused LM head."""
    try:
        rl = RLType(cfg.get("rl"))
    except ValueError:
        return False
    if rl is RLType.EBFT and (cfg.get("ebft") or {}).get("mode") == "strided":
        return False
    return rl in FUSED_LM_HEAD_RL_TYPES


class ChatTemplate(str, Enum):
    """Chat templates configuration subset"""

    alpaca = "alpaca"
    chatml = "chatml"
    mistral_v1 = "mistral_v1"
    mistral_v2v3 = "mistral_v2v3"
    mistral_v3_tekken = "mistral_v3_tekken"
    mistral_v7_tekken = "mistral_v7_tekken"
    gemma = "gemma"
    cohere = "cohere"
    llama3 = "llama3"
    llama3_2_vision = "llama3_2_vision"
    llama4 = "llama4"
    phi_3 = "phi_3"
    phi_35 = "phi_35"
    deepseek_v2 = "deepseek_v2"
    deepseek_v3 = "deepseek_v3"
    jamba = "jamba"
    jinja = "jinja"
    qwen_25 = "qwen_25"
    qwen3 = "qwen3"
    qwen3_5 = "qwen3_5"
    falcon_h1 = "falcon_h1"
    nemotron_h = "nemotron_h"
    tokenizer_default = "tokenizer_default"
    exaone = "exaone"
    exaone4 = "exaone4"
    metharme = "metharme"
    pixtral = "pixtral"
    llava = "llava"
    qwen2_vl = "qwen2_vl"
    gemma3 = "gemma3"
    gemma3n = "gemma3n"
    gemma4 = "gemma4"
    gemma4_unified = "gemma4_unified"
    command_a = "command_a"
    command_a_tool_use = "command_a_tool_use"
    command_a_rag = "command_a_rag"
    aya = "aya"


class CustomSupportedOptimizers(str, Enum):
    """Custom supported optimizers"""

    optimi_adamw = "optimi_adamw"
    ao_adamw_4bit = "ao_adamw_4bit"
    ao_adamw_8bit = "ao_adamw_8bit"
    ao_adamw_fp8 = "ao_adamw_fp8"
    adopt_adamw = "adopt_adamw"
    adamc = "adamc"
    adam_mini = "adam_mini"
    came_pytorch = "came_pytorch"
    muon = "muon"
    muon_8bit = "muon_8bit"
    dion = "dion"
    sinkgd = "sinkgd"
    polora = "polora"
    flash_adamw = "flash_adamw"
    flash_adam = "flash_adam"
    flash_sgd = "flash_sgd"
    flash_sgdw = "flash_sgdw"
    flash_lion = "flash_lion"
    scao = "scao"
    q_galore_adamw8bit = "q_galore_adamw8bit"
    gefenx = "gefenx"
    gefenx_muon = "gefenx_muon"


# Accepted canonical names; hub-kernel paths (containing "/") bypass this set.
CANONICAL_ATTN_IMPLS = frozenset(
    {
        "eager",
        "sdpa",
        "flash_attention_2",
        "flash_attention_3",
        "flash_attention_4",
        "flash_attention_torch",
        "flex_attention",
        "varlen",
        "xformers",
        "sage",
        "fp8",
    }
)

# Legacy boolean flags → canonical attn_implementation. Priority: specific before generic.
LEGACY_ATTN_FLAG_TO_IMPL = {
    "xformers_attention": "xformers",
    "sage_attention": "sage",
    "flex_attention": "flex_attention",
    "flash_attention": "flash_attention_2",
    "sdp_attention": "sdpa",
    "eager_attention": "eager",
}

# Short-form aliases rejected at validation; mapped to canonical names for error messages.
SHORT_FORM_ALIAS_TO_CANONICAL = {
    "flash": "flash_attention_2",
    "flex": "flex_attention",
    "sdp": "sdpa",
}

# Backends that support varlen sample packing via `position_ids`.
ATTN_IMPLS_SUPPORTING_PACKING = frozenset(
    {
        "flash_attention_2",
        "flash_attention_3",
        "flash_attention_4",
        "flash_attention_torch",
        "flex_attention",
        "xformers",
        "sage",
        "kernels-community/flash-attn2",
        "kernels-community/flash-attn3",
        "kernels-community/sage-attention",
    }
)

# Backends that require the flash_attn library for axolotl's own monkeypatches.
ATTN_IMPLS_USING_FLASH_LIB = frozenset(
    {
        "flash_attention_2",
        "flash_attention_3",
        "kernels-community/flash-attn2",
        "kernels-community/flash-attn3",
    }
)

# Backends for which embeddings stay in fp32. Everything else needs fp16/bf16.
ATTN_IMPLS_WITHOUT_DTYPE_CAST = frozenset({"eager", "sdpa"})


def attn_impl_base(attn_implementation: str | None) -> str | None:
    """Strip the `@revision` / `:kernel_name` suffix so `org/name@v2` still matches above."""
    if attn_implementation is None:
        return None
    return attn_implementation.split(":", 1)[0].split("@", 1)[0].strip()


# Narrow allowlist of real torch._inductor.config attrs (verified on torch 2.11; sentinel test guards renames).
INDUCTOR_COMPILE_OPTIONS_ALLOWLIST = frozenset(
    {
        "coordinate_descent_tuning",
        "coordinate_descent_check_all_directions",
        "shape_padding",
        "epilogue_fusion",
        "max_autotune_gemm",
        "fx_graph_cache",
        "assume_aligned_inputs",
        "comprehensive_padding",
        "decompose_mem_bound_mm",
        "triton.cudagraphs",
    }
)


class RingAttnFunc(str, Enum):
    """Enum class for supported `ring-flash-attn` implementations"""

    VARLEN_LLAMA3 = "varlen_llama3"
    BATCH_RING = "batch_ring"
    # VARLEN_RING = "varlen_ring"
    # VARLEN_ZIGZAG = "varlen_zigzag"
    # BATCH_ZIGZAG = "batch_zigzag"
    # BATCH_STRIPE = "batch_stripe"
