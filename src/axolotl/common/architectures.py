"""
Common architecture specific constants
"""

MOE_ARCH_BLOCK = {
    "dbrx": "DbrxFFN",
    "jamba": "JambaSparseMoeBlock",
    "jetmoe": [
        "JetMoeMoA",
        "JetMoeMoE",
    ],
    "mixtral": "MixtralSparseMoeBlock",
    "qwen2_moe": "Qwen2MoeSparseMoeBlock",
    "qwen3_moe": "Qwen3MoeSparseMoeBlock",
    "qwen3_5_moe": "Qwen3_5MoeSparseMoeBlock",
    "qwen3_vl_moe": "Qwen3VLMoeTextSparseMoeBlock",
    "qwen4_exp_text": "Qwen4ExpTextSparseMoeBlock",
    "qwen4_moe_text": "Qwen4MoeTextSparseMoeBlock",
    "deepseek_v2": "DeepseekV2MoE",
    "deepseek_v3": "DeepseekV3MoE",
    "mistral4": "Mistral4MoE",
    "mistral_large4_text": "MistralLarge4TextMoE",
    "gpt_oss": "GptOssDecoderLayer",
    "lfm2_moe": "Lfm2MoeSparseMoeBlock",
    "afmoe": "AfmoeMoE",
    "glm4_moe": "Glm4MoeDecoderLayer",
    "glm4_moe_lite": "Glm4MoeLiteDecoderLayer",
    "glm_moe_dsa": "GlmMoeDsaDecoderLayer",
    "glm5_next_text": "Glm5NextTextMoE",
    "nemotron_h": "NemotronHMoE",
    "minimax_m2": "MiniMaxM2SparseMoeBlock",
    "mimo_v2": "MiMoV2FlashMoE",
    "bailing_hybrid": "BailingMoeV3SparseMoeBlock",
}
