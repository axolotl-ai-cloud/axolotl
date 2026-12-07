"""`get_linear_embedding_layers` against the model classes used for training."""

import pytest
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSpeechSeq2Seq
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

from axolotl.loaders.utils import get_linear_embedding_layers

MODEL_KWARGS = {
    "gpt_neox": {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "vocab_size": 64,
    },
    "falcon": {
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "vocab_size": 64,
    },
    "nemotron_h": {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "vocab_size": 64,
        "hybrid_override_pattern": "M",
    },
    "bailing_hybrid": {
        "pad_token_id": 0,
        "eos_token_id": 1,
        "num_nextn_predict_layers": 0,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "vocab_size": 64,
    },
    "cohere_asr": {
        "encoder_config": {
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "subsampling_conv_channels": 8,
            "num_mel_bins": 16,
        },
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "vocab_size": 64,
    },
    "cohere_asr_v2": {
        "encoder_config": {
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "subsampling_conv_channels": 8,
            "num_mel_bins": 16,
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
        },
        "alignment_head_config": {"word_timestamp_layer": 0, "word_boundary_layer": 0},
        "vocab_size": 64,
        "decoder_start_token_id": 5,
    },
    "llama": {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": 64,
    },
}


def _module_path(model, target):
    if target is None:
        return None
    return next(name for name, module in model.named_modules() if module is target)


@pytest.fixture(name="model")
def fixture_model(model_type):
    if model_type == "bailing_hybrid":
        pytest.importorskip("fla.ops.kda")
        from axolotl.model_support.bailing_hybrid.configuration_bailing_moe_v3 import (
            BailingMoeV3Config,
        )
        from axolotl.model_support.bailing_hybrid.modeling_bailing_moe_v3 import (
            BailingMoeV3ForCausalLM,
        )

        return BailingMoeV3ForCausalLM(BailingMoeV3Config(**MODEL_KWARGS[model_type]))
    if model_type not in CONFIG_MAPPING_NAMES:
        pytest.skip(f"{model_type} is not available in this transformers")
    config = AutoConfig.for_model(model_type, **MODEL_KWARGS[model_type])
    if config.is_encoder_decoder:
        return AutoModelForSpeechSeq2Seq.from_config(config)
    return AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize("model_type", sorted(MODEL_KWARGS))
def test_every_name_matches_an_embedding_or_head(model, model_type):
    names = get_linear_embedding_layers(model_type)
    embedding_paths = {
        _module_path(model, model.get_input_embeddings()),
        _module_path(model, model.get_output_embeddings()),
    } - {None}
    param_paths = [name for name, _ in model.named_parameters()]

    for name in names:
        matched = [path for path in embedding_paths if name in path]
        assert matched, (
            f"{model_type}: {name!r} matches no embedding or output head "
            f"among {sorted(embedding_paths)}"
        )
        assert (
            any(name in path for path in param_paths)
            or model.config.tie_word_embeddings
        ), f"{model_type}: {name!r} matches no parameter path"


@pytest.mark.parametrize("model_type", sorted(MODEL_KWARGS))
def test_input_embedding_and_output_head_are_covered(model, model_type):
    names = get_linear_embedding_layers(model_type)
    for role, module in (
        ("input embedding", model.get_input_embeddings()),
        ("output head", model.get_output_embeddings()),
    ):
        path = _module_path(model, module)
        assert any(name in path for name in names), (
            f"{model_type}: {role} {path!r} is covered by none of {names}"
        )
