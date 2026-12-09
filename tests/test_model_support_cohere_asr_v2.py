"""Cohere Transcribe 2 descriptor: registry lookup, processor matching, run validation."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from axolotl.model_support import (
    ModelHookContext,
    ModelHookPhase,
    get_model_support,
    get_model_support_for_processor,
    resolve_model_support,
    run_model_support_hooks,
)
from axolotl.utils.dict import DictDefault
from axolotl.utils.nf4 import architecture_skip_modules

pytest.importorskip("transformers.models.cohere_asr_v2")


def _cfg(**overrides):
    cfg = DictDefault(
        model_config_type="cohere_asr_v2",
        sequence_len=448,
        skip_prepare_dataset=True,
        asr=DictDefault(language="en", prompt_options={"transcript_mode": "verbatim"}),
    )
    cfg.update(overrides)
    return cfg


def _run_configure(cfg):
    model_config = SimpleNamespace(
        decoder_config=SimpleNamespace(max_position_embeddings=4096)
    )
    with patch("axolotl.model_support.templates.find_spec", return_value=object()):
        run_model_support_hooks(
            get_model_support("cohere_asr_v2"),
            ModelHookPhase.CONFIGURE_RUN,
            ModelHookContext(cfg=cfg, model_config=model_config),
        )


def test_registered_on_speech_family():
    support = get_model_support("cohere_asr_v2")
    assert resolve_model_support(support).family == "speech_seq2seq"
    assert support is not get_model_support("cohere_asr")


def test_matches_only_its_processor():
    from transformers.models.cohere_asr import CohereAsrProcessor
    from transformers.models.cohere_asr_v2 import CohereAsrV2Processor

    v2 = object.__new__(CohereAsrV2Processor)
    assert get_model_support_for_processor(v2) is get_model_support("cohere_asr_v2")
    v1 = object.__new__(CohereAsrProcessor)
    assert get_model_support_for_processor(v1) is get_model_support("cohere_asr")


@pytest.mark.parametrize(
    "overrides",
    [
        {"attn_implementation": "xformers"},
        {"attn_implementation": "sage"},
        {"attn_implementation": "flash_attention_2"},
        {"attn_implementation": "flex_attention"},
        {"sequence_len": 4097},
        {"eval_sequence_len": 4097},
        {"sequence_len": 6},
        {"asr": DictDefault(language="en", prompt_options={"transcript_mode": "x"})},
        {"asr": DictDefault(language="en", prompt_options={"mode": "clean"})},
        {"torch_compile": True, "liger_rms_norm": True},
    ],
)
def test_configure_run_rejects(overrides):
    with pytest.raises(ValueError):
        _run_configure(_cfg(**overrides))


@pytest.mark.parametrize("attn", [None, "sdpa", "eager"])
def test_configure_run_accepts(attn):
    _run_configure(_cfg(sequence_len=4096, attn_implementation=attn))


def test_liger_declared_supported():
    from axolotl.model_support.base import Supported

    support = get_model_support("cohere_asr_v2")
    assert isinstance(resolve_model_support(support).capabilities["liger"], Supported)


def test_transcript_mode_defaults_to_verbatim():
    cfg = _cfg(asr=DictDefault(language="en"))
    _run_configure(cfg)
    assert cfg.asr.prompt_options == {"transcript_mode": "verbatim"}


def _tiny_model():
    from transformers import AutoConfig, AutoModelForSpeechSeq2Seq

    config = AutoConfig.for_model(
        "cohere_asr_v2",
        encoder_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "subsampling_conv_channels": 8,
            "num_mel_bins": 16,
        },
        decoder_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
        },
        alignment_head_config={
            "word_timestamp_layer": 0,
            "vocab_size": 8,
            "word_boundary_layer": 0,
            "hidden_size": 16,
        },
        vocab_size=64,
        decoder_start_token_id=5,
    )
    return AutoModelForSpeechSeq2Seq.from_config(config)


def _run_model_hook(phase, model):
    run_model_support_hooks(
        get_model_support("cohere_asr_v2"),
        phase,
        ModelHookContext(cfg=_cfg(), model=model),
    )


def test_word_heads_frozen_after_build():
    model = _tiny_model()
    _run_model_hook(ModelHookPhase.AFTER_BASE_MODEL_BUILD, model)
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    assert frozen and all(name.startswith("alignment_head.") for name in frozen)
    assert any(".word_timestamp_head." in name for name in frozen)
    assert any(".word_boundary_head." in name for name in frozen)


def test_lora_on_word_heads_rejected():
    from peft import LoraConfig, get_peft_model

    model = _tiny_model()
    targets = ["q_proj", "encoder_projection"]
    peft_model = get_peft_model(model, LoraConfig(r=2, target_modules=targets))
    with pytest.raises(ValueError, match="timestamp heads"):
        _run_model_hook(ModelHookPhase.AFTER_ADAPTER_LOAD, peft_model)
    saved = LoraConfig(
        r=2, target_modules=["q_proj"], modules_to_save=["word_boundary_head"]
    )
    with pytest.raises(ValueError, match="timestamp heads"):
        _run_model_hook(
            ModelHookPhase.AFTER_ADAPTER_LOAD, get_peft_model(_tiny_model(), saved)
        )
    clean = get_peft_model(_tiny_model(), LoraConfig(r=2, target_modules=["q_proj"]))
    _run_model_hook(ModelHookPhase.AFTER_ADAPTER_LOAD, clean)


def test_4bit_skips_fp32_heads():
    assert set(architecture_skip_modules("cohere_asr_v2")) == {
        "proj_out",
        "alignment_head",
    }
