"""Cohere Transcribe 2 (cohere_asr_v2) model support: FastConformer encoder + GQA decoder."""

from axolotl.model_support.base import ModelSupport, Supported
from axolotl.model_support.profile import (
    ModelHookContext,
    ModelHookPhase,
    ModelHooks,
    ModelMatchers,
    ModelProfile,
)
from axolotl.model_support.registry import register_model_support
from axolotl.model_support.templates import SPEECH_SEQ2SEQ
from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)

# decoder start token + the chat template's five prompt tokens
_DECODER_PROMPT_LEN = 6
# flash is unvalidated, flex exceeds sm_86 shared memory at head_dim 160, xformers/sage are causal-only
_ATTN_IMPLEMENTATIONS = (None, "sdpa", "eager")
# the chat template's transcript modes
_TRANSCRIPT_MODES = ("verbatim", "clean")
# word timestamp and boundary heads, kept in fp32 by the model
_ALIGNMENT_HEAD = "alignment_head"


def _matches_processor(processor) -> bool:
    try:
        from transformers.models.cohere_asr_v2 import CohereAsrV2Processor
    except ImportError:
        return False
    return isinstance(processor, CohereAsrV2Processor)


def _validate(context: ModelHookContext) -> None:
    cfg = context.cfg
    if cfg.attn_implementation not in _ATTN_IMPLEMENTATIONS:
        raise ValueError(
            f"attn_implementation: {cfg.attn_implementation} is not supported for "
            f"cohere_asr_v2; use one of {[a for a in _ATTN_IMPLEMENTATIONS if a]}."
        )
    decoder_config = getattr(context.model_config, "decoder_config", None)
    max_positions = getattr(decoder_config, "max_position_embeddings", None)
    for key in ("sequence_len", "eval_sequence_len"):
        if cfg[key] is None:
            continue
        if max_positions and cfg[key] > max_positions:
            raise ValueError(
                f"{key} ({cfg[key]}) exceeds the cohere_asr_v2 decoder's "
                f"max_position_embeddings ({max_positions})."
            )
        if cfg[key] <= _DECODER_PROMPT_LEN:
            raise ValueError(
                f"{key} ({cfg[key]}) must exceed the cohere_asr_v2 decoder prompt "
                f"length ({_DECODER_PROMPT_LEN}) to leave room for transcript tokens."
            )
    prompt_options = dict(cfg.asr.prompt_options or {})
    unknown = set(prompt_options) - {"transcript_mode"}
    if unknown:
        raise ValueError(
            f"Unknown asr.prompt_options {sorted(unknown)} for cohere_asr_v2; its "
            "prompt only takes transcript_mode."
        )
    # the processor's own default; its chat template has no fallback
    prompt_options.setdefault("transcript_mode", "verbatim")
    if prompt_options["transcript_mode"] not in _TRANSCRIPT_MODES:
        raise ValueError(
            f"asr.prompt_options.transcript_mode must be one of {list(_TRANSCRIPT_MODES)} "
            f"for cohere_asr_v2, got {prompt_options['transcript_mode']!r}."
        )
    cfg.asr.prompt_options = prompt_options
    if cfg.torch_compile and any(
        cfg[flag] for flag in ("liger_rms_norm", "liger_glu_activation", "liger_rope")
    ):
        raise ValueError(
            "Liger kernels with torch_compile crash in Dynamo for cohere_asr_v2; "
            "disable either torch_compile or the liger_* flags."
        )
    if cfg.asr.punctuation is False:
        LOG.warning(
            "asr.punctuation: false is ignored for cohere_asr_v2; its prompt always "
            "requests punctuated, cased output."
        )


def _is_word_head(name: str) -> bool:
    return name.startswith(f"{_ALIGNMENT_HEAD}.") or f".{_ALIGNMENT_HEAD}." in name


def _freeze_word_heads(context: ModelHookContext) -> None:
    # the timestamp heads get no loss; frozen, DDP needs no unused-parameter search
    model = context.model
    assert model is not None
    for name, parameter in model.named_parameters():
        if _is_word_head(name):
            parameter.requires_grad_(False)


def _reject_trainable_word_heads(context: ModelHookContext) -> None:
    model = context.model
    assert model is not None
    offenders = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and _is_word_head(name)
    ]
    if offenders:
        raise ValueError(
            f"The cohere_asr_v2 timestamp heads get no loss but have trainable "
            f"parameters {offenders[:3]}; keep them out of lora_modules_to_save, and "
            "with lora_target_linear set lora_exclude_modules: [encoder_projection]."
        )


@register_model_support
class CohereAsrV2Support(ModelSupport):
    """Descriptor for Cohere Transcribe 2 and Transcribe 2 Nano."""

    model_types = ("cohere_asr_v2",)
    profile = ModelProfile(
        family=SPEECH_SEQ2SEQ,
        capabilities={
            "liger": Supported(
                "rms_norm, glu_activation and rope; cross entropy is not patched."
            ),
        },
        matchers=ModelMatchers(processor=_matches_processor),
        hooks=ModelHooks(
            by_phase={
                ModelHookPhase.CONFIGURE_RUN: (_validate,),
                ModelHookPhase.AFTER_BASE_MODEL_BUILD: (_freeze_word_heads,),
                ModelHookPhase.AFTER_ADAPTER_LOAD: (_reject_trainable_word_heads,),
            }
        ),
    )
