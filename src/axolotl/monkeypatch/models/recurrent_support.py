"""Which recurrent / linear-attention architectures can train on packed sequences.

A packed row concatenates documents, and attention isolates them through the
mask or ``cu_seqlens``. Recurrent mixers (Mamba, GatedDeltaNet, KDA, short
convolutions) carry state along the row instead, so each one needs a boundary
signal (``seq_idx`` or ``cu_seqlens``) threaded into its kernel, and each rank
under context parallelism needs the previous rank's final state. Neither
failure raises: the loss just quietly trains on cross-document state.
"""

# model types with a sample-packing boundary patch (or native handling)
PACKING_PATCHED = frozenset(
    {
        "bailing_hybrid",
        "bamba",
        "falcon_h1",
        "falcon_mamba",
        "granitemoehybrid",
        "kimi_linear",
        "lfm2",
        "lfm2_moe",
        "mamba",
        "mamba2",
        "nemotron_h",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_5_text",
        "qwen3_next",
        "qwen4",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4_text",
    }
)

# recurrent model types whose mixers never see a document boundary
PACKING_UNSUPPORTED = frozenset(
    {
        "inkling",
        "jamba",
        "minimax",
        "olmo_hybrid",
        "zamba",
        "zamba2",
    }
)

RECURRENT_MODEL_TYPES = PACKING_PATCHED | PACKING_UNSUPPORTED

# async GRPO's tree attention ignores the attention mask that carries their QSA top-k selection
QSA_MODEL_TYPES = frozenset(
    {
        "qwen4",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4_text",
    }
)

ATTENTION_LAYER_TYPES = frozenset({"full_attention", "sliding_attention"})


def recurrent_layer_types(config) -> set[str]:
    """The ``layer_types`` of a model config that are not attention."""
    text_config = config.get_text_config()
    return set(getattr(text_config, "layer_types", None) or []) - ATTENTION_LAYER_TYPES


def packs_async_grpo_rollouts(cfg) -> bool:
    """Async GRPO (and structured EBFT on it) packs every rank's rollouts into one row."""
    trl = getattr(cfg, "trl", None)
    if not (trl and trl.async_prefetch):
        return False
    rl = getattr(cfg, "rl", None)
    if rl in ("grpo", "gdpo"):
        return True
    return rl == "ebft" and (getattr(cfg, "ebft", None) or {}).get("mode") != "strided"


def trains_on_packed_rows(cfg) -> bool:
    """Whether batches concatenate samples, each starting where position_ids restart at 0."""
    return bool(
        getattr(cfg, "sample_packing", False)
        or getattr(cfg, "batch_flattening", False)
        or packs_async_grpo_rollouts(cfg)
    )


def packing_patch_needed(cfg) -> bool:
    """Whether packed rows need axolotl's boundary patch."""
    if not trains_on_packed_rows(cfg):
        return False
    if packs_async_grpo_rollouts(cfg):
        from axolotl.monkeypatch.models.tree_packing import hooked_model_types

        # tree-recurrence's hooks need the stock forwards
        return cfg.model_config_type not in hooked_model_types()
    return True


def validate_recurrent_model_config(cfg, model_config=None) -> None:
    """Raise when a recurrent architecture would silently train on leaked state."""
    model_type = cfg.model_config_type or ""
    async_rows = packs_async_grpo_rollouts(cfg)
    if model_type not in RECURRENT_MODEL_TYPES:
        if not (async_rows and model_config is not None):
            return
        layers = recurrent_layer_types(model_config)
        if layers:
            raise ValueError(
                f"Async GRPO packs rollouts into rows, but model_type={model_type} "
                f"has {sorted(layers)} layers with no packed-sequence boundary "
                "handling, so their state would leak across packed samples. Train "
                "it with synchronous GRPO (without `trl.async_prefetch`)."
            )
        return

    if (cfg.sample_packing or cfg.batch_flattening) and (
        model_type in PACKING_UNSUPPORTED
    ):
        raise ValueError(
            f"sample_packing / batch_flattening is not supported for model_type="
            f"{model_type}: its recurrent layers have no packed-sequence boundary "
            "handling, so state would leak across packed samples. Set "
            "`sample_packing: false` and `batch_flattening: false`."
        )
    if async_rows and model_type in QSA_MODEL_TYPES:
        raise ValueError(
            f"Async GRPO is not supported for model_type={model_type}: its tree "
            "attention ignores the QSA top-k selection, so the sparse attention layers "
            "would train dense. Train it with synchronous GRPO (without "
            "`trl.async_prefetch`)."
        )
    if async_rows and model_type in PACKING_UNSUPPORTED:
        raise ValueError(
            f"Async GRPO packs rollouts into rows, but model_type={model_type} has "
            "recurrent layers with no packed-sequence boundary handling, so state "
            "would leak across packed samples. Train it with synchronous GRPO "
            "(without `trl.async_prefetch`)."
        )


def reject_past_recording(cache, layer_idx: int, owner: str) -> None:
    """Refuse a cache that records past states for a later ``crop`` (assisted,
    prompt-lookup and MTP decoding): ``owner``'s forward keeps only the final
    recurrent state, so a rollback would restore the wrong one."""
    is_recording_past = getattr(cache, "is_recording_past", None)
    if is_recording_past is None:
        return
    # generate() on mps defers its stop check by recording past states of any croppable cache
    try:
        cache.layers[layer_idx].is_croppable = False
    except AttributeError:
        cache.layers[layer_idx]._is_croppable = False
    if is_recording_past(layer_idx):
        raise ValueError(
            f"{owner} under Axolotl does not support assisted, prompt-lookup or MTP "
            "decoding: its recurrent layers cannot roll their state back. Generate "
            "without an assistant model or prompt lookup."
        )
