"""Canonical configuration gate for the Ascend NPU scope.

The plugin validates the raw config dict before Axolotl's own schema
validation/patching runs. Only configurations inside the validated scope are
accepted; anything else raises :class:`NotImplementedError` with a clear
message instead of failing later on an unsupported kernel.

This module is the single source of truth for the plugin's *own* NPU config
scope: both :meth:`NpuPlugin.register <axolotl_npu.plugin.NpuPlugin.register>`
and the runtime attention patch call the helpers defined here.

Field ownership (no duplicate NPU gates):

* This module is self-contained and never relies on upstream
  ``is_torch_npu_available()`` or upstream ``check_npu_config`` to reject
  unsupported settings. Upstream only allows ``sdpa`` on validated Ascend
  910B3 devices; the plugin gate owns attention normalization/rejection
  (including legacy attention flags), ``load_in_4bit`` / ``load_in_8bit`` /
  ``tf32`` rejection, the supported optimizer allowlist, FSDP / tensor /
  context / sequence parallelism rejection, and the remaining plugin-specific
  config scope (CUDA-only kernels/losses, profilers, fp8, deepspeed, packing,
  torch.compile, etc.).
"""

from __future__ import annotations

import importlib.metadata
import logging
from collections.abc import Mapping, MutableMapping
from typing import Any

from packaging.version import InvalidVersion, Version

from ._util import cfg_enabled, cfg_get

LOG = logging.getLogger(__name__)

MIN_AXOLOTL_VERSION = "0.22.1.dev0"
MAX_AXOLOTL_VERSION = "0.22.2.dev0"

# Canonical attention allowlist. ``None`` means "unset".
SUPPORTED_ATTENTION_IMPLS = (None, "eager", "sdpa")
_SUPPORTED_ATTENTION_NAMES = tuple(
    value for value in SUPPORTED_ATTENTION_IMPLS if isinstance(value, str)
)
SUPPORTED_OPTIMIZERS = (
    None,
    "",
    "adamw_torch",
    "adamw_torch_fused",
    "adamw_torch_npu_fused",
)

# Validated training scope: only LoRA adapter training and DPO RL are claimed.
SUPPORTED_ADAPTERS = ("lora",)
SUPPORTED_RL_OBJECTIVES = (None, "", "dpo")
# ``rl: dpo`` also accepts TRL loss selectors; non-DPO objectives expressed
# through ``dpo_loss_type`` (such as IPO) remain outside the validated scope.
UNSUPPORTED_DPO_LOSS_TYPES = ("ipo", "kto_pair")
VALIDATED_MODEL_FAMILY_MARKERS = ("qwen2", "llama", "smollm")

# Legacy boolean attention flags present in the upstream Axolotl schema
# (see ``axolotl/utils/schemas/enums.py:LEGACY_ATTN_FLAG_TO_IMPL``).
# Only eager/sdpa have an NPU equivalent and can be canonicalized.
_LEGACY_ATTENTION_SUPPORTED = {
    "sdp_attention": "sdpa",
    "eager_attention": "eager",
}

# Legacy attention flags that enable backends outside the NPU scope.
_REJECTED_LEGACY_ATTENTION_FLAGS = (
    "xformers_attention",
    "sage_attention",
    "flex_attention",
    "flash_attention",
)

# Boolean-ish / config flags that must stay disabled on NPU. This includes the
# quantization/tf32 flags owned by the plugin itself instead of upstream
# ``check_npu_config`` (which depends on ``is_torch_npu_available()``).
_REJECTED_FLAGS = (
    "quantize_moe_experts",
    "qlora_sharded_model_loading",
    "sample_packing",
    "sdpa_varlen",
    "load_in_4bit",
    "load_in_8bit",
    "tf32",
    "fp8",
    "fp8_enable_fsdp_float8_all_gather",
    "torch_compile",
    "layer_offloading",
    "flash_attn_cross_entropy",
    "flash_attn_fuse_mlp",
    "ring_attn_func",
    "gptq",
    "use_onebitllms",
    "cut_cross_entropy",
    "flash_optimum",
    "dpo_use_liger_kernel",
    "use_kernels",
    # CUDA-only / unvalidated kernels and loss implementations (upstream schema
    # defaults are None/False; any enabled/non-empty value is out of scope).
    "fused_attn_kernel",
    "gemma4_hybrid_attn_impl",
    "tiled_mlp",
    "use_eaft",
    "use_dft",
    "deepcompile",
)

# Activation offloading targets (offloaded to CPU/disk instead of recomputing).
# Plain activation checkpointing remains allowed; only enabled offload settings
# are rejected.
_ACTIVATION_OFFLOAD_TARGETS = ("hidden_states", "all", "selective")
_LEGACY_OFFLOAD_GRADIENT_CHECKPOINTING_VALUES = ("offload", "offload_disk")

# Explicitly enabled CUDA-only LoRA Triton kernels. Unset keys are allowed and
# handled by the auto-enable patch; `lora_embedding_kernel` has an NPU-safe
# implementation and stays allowed.
_REJECTED_LORA_KERNEL_FLAGS = (
    "lora_mlp_kernel",
    "lora_qkv_kernel",
    "lora_o_kernel",
)

# CUDA-only debug profilers.
_CUDA_ONLY_PROFILER_FLAGS = (
    "profiler_steps",
    "sync_profiler_steps",
)

# Configuration-like keys that are out of scope whenever explicitly supplied
# (unset/None/False/empty-string stays allowed).
_REJECTED_CONFIG_KEYS = (
    "deepspeed",
    "fp8_config",
    "model_quantization_config",
    "qat",
    "quantization",
)

# Parallelism dimensions outside the validated single-device / DDP scope.
# Values of 1 or None (unset) are allowed; only > 1 is rejected.
_REJECTED_PARALLEL_SIZE_KEYS = (
    "tensor_parallel_size",
    "dp_replicate_size",
    "expert_parallel_size",
    "context_parallel_size",
    "sequence_parallel_degree",
    "dp_shard_size",
)


def _cfg_set(cfg: Any, key: str, value: Any) -> None:
    if cfg is None:
        return
    if isinstance(cfg, MutableMapping):
        cfg[key] = value
        return
    try:
        setattr(cfg, key, value)
        return
    except Exception:
        pass
    try:
        cfg[key] = value
    except Exception:
        pass


def _cfg_pop(cfg: Any, key: str) -> None:
    if cfg is None:
        return
    if isinstance(cfg, MutableMapping):
        cfg.pop(key, None)
        return
    try:
        delattr(cfg, key)
        return
    except Exception:
        pass
    try:
        cfg.pop(key, None)
    except Exception:
        try:
            setattr(cfg, key, None)
        except Exception:
            pass


def _is_enabled(value: Any) -> bool:
    return cfg_enabled(value)


def _is_structured_config(value: Any) -> bool:
    """Whether ``value`` is a mapping or an attribute-style config object."""
    if isinstance(value, Mapping):
        return True
    if value is None or isinstance(
        value, (str, bytes, bytearray, bool, int, float, list, tuple, set)
    ):
        return False
    return True


def _normalized_token(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip().lower()
    return str(getattr(value, "value", value)).strip().lower()


def _warn_unvalidated_model_family(cfg: Any) -> None:
    model = cfg_get(cfg, "base_model")
    if model is None:
        model = cfg_get(cfg, "model")
    if not isinstance(model, str) or not model.strip():
        return
    lowered = model.strip().lower()
    if any(marker in lowered for marker in VALIDATED_MODEL_FAMILY_MARKERS):
        return
    LOG.warning(
        "axolotl-npu: model %r is outside the validated model families "
        "(Qwen2/Llama/SmolLM2); NPU support is not claimed for this checkpoint",
        model,
    )


def _gt_one(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return float(value) > 1
    except (TypeError, ValueError):
        return False


def _reject(key: str, value: Any, reason: str | None = None) -> None:
    detail = f" ({reason})" if reason else ""
    raise NotImplementedError(
        f"{key}={value!r} is not supported on Ascend NPU{detail}. "
        "Disable it or choose one of the supported alternatives."
    )


def normalize_attention_implementation(value: Any) -> str | None:
    """Normalize and validate a single ``attn_implementation`` value.

    Canonical rule:
      * ``None`` (unset / null) stays ``None``.
      * Strings are stripped and lower-cased before matching.
      * After normalization only ``"eager"`` and ``"sdpa"`` are accepted.
      * Empty/whitespace-only strings, non-strings, and unknown values are
        rejected with :class:`NotImplementedError`.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise NotImplementedError(
            f"attn_implementation={value!r} is not supported on Ascend NPU; "
            f"supported values are None, {', '.join(repr(v) for v in _SUPPORTED_ATTENTION_NAMES)}."
        )
    normalized = value.strip().lower()
    if normalized == "":
        raise NotImplementedError(
            "attn_implementation='' is not supported on Ascend NPU; "
            f"leave it unset or set one of {', '.join(repr(v) for v in _SUPPORTED_ATTENTION_NAMES)}."
        )
    if normalized not in SUPPORTED_ATTENTION_IMPLS:
        raise NotImplementedError(
            f"attn_implementation={value!r} is not supported on Ascend NPU; "
            f"supported values are {', '.join(repr(v) for v in _SUPPORTED_ATTENTION_NAMES)}, or unset."
        )
    return normalized


def validate_attention_config(cfg: Any) -> str | None:
    """Validate and canonicalize the attention configuration for NPU.

    Upstream's schema defines legacy boolean attention flags
    (``sdp_attention``, ``eager_attention``, ``flash_attention``,
    ``xformers_attention``, ``sage_attention``, ``flex_attention``). This
    gate applies the following rules:

    * Explicit ``attn_implementation`` is validated with
      :func:`normalize_attention_implementation` and written back in
      canonical form when it differs (e.g. ``" SDPA "`` -> ``"sdpa"``).
    * ``sdp_attention: true`` / ``eager_attention: true`` are normalized to
      ``attn_implementation`` ``"sdpa"`` / ``"eager"`` only when no explicit
      ``attn_implementation`` is present (``None`` counts as unset). The
      legacy flag is popped and the canonical key is set in place.
    * Combining an explicit ``attn_implementation`` with any enabled legacy
      flag is an error.
    * Enabling multiple legacy flags at once is an error.
    * Unsupported legacy backends (xformers/sage/flex/flash) are rejected
      whenever enabled, even without an explicit ``attn_implementation``.

    Returns the canonical attention implementation (or ``None`` when unset).
    """
    raw_attn = cfg_get(cfg, "attn_implementation")
    canonical = normalize_attention_implementation(raw_attn)

    for flag in _REJECTED_LEGACY_ATTENTION_FLAGS:
        value = cfg_get(cfg, flag)
        if _is_enabled(value):
            _reject(
                flag,
                value,
                "legacy attention backend is outside Ascend NPU scope; "
                "use attn_implementation 'sdpa' or 'eager'",
            )

    enabled_supported = [
        flag for flag in _LEGACY_ATTENTION_SUPPORTED if _is_enabled(cfg_get(cfg, flag))
    ]

    if raw_attn is not None:
        if enabled_supported:
            flags = ", ".join(enabled_supported)
            raise NotImplementedError(
                f"attn_implementation={raw_attn!r} cannot be combined with "
                f"legacy attention flags ({flags}) on Ascend NPU; set only "
                "attn_implementation to 'eager' or 'sdpa'."
            )
        if canonical != raw_attn:
            _cfg_set(cfg, "attn_implementation", canonical)
        return canonical

    if len(enabled_supported) > 1:
        raise NotImplementedError(
            "Conflicting legacy attention flags enabled on Ascend NPU: "
            f"{', '.join(enabled_supported)}. Enable at most one of "
            "'sdp_attention' (sdpa) or 'eager_attention' (eager)."
        )
    if enabled_supported:
        flag = enabled_supported[0]
        canonical = _LEGACY_ATTENTION_SUPPORTED[flag]
        _cfg_set(cfg, "attn_implementation", canonical)
        _cfg_pop(cfg, flag)
        return canonical
    return None


def _reject_activation_offloading(cfg: Any) -> None:
    """Reject activation offloading settings on Ascend NPU.

    Handles both the raw pre-migration keys passed to ``plugin.register`` and
    the migrated ``activation_checkpointing`` block seen by the Pydantic
    validation hook. Plain activation checkpointing without offloading stays
    allowed.
    """
    block = cfg_get(cfg, "activation_checkpointing")
    if _is_structured_config(block):
        offload = cfg_get(block, "offload")
        if offload is not None and offload is not False:
            if _is_structured_config(offload):
                for target in _ACTIVATION_OFFLOAD_TARGETS:
                    value = cfg_get(offload, target)
                    if _is_enabled(value):
                        _reject(
                            f"activation_checkpointing.offload.{target}",
                            value,
                            "activation offloading is not supported on Ascend "
                            "NPU; keep offload targets at 'none'",
                        )
                disk = cfg_get(offload, "disk")
                if _is_enabled(disk):
                    _reject(
                        "activation_checkpointing.offload.disk",
                        disk,
                        "disk activation offloading is not supported on Ascend NPU",
                    )
            elif _is_enabled(offload):
                _reject(
                    "activation_checkpointing.offload",
                    offload,
                    "activation offloading is not supported on Ascend NPU; "
                    "set offload targets to 'none'",
                )

        # Nested forms accepted by the schema / legacy selective offload.
        kwargs = cfg_get(block, "kwargs")
        if _is_structured_config(kwargs):
            kwargs_offload = cfg_get(kwargs, "offload")
            if _is_enabled(kwargs_offload):
                _reject(
                    "activation_checkpointing.kwargs.offload",
                    kwargs_offload,
                    "activation offloading is not supported on Ascend NPU",
                )

        selective_block = cfg_get(block, "selective")
        if _is_structured_config(selective_block):
            selective_offload = cfg_get(selective_block, "offload")
            if _is_enabled(selective_offload):
                _reject(
                    "activation_checkpointing.selective.offload",
                    selective_offload,
                    "selective activation offloading is not supported on Ascend NPU",
                )

    # Legacy/pre-migration activation offloading keys.
    activation_offloading = cfg_get(cfg, "activation_offloading")
    if _is_enabled(activation_offloading):
        _reject(
            "activation_offloading",
            activation_offloading,
            "activation offloading is not supported on Ascend NPU; "
            "remove the legacy key",
        )

    gradient_checkpointing = cfg_get(cfg, "gradient_checkpointing")
    if (
        _normalized_token(gradient_checkpointing)
        in _LEGACY_OFFLOAD_GRADIENT_CHECKPOINTING_VALUES
    ):
        _reject(
            "gradient_checkpointing",
            gradient_checkpointing,
            "checkpoint offloading is not supported on Ascend NPU; "
            "use plain activation checkpointing instead",
        )

    gradient_checkpointing_kwargs = cfg_get(cfg, "gradient_checkpointing_kwargs")
    if _is_structured_config(gradient_checkpointing_kwargs):
        kwargs_offload = cfg_get(gradient_checkpointing_kwargs, "offload")
        if _is_enabled(kwargs_offload):
            _reject(
                "gradient_checkpointing_kwargs.offload",
                kwargs_offload,
                "activation offloading is not supported on Ascend NPU",
            )

    selective_checkpointing = cfg_get(cfg, "selective_checkpointing")
    if _is_structured_config(selective_checkpointing):
        selective_offload = cfg_get(selective_checkpointing, "offload")
        if _is_enabled(selective_offload):
            _reject(
                "selective_checkpointing.offload",
                selective_offload,
                "selective activation offloading is not supported on Ascend NPU",
            )


def validate_adapter_scope(cfg: Any) -> None:
    """Reject configs outside the validated LoRA adapter training scope.

    This gate is shared by config validation (for unambiguous non-inference
    configs) and the ``ModelLoader`` wrapper (where the effective inference
    mode is authoritative even when ``strict: true`` dropped the CLI
    ``inference=True`` override before plugin registration).
    """
    adapter = _normalized_token(cfg_get(cfg, "adapter"))
    if adapter not in SUPPORTED_ADAPTERS:
        _reject(
            "adapter",
            cfg_get(cfg, "adapter"),
            "only LoRA adapter training is validated on Ascend NPU; "
            "full fine-tune is not supported",
        )


def _check_dependency_versions() -> None:
    """Fail closed when the installed axolotl version is out of scope.

    The plugin patches upstream loader/trainer internals, so only the
    validated axolotl release series is supported.
    """
    try:
        axolotl_version = importlib.metadata.version("axolotl")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "axolotl-npu could not determine the installed axolotl version "
            "(package 'axolotl' not found); supported range is "
            f">={MIN_AXOLOTL_VERSION},<{MAX_AXOLOTL_VERSION}."
        ) from exc
    try:
        parsed_axolotl = Version(axolotl_version)
    except InvalidVersion as exc:
        raise RuntimeError(
            "axolotl-npu could not parse the installed axolotl version "
            f"{axolotl_version!r}; supported range is "
            f">={MIN_AXOLOTL_VERSION},<{MAX_AXOLOTL_VERSION}."
        ) from exc
    if not (
        Version(MIN_AXOLOTL_VERSION) <= parsed_axolotl < Version(MAX_AXOLOTL_VERSION)
    ):
        raise RuntimeError(
            f"axolotl-npu requires axolotl >={MIN_AXOLOTL_VERSION},"
            f"<{MAX_AXOLOTL_VERSION} (validated with {MIN_AXOLOTL_VERSION}); "
            f"found {axolotl_version!r}. Install a supported axolotl version."
        )


def validate_npu_config(cfg: Any) -> None:
    """Reject configurations outside the plugin's Ascend NPU scope.

    Accepts the raw (pre-normalization) user config dict, matching what
    plugins receive in ``register(cfg)``. This function intentionally validates
    only user-supplied configuration, never internal derived objects such as
    ``ParallelismConfig`` (whose internal DDP mesh may use ``dp_shard_size=2``).

    Quantization and dtype fields (``load_in_4bit`` / ``load_in_8bit`` /
    ``tf32``) are rejected here directly, without relying on upstream
    ``is_torch_npu_available()``. The optimizer allowlist below is the
    plugin's supported-optimizer scope (a broader allowlist that also rejects
    bit optimizers).
    """
    _check_dependency_versions()

    validate_attention_config(cfg)
    _reject_activation_offloading(cfg)

    large_head = cfg_get(cfg, "large_head_attention")
    if large_head is not None:
        normalized_large_head = (
            str(getattr(large_head, "value", large_head)).strip().lower()
        )
        if normalized_large_head not in ("sdpa", "auto"):
            _reject(
                "large_head_attention",
                large_head,
                "use 'sdpa' or 'auto' instead of the CUDA Triton kernel",
            )

    if _is_enabled(cfg_get(cfg, "flash_attn_d512")):
        _reject(
            "flash_attn_d512",
            cfg_get(cfg, "flash_attn_d512"),
            "CUDA Triton kernel; use `large_head_attention: sdpa`",
        )

    optimizer = cfg_get(cfg, "optimizer")
    if optimizer not in SUPPORTED_OPTIMIZERS:
        _reject(
            "optimizer",
            optimizer,
            "supported optimizers are adamw_torch, adamw_torch_fused, "
            "adamw_torch_npu_fused (or unset)",
        )

    for key in _REJECTED_FLAGS:
        value = cfg_get(cfg, key)
        if _is_enabled(value):
            _reject(key, value)

    for key in _REJECTED_LORA_KERNEL_FLAGS:
        value = cfg_get(cfg, key)
        if _is_enabled(value):
            _reject(
                key,
                value,
                "CUDA-only LoRA Triton kernels are not supported on Ascend NPU; "
                "leave it unset or set it to false",
            )

    trl_cfg = cfg_get(cfg, "trl")
    if trl_cfg is not None:
        if isinstance(trl_cfg, Mapping):
            use_liger_loss = trl_cfg.get("use_liger_loss")
        else:
            use_liger_loss = getattr(trl_cfg, "use_liger_loss", None)
        if _is_enabled(use_liger_loss):
            _reject(
                "trl.use_liger_loss",
                use_liger_loss,
                "Liger loss is not validated on Ascend NPU",
            )

    for key in _CUDA_ONLY_PROFILER_FLAGS:
        value = cfg_get(cfg, key)
        if _is_enabled(value):
            _reject(
                key,
                value,
                "CUDA-only profiler is not supported on Ascend NPU",
            )

    for key in _REJECTED_CONFIG_KEYS:
        value = cfg_get(cfg, key)
        if value is not None and value is not False and value != "":
            _reject(key, value)

    # torch.compile configuration is rejected whenever supplied, including
    # explicit mode/options even if torch_compile itself is falsey.
    for key in ("torch_compile_mode", "torch_compile_options"):
        value = cfg_get(cfg, key)
        if value is not None:
            _reject(key, value, "torch.compile is not validated on Ascend NPU")

    # FSDP is out of scope whenever actually enabled by the user. ``fsdp:
    # false``, unset ``fsdp_config`` and the default ``fsdp_version`` pass.
    fsdp = cfg_get(cfg, "fsdp")
    if _is_enabled(fsdp):
        _reject(
            "fsdp",
            fsdp,
            "FSDP is not supported on Ascend NPU; disable FSDP and use DDP",
        )

    fsdp_config = cfg_get(cfg, "fsdp_config")
    if _is_enabled(fsdp_config):
        _reject(
            "fsdp_config",
            fsdp_config,
            "FSDP configuration is not supported on Ascend NPU; "
            "leave fsdp_config unset or empty",
        )

    for key in _REJECTED_PARALLEL_SIZE_KEYS:
        value = cfg_get(cfg, key)
        if _gt_one(value):
            if key in ("context_parallel_size", "sequence_parallel_degree"):
                reason = (
                    "context/sequence parallelism is not supported on Ascend NPU; "
                    "set it to 1"
                )
            else:
                reason = (
                    "parallelism is not supported on Ascend NPU; set it to 1 "
                    "or leave it unset"
                )
            _reject(key, value, reason)

    context_parallel = cfg_get(cfg, "context_parallel")
    if isinstance(context_parallel, Mapping):
        cp_size = context_parallel.get("size")
    else:
        cp_size = getattr(context_parallel, "size", None)
    if _gt_one(cp_size):
        _reject(
            "context_parallel.size",
            cp_size,
            "context parallelism is not supported on Ascend NPU; set it to 1",
        )

    # Training-scope gate: only LoRA adapter training and DPO RL are validated.
    # Inference configs legitimately omit ``adapter`` and set ``inference: true``.
    # Under ``strict: true`` upstream ``load_cfg`` drops the CLI
    # ``inference=True`` override when the key is absent from the YAML, so the
    # adapter scope cannot be decided here. The ``ModelLoader`` wrapper is the
    # effective-mode authority: its explicit ``inference`` argument overrides a
    # YAML ``inference: true`` for training loads (normalizing cfg.inference to
    # False and re-running ``validate_adapter_scope``).
    if not _is_enabled(cfg_get(cfg, "inference")) and not _is_enabled(
        cfg_get(cfg, "strict")
    ):
        validate_adapter_scope(cfg)
    rl_objective = _normalized_token(cfg_get(cfg, "rl"))
    if rl_objective not in SUPPORTED_RL_OBJECTIVES:
        _reject(
            "rl",
            cfg_get(cfg, "rl"),
            "only DPO RL training is validated on Ascend NPU; "
            "IPO/KTO and other RL objectives are not supported",
        )

    dpo_loss_type = cfg_get(cfg, "dpo_loss_type")
    if dpo_loss_type is not None:
        if isinstance(dpo_loss_type, str):
            loss_types = [dpo_loss_type]
        elif isinstance(dpo_loss_type, Mapping):
            loss_types = list(dpo_loss_type)
        else:
            try:
                loss_types = list(dpo_loss_type)
            except TypeError:
                loss_types = [dpo_loss_type]
        for loss_type in loss_types:
            if _normalized_token(loss_type) in UNSUPPORTED_DPO_LOSS_TYPES:
                _reject(
                    "dpo_loss_type",
                    dpo_loss_type,
                    "dpo_loss_type IPO/KTO is not supported on Ascend NPU; "
                    "use a standard DPO loss such as sigmoid",
                )

    _warn_unvalidated_model_family(cfg)
