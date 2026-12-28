"""Plugin-side LoRA merge fixes for NPU hosts.

Upstream's memory-efficient merge path handles linear LoRA keys
(``lora_A.weight`` / ``lora_B.weight``) but not PEFT's embedding LoRA keys
(``lora_embedding_A`` / ``lora_embedding_B``), and it does not fail on an
adapter whose LoRA keys were never consumed.  This module keeps the fix inside
the NPU plugin package:

* ``wrap_merge_tensor_with_lora`` adds embedding LoRA merging to the upstream
  per-tensor merge step (same math as ``peft.tuners.lora.Embedding``).
* ``wrap_merge_lora_sharded_efficient`` validates the adapter before the merge
  so unsupported / tied-embedding configurations fail loudly instead of
  silently producing a partially merged checkpoint.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)

_EMBEDDING_A_RE = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_embedding_A$")
_EMBEDDING_B_RE = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_embedding_B$")
_LINEAR_LORA_RE = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_[AB]\.weight$")
_LINEAR_A_RE = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_A\.weight$")
_LINEAR_B_RE = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_B\.weight$")
_DORA_MAGNITUDE_RE = re.compile(
    r"^base_model\.model\.(?P<module>.+)\.lora_magnitude_vector$"
)
_TOKEN_DELTA_RE = re.compile(
    r"^base_model\.model\.(?P<module>.+)\.token_adapter\.trainable_tokens_delta$"
)
_BASE_LAYER_SNAPSHOT_RE = re.compile(
    r"^base_model\.model\.(?P<module>.+)\.base_layer\.weight$"
)
_MODULES_TO_SAVE_SUFFIX = ".modules_to_save.default.weight"


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            value = getter(key, default)
        except TypeError:
            try:
                value = getter(key)
            except Exception:
                value = default
        if value is not None:
            return value
    return getattr(obj, key, default)


def _resolve_base_model_path(
    base_model_path: str | Path, revision: str | None = None
) -> Path:
    path = Path(base_model_path)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(base_model_path), revision=revision))


def _adapter_config(adapter_path: Path) -> dict[str, Any]:
    config_file = adapter_path / "adapter_config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"LoRA config not found: {config_file}")
    return json.loads(config_file.read_text(encoding="utf-8"))


def _adapter_keys(
    adapter_path: Path, lora_weights: Mapping[str, Any] | None
) -> set[str]:
    if lora_weights is not None:
        return set(lora_weights)
    safetensors_file = adapter_path / "adapter_model.safetensors"
    if safetensors_file.exists():
        from safetensors import safe_open

        with safe_open(safetensors_file, framework="pt") as handle:
            return set(handle.keys())
    bin_file = adapter_path / "adapter_model.bin"
    if bin_file.exists():
        import torch

        state = torch.load(bin_file, map_location="cpu", weights_only=True)
        return set(state)
    raise FileNotFoundError(f"LoRA adapter weights not found in {adapter_path}")


def _adapter_shapes(
    adapter_path: Path, lora_weights: Mapping[str, Any] | None
) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    if lora_weights is not None:
        for key, value in lora_weights.items():
            shape = getattr(value, "shape", None)
            if shape is not None:
                try:
                    shapes[key] = tuple(int(dim) for dim in shape)
                except (TypeError, ValueError):
                    continue
        return shapes
    safetensors_file = adapter_path / "adapter_model.safetensors"
    if safetensors_file.exists():
        from safetensors import safe_open

        with safe_open(safetensors_file, framework="pt") as handle:
            for key in handle.keys():
                try:
                    shapes[key] = tuple(
                        int(dim) for dim in handle.get_slice(key).get_shape()
                    )
                except (TypeError, ValueError):
                    continue
        return shapes
    bin_file = adapter_path / "adapter_model.bin"
    if bin_file.exists():
        import torch

        state = torch.load(bin_file, map_location="cpu", weights_only=True)
        for key, value in state.items():
            shape = getattr(value, "shape", None)
            if shape is not None:
                try:
                    shapes[key] = tuple(int(dim) for dim in shape)
                except (TypeError, ValueError):
                    continue
    return shapes


def _base_weight_keys(base_path: Path) -> set[str]:
    index_files = sorted(base_path.glob("*.safetensors.index.json"))
    if not index_files:
        index_files = sorted(base_path.glob("direction_*.safetensors.index.json"))
    if index_files:
        data = json.loads(index_files[0].read_text(encoding="utf-8"))
        return set(data.get("weight_map", {}))
    safetensors_files = sorted(base_path.glob("*.safetensors"))
    if safetensors_files:
        from safetensors import safe_open

        keys: set[str] = set()
        for shard in safetensors_files:
            with safe_open(shard, framework="pt") as handle:
                keys.update(handle.keys())
        return keys
    bin_indexes = sorted(base_path.glob("*.bin.index.json"))
    if bin_indexes:
        data = json.loads(bin_indexes[0].read_text(encoding="utf-8"))
        return set(data.get("weight_map", {}))
    bin_files = sorted(base_path.glob("pytorch_model*.bin"))
    if bin_files:
        import torch

        bin_keys: set[str] = set()
        for shard in bin_files:
            state = torch.load(shard, map_location="cpu", weights_only=True)
            if isinstance(state, dict):
                bin_keys.update(state.keys())
        if bin_keys:
            return bin_keys
    return set()


def _base_config(base_path: Path) -> dict[str, Any]:
    config_file = base_path / "config.json"
    if not config_file.exists():
        return {}
    return json.loads(config_file.read_text(encoding="utf-8"))


def _fallback_renamed_key_candidates(
    clean_key: str, weight_renamings: Mapping[str, str] | None
) -> list[str]:
    if not weight_renamings:
        return []
    candidates: list[str] = []
    # Module paths lack the trailing "." that dot-terminated patterns need.
    for key in (clean_key, clean_key + "."):
        composed = key
        for src_pattern, tgt_pattern in weight_renamings.items():
            renamed = re.sub(src_pattern, tgt_pattern, key).removesuffix(".")
            if renamed != clean_key and renamed not in candidates:
                candidates.append(renamed)
            composed = re.sub(src_pattern, tgt_pattern, composed)
        composed = composed.removesuffix(".")
        if composed != clean_key and composed not in candidates:
            candidates.append(composed)
    return candidates


def _renamed_key_candidates(
    clean_key: str, weight_renamings: Mapping[str, str] | None
) -> list[str]:
    if not weight_renamings:
        return []
    try:
        from axolotl.cli.utils import lora_merge as upstream_merge

        upstream_fn = getattr(upstream_merge, "_renamed_key_candidates", None)
    except Exception:
        upstream_fn = None
    if callable(upstream_fn):
        try:
            return list(upstream_fn(clean_key, dict(weight_renamings)))
        except Exception:
            LOG.warning(
                "upstream _renamed_key_candidates failed for %s; falling back "
                "to the plugin-side rename helper",
                clean_key,
                exc_info=True,
            )
    return _fallback_renamed_key_candidates(clean_key, weight_renamings)


def _conversion_weight_renamings(base_path: Path) -> Mapping[str, str]:
    try:
        from axolotl.cli.utils import lora_merge as upstream_merge

        resolver = getattr(upstream_merge, "_get_conversion_info", None)
        if callable(resolver):
            renamings, _ = resolver(base_path)
            if isinstance(renamings, Mapping):
                return dict(renamings)
    except Exception:
        LOG.warning(
            "upstream _get_conversion_info failed for %s; falling back to no "
            "weight renamings",
            base_path,
            exc_info=True,
        )
    return {}


def _embedding_lora_keys(
    lora_state: Mapping[str, Any],
    key: str,
    weight_renamings: Mapping[str, str] | None = None,
) -> tuple[str, Any, Any] | None:
    clean_key = key[:-7] if key.endswith(".weight") else key
    candidates = [clean_key, *_renamed_key_candidates(clean_key, weight_renamings)]
    seen: set[str] = set()
    for module in candidates:
        if module in seen:
            continue
        seen.add(module)
        prefix = f"base_model.model.{module}"
        lora_a = lora_state.get(prefix + ".lora_embedding_A")
        lora_b = lora_state.get(prefix + ".lora_embedding_B")
        if lora_a is not None and lora_b is not None:
            return module, lora_a, lora_b
    return None


def _alpha_pattern_override(
    key: str,
    config: Any,
    weight_renamings: Mapping[str, str] | None = None,
) -> Any:
    alpha_pattern = _cfg_get(config, "alpha_pattern", None) or {}
    if not isinstance(alpha_pattern, Mapping) or not alpha_pattern:
        return None
    module_path = key[:-7] if key.endswith(".weight") else key
    candidates = [module_path, *_renamed_key_candidates(module_path, weight_renamings)]
    try:
        from peft.utils.other import get_pattern_key
    except Exception:
        get_pattern_key = None
    for candidate in candidates:
        if callable(get_pattern_key):
            try:
                matched = get_pattern_key(list(alpha_pattern.keys()), candidate)
            except Exception:
                matched = None
            if matched in alpha_pattern:
                return alpha_pattern[matched]
        else:
            for pattern, value in alpha_pattern.items():
                if candidate == pattern or candidate.endswith(f".{pattern}"):
                    return value
    return None


def _resolve_alpha(
    key: str,
    config: Any,
    weight_renamings: Mapping[str, str] | None = None,
) -> float:
    alpha_override = None
    resolver = None
    try:
        from axolotl.cli.utils import lora_merge as upstream_merge

        resolver = getattr(upstream_merge, "_resolve_lora_alpha_for_key", None)
    except Exception:
        resolver = None
    if callable(resolver):
        try:
            alpha_override = resolver(key, config, weight_renamings)
        except Exception:
            LOG.warning(
                "upstream _resolve_lora_alpha_for_key failed for %s; falling "
                "back to alpha_pattern/lora_alpha",
                key,
                exc_info=True,
            )
            alpha_override = None
    if alpha_override is None:
        alpha_override = _alpha_pattern_override(key, config, weight_renamings)
    if alpha_override is not None:
        return float(alpha_override)
    return float(_cfg_get(config, "lora_alpha", _cfg_get(config, "r", 1)))


def embedding_lora_scale(
    key: str,
    rank: int,
    config: Any,
    weight_renamings: Mapping[str, str] | None = None,
) -> float:
    if rank <= 0:
        raise ValueError(f"Invalid embedding LoRA rank for {key}: {rank}")
    alpha = _resolve_alpha(key, config, weight_renamings)
    if bool(_cfg_get(config, "use_rslora", False)):
        return alpha / math.sqrt(rank)
    return alpha / float(rank)


def embedding_lora_delta(
    lora_a: Any,
    lora_b: Any,
    key: str,
    config: Any,
    device: str = "cpu",
    *,
    weight_renamings: Mapping[str, str] | None = None,
) -> Any:
    import torch

    if bool(_cfg_get(config, "use_dora", False)):
        raise NotImplementedError(
            "embedding LoRA merge with use_dora is not supported on Ascend NPU; "
            "use a standard LoRA adapter or merge_method: legacy"
        )
    r = int(lora_a.shape[0])
    if r <= 0 or int(lora_b.shape[-1]) != r:
        raise ValueError(
            f"Invalid embedding LoRA shapes for {key}: "
            f"lora_embedding_A={tuple(lora_a.shape)}, "
            f"lora_embedding_B={tuple(lora_b.shape)}"
        )
    scale = embedding_lora_scale(key, r, config, weight_renamings)
    a = lora_a.to(device).to(torch.float32)
    b = lora_b.to(device).to(torch.float32)
    return (b @ a).transpose(0, 1) * scale


def _embedding_delta(
    lora_a: Any,
    lora_b: Any,
    key: str,
    config: Any,
    device: str,
    weight_renamings: Mapping[str, str] | None = None,
) -> Any:
    return embedding_lora_delta(
        lora_a,
        lora_b,
        key,
        config,
        device,
        weight_renamings=weight_renamings,
    )


def merge_embedding_tensor(
    tensor: Any,
    key: str,
    lora_state: Mapping[str, Any],
    lora_config_dict: Any,
    device: str,
    *,
    weight_renamings: Mapping[str, str] | None = None,
    retention: Any = None,
) -> tuple[Any, bool] | None:
    found = _embedding_lora_keys(lora_state, key, weight_renamings)
    if found is None:
        return None
    import torch

    module, lora_a, lora_b = found
    if tensor.ndim != 2:
        raise ValueError(
            f"embedding LoRA target {key} is not a 2-D embedding matrix: "
            f"shape={tuple(tensor.shape)}"
        )
    expected = (int(lora_a.shape[1]), int(lora_b.shape[0]))
    if tuple(int(dim) for dim in tensor.shape) != expected:
        raise ValueError(
            f"embedding LoRA shape mismatch for {key}: base={tuple(tensor.shape)}, "
            f"lora_embedding_A={tuple(lora_a.shape)}, "
            f"lora_embedding_B={tuple(lora_b.shape)}"
        )
    if tensor.dtype in (
        torch.float8_e4m3fn,
        getattr(torch, "float8_e5m2", torch.float8_e4m3fn),
        torch.uint8,
        torch.int8,
    ):
        raise NotImplementedError(
            f"embedding LoRA merge for {key} does not support base dtype {tensor.dtype}"
        )
    original_dtype = tensor.dtype
    base = tensor.to(device)
    delta = _embedding_delta(
        lora_a,
        lora_b,
        key,
        lora_config_dict,
        device,
        weight_renamings,
    )
    merged = (base.to(torch.float32) + delta.to(torch.float32)).to(original_dtype)
    if retention is not None:
        try:
            from axolotl.cli.utils import lora_merge as upstream_merge

            recorder = getattr(upstream_merge, "_record_merge_retention", None)
            if callable(recorder):
                recorder(retention, base, delta, merged)
        except Exception:
            LOG.debug("could not record merge retention for %s", key, exc_info=True)
    LOG.debug("Merging embedding LoRA for %s (module=%s)", key, module)
    return merged.detach().cpu(), True


def _has_adapter_marker(key: str) -> bool:
    return (
        "lora_" in key
        or "modules_to_save" in key
        or "trainable_token" in key
        or "_checkpoint_wrapped_module" in key
        or any(part == "base_layer" for part in key.split("."))
    )


def _validate_lora_pair_shapes(
    kind: str,
    a_keys: Mapping[str, str],
    b_keys: Mapping[str, str],
    shapes: Mapping[str, tuple[int, ...]],
) -> None:
    for module in sorted(set(a_keys) & set(b_keys)):
        a_key = a_keys[module]
        b_key = b_keys[module]
        a_shape = shapes.get(a_key)
        b_shape = shapes.get(b_key)
        if a_shape is None or b_shape is None:
            continue
        if kind == "embedding":
            valid = len(a_shape) == 2 and len(b_shape) == 2 and a_shape[0] == b_shape[1]
        else:
            valid = len(a_shape) >= 2 and len(b_shape) >= 2 and a_shape[0] == b_shape[1]
        if not valid:
            raise ValueError(
                f"Invalid {kind} LoRA shapes for {module}: "
                f"lora_A={a_shape}, lora_B={b_shape} "
                f"({a_key}, {b_key})"
            )


def validate_merge_adapter(
    base_model_path: str | Path,
    lora_adapter_path: str | Path,
    *,
    lora_weights: Mapping[str, Any] | None = None,
    revision: str | None = None,
    weight_renamings: Mapping[str, str] | None = None,
) -> None:
    adapter_path = Path(lora_adapter_path)
    config = _adapter_config(adapter_path)
    adapter_keys = _adapter_keys(adapter_path, lora_weights)
    adapter_shapes = _adapter_shapes(adapter_path, lora_weights)
    base_path = _resolve_base_model_path(base_model_path, revision)
    base_config = _base_config(base_path)
    base_keys = _base_weight_keys(base_path)
    if not base_keys:
        raise RuntimeError(
            f"Could not inspect base model weights under {base_path}; "
            "refusing to run an unvalidated LoRA merge"
        )

    base_modules = {key[:-7] for key in base_keys if key.endswith(".weight")}
    normalized_base_keys = {key.replace("modules_to_save.", "") for key in base_keys}
    resolved_renamings: Mapping[str, str] | None = weight_renamings
    renamings_loaded = weight_renamings is not None

    def get_renamings() -> Mapping[str, str] | None:
        nonlocal resolved_renamings, renamings_loaded
        if not renamings_loaded:
            renamings_loaded = True
            resolved_renamings = _conversion_weight_renamings(base_path)
        return resolved_renamings

    def resolve_base_module(module: str) -> str | None:
        if module in base_modules:
            return module
        renamings = get_renamings()
        if renamings:
            for base_module in base_modules:
                if module in _renamed_key_candidates(base_module, renamings):
                    return base_module
        return None

    linear_a: dict[str, str] = {}
    linear_b: dict[str, str] = {}
    embedding_a: dict[str, str] = {}
    embedding_b: dict[str, str] = {}
    dora_magnitude: dict[str, str] = {}
    token_deltas: dict[str, str] = {}
    base_layer_snapshots: dict[str, str] = {}
    full_overrides: list[str] = []
    unsupported: list[str] = []
    unrecognized: list[str] = []
    unmatched_overrides: list[str] = []

    for key in sorted(adapter_keys):
        if "_checkpoint_wrapped_module" in key:
            unsupported.append(
                f"{key} (checkpoint wrapper infix cannot be consumed by merge)"
            )
            continue
        match = _BASE_LAYER_SNAPSHOT_RE.match(key)
        if match is not None:
            # PEFT 0.21+ saves frozen base-layer snapshots alongside adapter
            # weights. They are not trainable overrides; upstream merge ignores
            # them, so validate their module against the base weights instead
            # of rejecting them.
            base_layer_snapshots[match.group("module")] = key
            continue
        if any(part == "base_layer" for part in key.split(".")):
            unsupported.append(
                f"{key} (base_layer/ParamWrapper adapters are not supported)"
            )
            continue
        if "lora_" in key and (key.endswith(".bias") or ".bias." in key):
            unsupported.append(
                f"{key} (LoRA bias tensors are not consumed by the merge)"
            )
            continue
        if "lora_" in key and (".default." in key or key.endswith(".default")):
            unsupported.append(
                f"{key} (non-canonical '.default' adapter key names cannot be "
                "consumed by the merge)"
            )
            continue

        match = _EMBEDDING_A_RE.match(key)
        if match is not None:
            embedding_a[match.group("module")] = key
            continue
        match = _EMBEDDING_B_RE.match(key)
        if match is not None:
            embedding_b[match.group("module")] = key
            continue
        match = _LINEAR_A_RE.match(key)
        if match is not None:
            linear_a[match.group("module")] = key
            continue
        match = _LINEAR_B_RE.match(key)
        if match is not None:
            linear_b[match.group("module")] = key
            continue
        match = _DORA_MAGNITUDE_RE.match(key)
        if match is not None:
            dora_magnitude[match.group("module")] = key
            continue
        match = _TOKEN_DELTA_RE.match(key)
        if match is not None:
            token_deltas[match.group("module")] = key
            continue

        if key.startswith("base_model.model.") and ".modules_to_save." in key:
            inner = key[len("base_model.model.") :]
            if inner.endswith(_MODULES_TO_SAVE_SUFFIX):
                module = inner[: -len(_MODULES_TO_SAVE_SUFFIX)]
                if module:
                    base_key = f"{module}.weight"
                    if base_key in base_keys:
                        full_overrides.append(key)
                    else:
                        unmatched_overrides.append(
                            f"{key} (missing base weight {base_key!r})"
                        )
                    continue
            unrecognized.append(key)
            continue

        if key.startswith("base_model.model.") and key.endswith(".weight"):
            inner = key[len("base_model.model.") :]
            if _has_adapter_marker(inner):
                unrecognized.append(key)
                continue
            if inner in normalized_base_keys or (
                inner.startswith("model.") and inner[len("model.") :] in base_keys
            ):
                full_overrides.append(key)
            else:
                unmatched_overrides.append(f"{key} (missing matching base weight)")
            continue

        unrecognized.append(key)

    if unsupported:
        raise NotImplementedError(
            "Adapter contains LoRA merge keys that the NPU merge cannot consume: "
            + "; ".join(unsupported)
        )
    if unrecognized:
        raise ValueError(
            "Adapter contains unrecognized keys that the LoRA merge would silently "
            "drop: " + ", ".join(unrecognized)
        )
    if unmatched_overrides:
        raise ValueError(
            "Adapter contains full-weight overrides that do not match any base "
            "model weight; merge would silently drop them: "
            + "; ".join(unmatched_overrides)
        )

    linear_modules = set(linear_a) | set(linear_b)
    for module in sorted(linear_modules):
        a_key = linear_a.get(module)
        b_key = linear_b.get(module)
        if a_key is not None and b_key is None:
            raise ValueError(f"Adapter has lora_A for {module} without lora_B: {a_key}")
        if b_key is not None and a_key is None:
            raise ValueError(f"Adapter has lora_B for {module} without lora_A: {b_key}")

    embedding_modules = set(embedding_a) | set(embedding_b)
    for module in sorted(embedding_modules):
        a_key = embedding_a.get(module)
        b_key = embedding_b.get(module)
        if a_key is not None and b_key is None:
            raise ValueError(
                f"Adapter has lora_embedding_A for {module} without "
                f"lora_embedding_B: {a_key}"
            )
        if b_key is not None and a_key is None:
            raise ValueError(
                f"Adapter has lora_embedding_B for {module} without "
                f"lora_embedding_A: {b_key}"
            )

    _validate_lora_pair_shapes("linear", linear_a, linear_b, adapter_shapes)
    _validate_lora_pair_shapes("embedding", embedding_a, embedding_b, adapter_shapes)

    use_dora = bool(_cfg_get(config, "use_dora", False))
    if use_dora and embedding_modules:
        raise NotImplementedError(
            "embedding LoRA merge with use_dora is not supported on Ascend NPU; "
            "use a standard LoRA adapter or merge_method: legacy"
        )

    tie_word_embeddings = bool(base_config.get("tie_word_embeddings", False))
    ensure_tied = config.get("ensure_weight_tying")
    if embedding_modules and tie_word_embeddings:
        if ensure_tied is not True:
            raise NotImplementedError(
                "Model has tie_word_embeddings=true and the adapter targets "
                "embed_tokens, but the adapter was saved with "
                "ensure_weight_tying=false. Runtime LoRA (embedding delta only) "
                "and a tied merged checkpoint differ. Retrain with "
                "`peft_ensure_weight_tying: true` (or drop embed_tokens from "
                "lora_target_modules) before merging."
            )

    has_embedding_base = any(
        base_module == "embed_tokens" or base_module.endswith(".embed_tokens")
        for base_module in base_modules
    ) or any(resolve_base_module(module) is not None for module in embedding_modules)
    unmatched_base_layers: list[str] = []
    for module, key in sorted(base_layer_snapshots.items()):
        if resolve_base_module(module) is not None:
            continue
        if module.endswith("lm_head") and tie_word_embeddings and has_embedding_base:
            # With tied embeddings the base checkpoint has no lm_head.weight;
            # PEFT snapshots the tied base layer under lm_head.base_layer.
            continue
        unmatched_base_layers.append(
            f"{key} (base_layer snapshot for module {module!r} has no matching "
            "base weight)"
        )
    if unmatched_base_layers:
        raise ValueError(
            "Adapter contains base_layer snapshots that do not match any base "
            "model weight; merge would silently drop them: "
            + "; ".join(unmatched_base_layers)
        )

    for module in sorted(embedding_modules):
        base_key = f"{module}.weight"
        if resolve_base_module(module) is None:
            raise ValueError(
                f"Adapter embedding LoRA module {module} has no matching base "
                f"weight {base_key!r} in {base_path} "
                f"(keys: {embedding_a.get(module)}, {embedding_b.get(module)})"
            )

    unmatched: list[str] = []
    linear_canonical: dict[str, str] = {}
    for module in sorted(linear_modules):
        base_module = resolve_base_module(module)
        if base_module is not None:
            linear_canonical[module] = base_module
            continue
        base_key = f"{module}.weight"
        if (
            tie_word_embeddings
            and ensure_tied is True
            and embedding_modules
            and module.endswith("lm_head")
        ):
            # With ensure_weight_tying=true the tied lm_head adapter shares the
            # embedding adapter; merged tied weights already receive the delta.
            linear_canonical[module] = f"<tied:{module}>"
            continue
        keys_text = ", ".join(
            k for k in (linear_a.get(module), linear_b.get(module)) if k is not None
        )
        unmatched.append(
            f"{module} (missing base weight {base_key!r}; keys: {keys_text})"
        )
    if unmatched:
        raise ValueError(
            "Adapter contains LoRA targets that do not match any base model "
            "weight; merge would silently drop them: " + "; ".join(unmatched)
        )

    for module, key in sorted(token_deltas.items()):
        resolved = resolve_base_module(module)
        if resolved is None and tie_word_embeddings and module.endswith("embed_tokens"):
            resolved = resolve_base_module("lm_head")
        if resolved is None:
            raise ValueError(
                f"Adapter trainable token payload {key} does not match any base "
                f"model weight for module {module!r}"
            )

    magnitude_canonical: dict[str, str] = {}
    for module, key in sorted(dora_magnitude.items()):
        if not use_dora:
            raise ValueError(
                f"Adapter contains DoRA magnitude key {key} but use_dora is not "
                "enabled in adapter_config.json"
            )
        canonical = resolve_base_module(module)
        if canonical is None:
            special = linear_canonical.get(module)
            if special is not None and special.startswith("<tied:"):
                canonical = special
            else:
                raise ValueError(
                    f"Adapter DoRA magnitude key {key} does not match any base "
                    f"model weight for module {module!r}"
                )
        if canonical not in linear_canonical.values():
            raise ValueError(
                f"Adapter DoRA magnitude key {key} has no matching lora_A/lora_B "
                f"pair for module {module!r}"
            )
        if canonical in magnitude_canonical:
            raise ValueError(
                f"Adapter has duplicate DoRA magnitude keys for module "
                f"{module!r}: {magnitude_canonical[canonical]}, {key}"
            )
        magnitude_canonical[canonical] = key
    if use_dora:
        for module in sorted(linear_modules):
            canonical = linear_canonical[module]
            if canonical not in magnitude_canonical:
                raise ValueError(
                    f"DoRA merge requires lora_magnitude_vector for {module}; "
                    f"expected key base_model.model.{module}.lora_magnitude_vector"
                )


def wrap_merge_tensor_with_lora(original: Any, is_active: Any) -> Any:
    def _wrapped(
        tensor, key, lora_state, scale, lora_config_dict, device, *args, **kwargs
    ):
        if not is_active():
            return original(
                tensor,
                key,
                lora_state,
                scale,
                lora_config_dict,
                device,
                *args,
                **kwargs,
            )
        weight_renamings = kwargs.get("weight_renamings")
        retention = kwargs.get("retention")
        merged = merge_embedding_tensor(
            tensor,
            key,
            lora_state,
            lora_config_dict,
            device,
            weight_renamings=weight_renamings,
            retention=retention,
        )
        if merged is not None:
            return merged
        return original(
            tensor, key, lora_state, scale, lora_config_dict, device, *args, **kwargs
        )

    _wrapped.__name__ = getattr(original, "__name__", "_merge_tensor_with_lora")
    _wrapped.__doc__ = original.__doc__
    return _wrapped


def normalize_single_bin_merged_output(output_path: Any) -> None:
    """Make a single-file ``.bin`` merge output loadable by transformers.

    Upstream writes a merged single-file ``.bin`` shard as
    ``pytorch_model.safetensors`` (shard stem plus ``.safetensors``), which
    ``transformers`` does not auto-discover. Rename it to the canonical
    ``model.safetensors`` name when no canonical file exists.
    """
    out = Path(output_path)
    legacy = out / "pytorch_model.safetensors"
    canonical = out / "model.safetensors"
    if legacy.is_file() and not canonical.exists():
        legacy.rename(canonical)


def wrap_merge_lora_sharded_efficient(original: Any, is_active: Any) -> Any:
    def _wrapped(base_model_path, lora_adapter_path, output_path, *args, **kwargs):
        if not is_active():
            return original(
                base_model_path, lora_adapter_path, output_path, *args, **kwargs
            )
        revision = kwargs.get("revision")
        lora_weights = kwargs.get("lora_weights")
        validate_merge_adapter(
            base_model_path,
            lora_adapter_path,
            lora_weights=lora_weights,
            revision=revision,
        )
        result = original(
            base_model_path, lora_adapter_path, output_path, *args, **kwargs
        )
        normalize_single_bin_merged_output(output_path)
        return result

    _wrapped.__name__ = getattr(original, "__name__", "merge_lora_sharded_efficient")
    _wrapped.__doc__ = original.__doc__
    return _wrapped
