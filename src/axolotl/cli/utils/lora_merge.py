import gc
import json
import math
import os
import re
import shutil
import tempfile
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import safetensors
import safetensors.torch
import torch
from accelerate.utils.memory import clear_device_cache
from huggingface_hub import snapshot_download
from peft import LoraConfig
from peft.utils.other import get_pattern_key
from tqdm import tqdm

from axolotl.cli.utils.compiled_lora_merge import _ieee_matmul
from axolotl.cli.utils.param_wrapper_merge import (
    BASE_LAYER_NESTING,
    ParamWrapperTarget,
    build_param_wrapper_map,
)
from axolotl.utils.logging import get_logger
from axolotl.utils.lora_merge_precision import MergeRetention, log_merge_retention

LOG = get_logger(__name__)


def adapter_has_trainable_token_deltas(
    lora_adapter_path: Union[str, Path, None],
) -> bool:
    """Return whether a PEFT adapter carries selectively trainable token rows."""
    if lora_adapter_path is None:
        return False
    adapter_path = Path(lora_adapter_path)
    config_path = adapter_path / "adapter_config.json"
    if not config_path.exists():
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid adapter configuration: {config_path}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Adapter configuration must be a JSON object: {config_path}")
    configured = config.get("trainable_token_indices")
    state_path = adapter_path / "adapter_model.safetensors"
    if state_path.exists():
        with safetensors.safe_open(state_path, framework="pt") as state:
            has_delta = any(
                key.endswith(".trainable_tokens_delta") for key in state.keys()
            )
    else:
        state_path = adapter_path / "adapter_model.bin"
        if not state_path.exists():
            raise FileNotFoundError(
                f"Adapter declares trainable_token_indices but has no weights in {adapter_path}"
            )
        state = torch.load(state_path, map_location="cpu", weights_only=True)  # nosec B614
        has_delta = any(key.endswith(".trainable_tokens_delta") for key in state)
    if bool(configured) != has_delta:
        raise ValueError(
            "Adapter trainable_token_indices and trainable_tokens_delta payload disagree. "
            "Refusing to merge an incomplete adapter."
        )
    return has_delta


def _trainable_token_indices(value, name: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"trainable_token_indices for {name} must be a non-empty list")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in value):
        raise ValueError(f"trainable_token_indices for {name} must contain integers")
    if any(index < 0 for index in value) or len(set(value)) != len(value):
        raise ValueError(
            f"trainable_token_indices for {name} must be non-negative and unique"
        )
    return list(value)


def _base_weight_metadata(
    model_shards: list[Path],
) -> dict[str, tuple[tuple[int, ...], str]]:
    """Read checkpoint shapes and dtypes without materializing a complete model."""
    result = {}
    for shard_path in model_shards:
        if shard_path.suffix != ".safetensors":
            state = torch.load(shard_path, map_location="cpu", weights_only=True)  # nosec B614
            result.update(
                {
                    key: (tuple(value.shape), str(value.dtype))
                    for key, value in state.items()
                }
            )
            continue
        with safetensors.safe_open(shard_path, framework="pt", device="cpu") as shard:
            result.update(
                {
                    key: (
                        tuple(shard.get_slice(key).get_shape()),
                        shard.get_slice(key).get_dtype(),
                    )
                    for key in shard.keys()
                }
            )
    return result


def _resolve_token_weight_keys(
    module_name: str,
    base_shapes: dict[str, tuple[tuple[int, ...], str]],
    weight_renamings: Optional[Dict[str, str]],
) -> list[str]:
    matches = []
    for key in base_shapes:
        if not key.endswith(".weight"):
            continue
        clean_key = key.removesuffix(".weight")
        if module_name == clean_key or module_name in _renamed_key_candidates(
            clean_key, weight_renamings
        ):
            matches.append(key)
    return matches


def _plan_trainable_token_merges(
    lora_state: Dict[str, torch.Tensor],
    lora_config_dict: Dict,
    model_shards: list[Path],
    weight_renamings: Optional[Dict[str, str]],
    meta_model=None,
    tie_word_embeddings: bool = False,
) -> dict[str, list[tuple[torch.Tensor, list[int], str]]]:
    """Validate PEFT replacement rows and map them to sharded checkpoint tensors."""
    payloads = {
        key: value
        for key, value in lora_state.items()
        if key.endswith(".trainable_tokens_delta")
    }
    configured = lora_config_dict.get("trainable_token_indices")
    if bool(configured) != bool(payloads):
        raise ValueError(
            "Adapter trainable_token_indices and trainable_tokens_delta payload disagree. "
            "Refusing to merge an incomplete adapter."
        )
    if not payloads:
        return {}
    if not isinstance(configured, (list, tuple, dict)):
        raise ValueError(
            "trainable_token_indices must be a list or embedding-path mapping"
        )

    parsed = []
    consumed_configured = set()
    for payload_key, values in payloads.items():
        prefix = "base_model.model."
        suffix = ".token_adapter.trainable_tokens_delta"
        if not payload_key.startswith(prefix) or not payload_key.endswith(suffix):
            raise ValueError(f"Unsupported trainable token payload key: {payload_key}")
        module_name = payload_key[len(prefix) : -len(suffix)]
        if isinstance(configured, dict):
            matching_names = [
                name
                for name in configured
                if module_name == name or module_name.endswith(f".{name}")
            ]
            if len(matching_names) != 1:
                raise ValueError(
                    f"Could not uniquely associate {payload_key} with trainable_token_indices"
                )
            indices = _trainable_token_indices(
                configured[matching_names[0]], matching_names[0]
            )
            consumed_configured.add(matching_names[0])
        else:
            if len(payloads) != 1:
                raise ValueError(
                    "List trainable_token_indices must produce exactly one token-row payload"
                )
            indices = _trainable_token_indices(configured, module_name)
        if values.ndim != 2 or values.shape[0] != len(indices):
            raise ValueError(
                f"Trainable token payload {payload_key} has shape {tuple(values.shape)}, "
                f"expected ({len(indices)}, hidden_size)"
            )
        if not torch.isfinite(values).all():
            raise ValueError(
                f"Trainable token payload {payload_key} contains non-finite values"
            )
        parsed.append((payload_key, module_name, values, indices))
    if isinstance(configured, dict) and consumed_configured != set(configured):
        missing = sorted(set(configured) - consumed_configured)
        raise ValueError(f"trainable_token_indices entries have no payload: {missing}")

    base_shapes = _base_weight_metadata(model_shards)
    aliases: dict[str, set[str]] = {}
    if meta_model is not None:
        identity_groups: dict[int, set[str]] = {}
        for name, parameter in meta_model.named_parameters(remove_duplicate=False):
            if name.endswith(".weight"):
                identity_groups.setdefault(id(parameter), set()).add(
                    name.removesuffix(".weight")
                )
        for group in identity_groups.values():
            for name in group:
                aliases[name] = group

    plan: dict[str, list[tuple[torch.Tensor, list[int], str]]] = {}
    claimed_rows: dict[tuple[str, int], str] = {}
    for payload_key, module_name, values, indices in parsed:
        modules = aliases.get(module_name, {module_name})
        if (
            meta_model is None
            and tie_word_embeddings
            and module_name.endswith("embed_tokens")
        ):
            modules = {*modules, "lm_head"}
        resolved = []
        for module in modules:
            candidates = _resolve_token_weight_keys(
                module, base_shapes, weight_renamings
            )
            if len(candidates) > 1:
                raise ValueError(
                    f"Ambiguous base checkpoint mapping for trainable token module {module}: {candidates}"
                )
            resolved.extend(candidates)
        resolved = list(dict.fromkeys(resolved))
        if not resolved:
            raise ValueError(f"No base checkpoint weight found for {payload_key}")
        for key in resolved:
            shape, dtype_name = base_shapes[key]
            dtype = {
                "F64": torch.float64,
                "torch.float64": torch.float64,
                "F32": torch.float32,
                "torch.float32": torch.float32,
                "BF16": torch.bfloat16,
                "torch.bfloat16": torch.bfloat16,
                "F16": torch.float16,
                "torch.float16": torch.float16,
            }.get(dtype_name)
            if dtype is None:
                raise ValueError(
                    f"Unsupported trainable token base weight dtype for {key}: {dtype_name}"
                )
            if (
                not values.is_floating_point()
                or not torch.isfinite(values.to(dtype=dtype)).all()
            ):
                raise ValueError(
                    f"Trainable token payload becomes non-finite or is non-floating in {key} dtype"
                )
            if len(shape) != 2 or shape[1] != values.shape[1]:
                raise ValueError(
                    f"Trainable token payload {payload_key} shape {tuple(values.shape)} "
                    f"does not match base weight {key} shape {shape}"
                )
            if any(index >= shape[0] for index in indices):
                raise ValueError(
                    f"Trainable token index is out of bounds for base weight {key}"
                )
            for index in indices:
                claim = (key, index)
                prior = claimed_rows.get(claim)
                if prior is not None and prior != payload_key:
                    raise ValueError(
                        f"Overlapping trainable token rows for base weight {key}"
                    )
                claimed_rows[claim] = payload_key
            plan.setdefault(key, []).append((values, indices, payload_key))
    if {payload_key for _, _, payload_key in sum(plan.values(), [])} != set(payloads):
        raise ValueError("Could not consume every trainable token payload")
    return plan


class _ComposeOnlyPattern(str):
    """A renaming applied only after the others, never as a candidate of its own."""


def _renamed_key_candidates(
    clean_key: str, weight_renamings: Optional[Dict[str, str]]
) -> list[str]:
    """Runtime-key spellings to try for a checkpoint key.

    Each renaming alone, then all composed in order. llava-family keys only reach
    the runtime name once the root and the `model`-scoped rule have both applied.
    """
    if not weight_renamings:
        return []

    candidates = []
    # module paths lack the trailing "." that dot-terminated patterns (`\.wq\.`) need
    for key in (clean_key, clean_key + "."):
        composed = key
        for src_pattern, tgt_pattern in weight_renamings.items():
            renamed = re.sub(src_pattern, tgt_pattern, key).removesuffix(".")
            compose_only = isinstance(src_pattern, _ComposeOnlyPattern)
            if not compose_only and renamed != clean_key and renamed not in candidates:
                candidates.append(renamed)
            composed = re.sub(src_pattern, tgt_pattern, composed)
        composed = composed.removesuffix(".")
        if composed != clean_key and composed not in candidates:
            candidates.append(composed)
    return candidates


def _resolve_lora_alpha_for_key(
    weight_key: str,
    lora_config_dict: Dict,
    weight_renamings: Optional[Dict[str, str]] = None,
) -> Optional[int]:
    # Mirror PEFT's get_pattern_key matching so merge uses the same per-module alpha as training.
    alpha_pattern = lora_config_dict.get("alpha_pattern") or {}
    if not alpha_pattern:
        return None
    module_path = (
        weight_key.rsplit(".weight", 1)[0]
        if weight_key.endswith(".weight")
        else weight_key
    )
    pattern_keys = list(alpha_pattern.keys())
    matched_key = get_pattern_key(pattern_keys, module_path)
    if matched_key in alpha_pattern:
        return alpha_pattern[matched_key]
    # Fall back to renamed path so alpha lookup follows the same key resolution as find_lora_weights.
    for renamed in _renamed_key_candidates(module_path, weight_renamings):
        matched_key = get_pattern_key(pattern_keys, renamed)
        if matched_key in alpha_pattern:
            return alpha_pattern[matched_key]
    return None


def _build_meta_model(base_model_path: Path, trust_remote_code: bool = False):
    """Instantiate the model architecture on the meta device (zero memory)."""
    import json as _json

    from transformers import AutoConfig

    config_path = base_model_path / "config.json"
    if not config_path.exists():
        return None

    try:
        with open(config_path) as f:
            model_config = _json.load(f)
    except (OSError, _json.JSONDecodeError):
        return None

    architectures = model_config.get("architectures", [])
    if not architectures:
        return None

    try:
        config = AutoConfig.from_pretrained(
            str(base_model_path), trust_remote_code=trust_remote_code
        )
    except Exception:  # noqa: BLE001
        LOG.debug("Could not load config for meta model instantiation")
        return None

    # Determine the right Auto class from architectures
    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForSpeechSeq2Seq,
    )

    auto_classes = [AutoModelForCausalLM, AutoModelForSpeechSeq2Seq, AutoModel]
    try:
        from transformers import AutoModelForImageTextToText

        auto_classes.insert(0, AutoModelForImageTextToText)
    except ImportError:
        pass

    for auto_cls in auto_classes:
        try:
            with torch.device("meta"):
                return auto_cls.from_config(config, trust_remote_code=trust_remote_code)
        except Exception:  # noqa: BLE001
            LOG.debug(
                "Could not instantiate meta model with %s, trying next",
                auto_cls.__name__,
            )

    LOG.debug("Could not instantiate meta model")
    return None


def _build_layer_type_map(
    base_model_path: Path, trust_remote_code: bool = False, meta_model=None
) -> dict[str, str]:
    """Build a map of module_name -> layer_type using a meta-device model.

    Inspects which modules are Linear vs Conv1d/Conv2d/Conv3d, which avoids
    relying on weight tensor ndim heuristics.
    """
    import torch.nn as nn

    model = meta_model or _build_meta_model(
        base_model_path, trust_remote_code=trust_remote_code
    )
    if model is None:
        return {}

    layer_types = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv3d):
            layer_types[name] = "Conv3d"
        elif isinstance(module, nn.Conv2d):
            layer_types[name] = "Conv2d"
        elif isinstance(module, nn.Conv1d):
            layer_types[name] = "Conv1d"
        elif isinstance(module, nn.Linear):
            layer_types[name] = "Linear"

    del model
    LOG.debug(
        f"Layer type map: {len(layer_types)} modules "
        f"({sum(1 for v in layer_types.values() if 'Conv' in v)} conv layers)"
    )
    return layer_types


def _bnb_quantized_modules(
    base_model_path: Path,
    skip_modules: Optional[list[str]],
    trust_remote_code: bool = False,
) -> Optional[set[str]]:
    """Linears transformers' bitsandbytes loader quantizes; None if the model can't be built."""
    import torch.nn as nn
    from transformers.initialization import no_tie_weights
    from transformers.quantizers.base import HfQuantizer
    from transformers.quantizers.quantizers_utils import should_convert_module

    # from_pretrained quantizes before tying weights, which moves the last-module skip
    with no_tie_weights():
        model = _build_meta_model(base_model_path, trust_remote_code=trust_remote_code)
    if model is None:
        return None

    not_convert = HfQuantizer.get_modules_to_not_convert(
        model, skip_modules, model._keep_in_fp32_modules
    )
    return {
        name
        for name, module in model.named_modules()
        if type(module) is nn.Linear and should_convert_module(name, not_convert)
    }


def _simulate_nf4_roundtrip(
    tensor: torch.Tensor,
    blocksize: Optional[int] = None,
    compress_statistics: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    backend: str = "bitsandbytes",
    quantization_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """
    Simulate NF4 quantization roundtrip to match QLoRA training dynamics.

    During QLoRA training, base weights are quantized to NF4 and dequantized on-the-fly
    for each forward pass. The LoRA adapters learn to compensate for the quantization
    noise in the dequantized weights. To match this at merge time, we apply the same
    quantize → dequantize roundtrip so the merged result reflects what the model saw
    during training.

    Args:
        tensor: Base model weight tensor (fp16/bf16/fp32)
        blocksize: NF4 quantization block size (default: bitsandbytes default)
        compress_statistics: Whether to use double quantization
        device: Device for quantization computation; defaults to CUDA.
            Pass "cpu" to use the CPU implementations.
        backend: NF4 implementation, "bitsandbytes" or "torchao".
        quantization_dtype: Dtype used when loading the training base, before quantization.

    Returns:
        Tensor after NF4 quantize → dequantize roundtrip, in original dtype
    """
    from axolotl.utils.nf4 import (
        dequantize_bnb_4bit,
        quantize_bnb_4bit,
        quantize_torchao_nf4,
    )

    quant_device: torch.device
    if device is None:
        quant_device = torch.device("cuda")
    elif isinstance(device, str):
        quant_device = torch.device(device)
    else:
        quant_device = device

    if quant_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "NF4 simulation requires CUDA but no GPU is available. "
            "Either run on a machine with a GPU or disable NF4 simulation."
        )

    original_dtype = tensor.dtype
    original_shape = tensor.shape
    tensor = tensor.to(quantization_dtype or original_dtype)

    if backend == "torchao":
        data, transform = quantize_torchao_nf4(tensor, device=quant_device)
        return transform(data).reshape(original_shape).to(original_dtype).cpu()
    if backend != "bitsandbytes":
        raise ValueError(f"Unknown NF4 backend: {backend}")
    # dequantize on quant_device rather than falling back to the CPU kernel, streaming the
    # result into a CPU output so a large fused expert tensor never lands on the accelerator
    # in full. Values are unchanged either way: dequantization is device-independent.
    data, state = quantize_bnb_4bit(
        tensor,
        device=quant_device,
        storage_device=quant_device,
        blocksize=blocksize or 64,
        compress_statistics=compress_statistics,
    )
    out = torch.empty(state.shape, dtype=state.dtype, device="cpu")
    return (
        dequantize_bnb_4bit(data, state, out=out)
        .reshape(original_shape)
        .to(original_dtype)
    )


def find_lora_weights(
    lora_state: Dict[str, torch.Tensor],
    key: str,
    weight_renamings: Optional[Dict[str, str]] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Find corresponding LoRA A and B weights for a given key.

    Also tries keys after applying weight renamings (from transformers v5
    conversion mappings) in case the checkpoint key names differ from the
    runtime model key names used by the LoRA adapter.
    """
    clean_key = key[:-7] if key.endswith(".weight") else key

    # Try the direct key first
    a_key = f"base_model.model.{clean_key}.lora_A.weight"
    b_key = f"base_model.model.{clean_key}.lora_B.weight"

    lora_a = lora_state.get(a_key)
    lora_b = lora_state.get(b_key)

    if lora_a is not None and lora_b is not None:
        return lora_a, lora_b

    # Try renamed keys (checkpoint format → runtime format)
    for renamed_key in _renamed_key_candidates(clean_key, weight_renamings):
        a_key = f"base_model.model.{renamed_key}.lora_A.weight"
        b_key = f"base_model.model.{renamed_key}.lora_B.weight"
        lora_a = lora_state.get(a_key)
        lora_b = lora_state.get(b_key)
        if lora_a is not None and lora_b is not None:
            return lora_a, lora_b

    return None, None


class _MemoizedParamWrapperMap(dict):
    """Identity map that remembers each key it has already resolved for one merge."""

    def __init__(self, mapping):
        super().__init__(mapping)
        self.resolved: Dict[str, Optional[ParamWrapperTarget]] = {}


def _param_wrapper_target(key, param_wrapper_map, weight_renamings=None):
    if param_wrapper_map is None:
        return None
    memo = getattr(param_wrapper_map, "resolved", None)
    if memo is not None and key in memo:
        return memo[key]
    candidates = []
    for name in (key, key.removesuffix(".weight")):
        candidates.extend([name, *_renamed_key_candidates(name, weight_renamings)])
    matches = {
        name: param_wrapper_map[name]
        for name in candidates
        if name in param_wrapper_map
    }
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous ParamWrapper identity for {key}: {list(matches)}; use a base "
            "checkpoint whose expert layout matches the adapter"
        )
    target = next(iter(matches.values()), None)
    if memo is not None:
        memo[key] = target
    return target


def _find_param_wrapper_lora(
    lora_state: Dict[str, torch.Tensor],
    key: str,
    tensor_shape: Optional[tuple] = None,
    param_wrapper_map: Optional[Dict[str, ParamWrapperTarget]] = None,
    weight_renamings: Optional[Dict[str, str]] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[str]]:
    """
    Find LoRA weights from a ParamWrapper (lora_target_parameters) that targets
    a parent module containing this weight as a sub-parameter.

    For example, base weight key 'model.layers.0.mlp.experts.down_proj' may have
    LoRA at 'base_model.model.model.layers.0.mlp.experts.lora_A.weight' (targeting
    the 'experts' module with 'down_proj' as the parameter_name).

    A reconstructed identity map selects the exact adapter; shapes validate it.
    Legacy callers without a map must have exactly one dimension-compatible candidate.

    Returns (lora_A, lora_B, parameter_name) or (None, None, None).
    """
    if param_wrapper_map is not None:
        target = _param_wrapper_target(key, param_wrapper_map, weight_renamings)
        if target is None:
            return None, None, None
        if tensor_shape is not None and tuple(tensor_shape) != target.shape:
            raise ValueError(
                f"Base parameter shape mismatch for {key}: {tensor_shape} != {target.shape}"
            )
        return (
            lora_state[target.a_key],
            lora_state[target.b_key],
            key.rsplit(".", 1)[-1],
        )

    clean_key = key[:-7] if key.endswith(".weight") else key
    # Strip trailing parameter name to get the parent module path
    # e.g., "model.layers.0.mlp.experts.down_proj" → parent="model.layers.0.mlp.experts", param="down_proj"
    parts = clean_key.rsplit(".", 1)
    if len(parts) != 2:
        return None, None, None

    parent_key, param_name = parts

    prefix = f"base_model.model.{parent_key}"
    pattern = re.compile(re.escape(prefix) + BASE_LAYER_NESTING + r"\.lora_A\.weight$")
    candidates = []
    for a_key in lora_state:
        if not pattern.fullmatch(a_key):
            continue
        b_key = a_key.removesuffix(".lora_A.weight") + ".lora_B.weight"
        if b_key not in lora_state:
            raise ValueError(f"Missing ParamWrapper adapter tensor {b_key}")
        lora_a, lora_b = lora_state[a_key], lora_state[b_key]
        if tensor_shape is not None and len(tensor_shape) >= 3:
            experts = tensor_shape[0]
            if not (
                experts > 0
                and lora_a.shape[0] == lora_b.shape[1]
                and lora_a.shape[0] % experts == 0
                and (lora_a.shape[1], lora_b.shape[0])
                in (
                    (tensor_shape[1], tensor_shape[2]),
                    (tensor_shape[2], tensor_shape[1]),
                )
            ):
                continue
        candidates.append((lora_a, lora_b, param_name))
    if len(candidates) > 1:
        raise ValueError(
            f"Ambiguous ParamWrapper adapters for {key}; reconstruct parameter identities "
            "from the base architecture and the saved target_parameters configuration"
        )
    return candidates[0] if candidates else (None, None, None)


def _build_peft_layer_and_get_delta(*args, canonical_fp32: bool = False, **kwargs):
    """``_peft_layer_delta`` computed in IEEE fp32 even under ``tf32``, matching the
    merge-aware training forwards (BF16 and NVFP4) bit for bit."""
    from axolotl.utils.fp32_precision import ieee_fp32_matmul

    if canonical_fp32:
        kwargs["canonical_fp32"] = True
    with ieee_fp32_matmul():
        return _peft_layer_delta(*args, **kwargs)


def _peft_layer_delta(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    lora_config_dict: Dict,
    base_tensor: torch.Tensor,
    adapter_name: str = "default",
    is_param_wrapper: bool = False,
    magnitude: Optional[torch.Tensor] = None,
    layer_type: Optional[str] = None,
    lora_alpha_override: Optional[float] = None,
    is_transposed: Optional[bool] = None,
    canonical_fp32: bool = False,
) -> torch.Tensor:
    """
    Use PEFT's own layer classes to compute the LoRA delta weight.

    Instead of re-implementing the merge math for every LoRA variant, this
    constructs a lightweight PEFT layer, loads the A/B weights, and calls
    ``get_delta_weight`` (or ``merge`` for DoRA) which handles standard LoRA,
    RSLoRA, DoRA, and ParamWrapper (expert-blocked) LoRA.

    Returns the delta tensor (same shape as base_tensor).
    """
    import warnings

    import torch.nn as nn

    if canonical_fp32:
        lora_a = lora_a.float()
        lora_b = lora_b.float()
    r_total = lora_a.shape[0]
    in_features = lora_a.shape[1]
    out_features = lora_b.shape[0]
    # Per-module override from alpha_pattern wins over the global alpha so merge matches training scale.
    if lora_alpha_override is not None:
        lora_alpha = lora_alpha_override
    else:
        lora_alpha = lora_config_dict.get("lora_alpha", lora_config_dict.get("r", 1))
    use_rslora = bool(lora_config_dict.get("use_rslora", False))
    use_dora = bool(lora_config_dict.get("use_dora", False))

    if is_param_wrapper:
        from peft.tuners.lora.layer import ParamWrapper

        num_experts = base_tensor.shape[0] if base_tensor.ndim == 3 else 1
        r = r_total // num_experts

        class _FakeModule(nn.Module):
            pass

        fake = _FakeModule()
        if is_transposed is not None:
            fake.is_transposed = is_transposed
        fake.register_parameter(
            "weight",
            nn.Parameter(
                base_tensor.float().clone() if canonical_fp32 else base_tensor.clone(),
                requires_grad=False,
            ),
        )

        # ParamWrapper rejects dropout/fan_in_fan_out/lora_bias/use_dora, so
        # build a minimal config with only the fields it accepts.
        pw_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            fan_in_fan_out=False,
            use_rslora=use_rslora,
            use_dora=False,
            lora_bias=False,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            layer = ParamWrapper(
                fake,
                adapter_name=adapter_name,
                parameter_name="weight",
                config=pw_config,
                r=r,
                lora_alpha=lora_alpha,
            )
        layer.lora_A[adapter_name].weight.data = lora_a
        layer.lora_B[adapter_name].weight.data = lora_b
        delta = layer.get_delta_weight(adapter_name)
        # peft >=0.19.1 may return delta with transposed dims for 3D params
        if delta.shape != base_tensor.shape and delta.ndim == 3:
            delta = delta.transpose(1, 2).contiguous()
        return delta
    elif (
        layer_type and "Conv" in layer_type or (layer_type is None and lora_a.ndim > 2)
    ):
        # Conv layer detected via model introspection (or ndim fallback)

        from peft.tuners.lora import layer as peft_lora_layer

        # Determine conv type from layer_type map or fall back to ndim
        if layer_type and "Conv" in layer_type:
            conv_type: str = layer_type
        else:
            ndim = lora_a.ndim
            _conv_map = {3: "Conv1d", 4: "Conv2d", 5: "Conv3d"}
            if ndim not in _conv_map:
                raise ValueError(
                    f"Unsupported LoRA weight dimensionality {ndim} for conv layer"
                )
            conv_type = _conv_map[ndim]
            LOG.warning(
                f"Using ndim-based fallback for conv detection (ndim={ndim}). "
                f"Consider providing layer_type from meta-device introspection."
            )

        conv_cls_map = {"Conv1d": nn.Conv1d, "Conv2d": nn.Conv2d, "Conv3d": nn.Conv3d}
        ConvCls = conv_cls_map[conv_type]
        PeftConvCls = getattr(peft_lora_layer, conv_type)

        # Reconstruct conv parameters from base tensor and lora_a shapes
        # base_tensor: [out_channels, in_channels/groups, *kernel_size]
        # lora_a:      [r, in_channels/groups, *kernel_size]
        # lora_b:      [out_channels, r, *ones]
        out_channels = base_tensor.shape[0]
        in_channels = base_tensor.shape[1]
        kernel_size = tuple(base_tensor.shape[2:])
        stride = (1,) * (base_tensor.ndim - 2)
        padding = (0,) * (base_tensor.ndim - 2)

        base_layer = ConvCls(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        base_layer.weight.data = base_tensor.clone()

        conv_config = LoraConfig(
            r=r_total,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            use_dora=use_dora,
        )
        layer = PeftConvCls(
            base_layer,
            adapter_name=adapter_name,
            config=conv_config,
            r=r_total,
            lora_alpha=lora_alpha,
        )
        layer.lora_A[adapter_name].weight.data = lora_a
        layer.lora_B[adapter_name].weight.data = lora_b

        if use_dora:
            if magnitude is None:
                raise ValueError(
                    f"DoRA merge requires a magnitude vector but none was found "
                    f"for conv layer (adapter={adapter_name}). Check that the "
                    f"adapter checkpoint contains lora_magnitude_vector weights."
                )
            mag_layer = layer.lora_magnitude_vector[adapter_name]
            mag_layer.weight = nn.Parameter(magnitude)
            layer.merge(adapter_names=[adapter_name])
            return base_layer.weight.data - base_tensor

        return layer.get_delta_weight(adapter_name)
    else:
        from peft.tuners.lora.layer import Linear as LoraLinear

        base_layer = nn.Linear(in_features, out_features, bias=False)
        base_layer.weight.data = base_tensor.clone()

        fan_in_fan_out = bool(
            lora_config_dict.get("fan_in_fan_out", False)
            or lora_config_dict.get("lora_fan_in_fan_out", False)
        )

        linear_config = LoraConfig(
            r=r_total,
            lora_alpha=lora_alpha,
            fan_in_fan_out=fan_in_fan_out,
            use_rslora=use_rslora,
            use_dora=use_dora,
        )
        layer = LoraLinear(
            base_layer,
            adapter_name=adapter_name,
            config=linear_config,
            r=r_total,
            lora_alpha=lora_alpha,
        )
        layer.lora_A[adapter_name].weight.data = lora_a
        layer.lora_B[adapter_name].weight.data = lora_b

        if use_dora:
            # DoRA merges magnitude normalization into the weight directly.
            # Use PEFT's merge() which handles DoRA internally, then
            # compute the delta as merged_weight - original_weight.
            if magnitude is None:
                raise ValueError(
                    f"DoRA merge requires a magnitude vector but none was found "
                    f"for linear layer (adapter={adapter_name}). Check that the "
                    f"adapter checkpoint contains lora_magnitude_vector weights."
                )
            mag_layer = layer.lora_magnitude_vector[adapter_name]
            mag_layer.weight = nn.Parameter(magnitude)
            layer.merge(adapter_names=[adapter_name])
            return base_layer.weight.data - base_tensor

        return layer.get_delta_weight(adapter_name)


def _transformers_weights_index(model_path: Path) -> Optional[str]:
    """The safetensors index config ``transformers_weights`` names (e.g. Mistral's consolidated
    checkpoints), when it exists in ``model_path``."""
    config = model_path / "config.json"
    if not config.exists():
        return None
    name = json.loads(config.read_text()).get("transformers_weights")
    if (
        isinstance(name, str)
        and name.endswith(".safetensors.index.json")
        and (model_path / name).exists()
    ):
        return name
    return None


def _cross_shard_scales(model_path: Path) -> Dict[str, torch.Tensor]:
    """fp32 ``weight_scale`` tensors stored in a different shard than their weight (Mistral's
    consolidated checkpoints split them). Per-expert scales are left out: the expert-merge writer
    already gathers expert groups across shards."""
    index_name = (
        _transformers_weights_index(model_path) or "model.safetensors.index.json"
    )
    if not (model_path / index_name).exists():
        return {}
    weight_map = json.loads((model_path / index_name).read_text())["weight_map"]
    by_shard: Dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        weight_shard = weight_map.get(key.removesuffix("_scale"))
        if (
            key.endswith(".weight_scale")
            and ".experts." not in key
            and weight_shard not in (None, shard)
        ):
            by_shard.setdefault(shard, []).append(key)
    out: Dict[str, torch.Tensor] = {}
    for shard, keys in by_shard.items():
        with safetensors.safe_open(model_path / shard, framework="pt") as f:
            for key in keys:
                if f.get_slice(key).get_dtype() == "F32":
                    out[key] = f.get_tensor(key)
    return out


def get_model_shards(model_path: Path) -> list[Path]:
    """Find all model shards in the given path."""
    index_name = _transformers_weights_index(model_path)
    if index_name is not None:
        weight_map = json.loads((model_path / index_name).read_text())["weight_map"]
        return sorted(model_path / shard for shard in set(weight_map.values()))

    shards: list[Path] = []

    patterns = ["model*.safetensors", "pytorch_model*.bin"]

    for pattern in patterns:
        shards.extend(model_path.glob(pattern))
        if shards:
            break

    return sorted(shards)


def _read_shard(shard_path: Path) -> tuple[Dict[str, torch.Tensor], dict]:
    if shard_path.suffix != ".safetensors":
        tensors = torch.load(  # nosec B614: loading trusted model weights
            shard_path, map_location="cpu", weights_only=True
        )
        return tensors, {}
    with safetensors.safe_open(shard_path, framework="pt", device="cpu") as f:
        metadata = (f.metadata() if hasattr(f, "metadata") else None) or {}
        keys = f.offset_keys() if hasattr(f, "offset_keys") else f.keys()
        return {key: f.get_tensor(key) for key in keys}, metadata


def _write_shard(
    tensors: Dict[str, torch.Tensor],
    path: Path,
    metadata: dict,
    use_safetensors: bool,
) -> None:
    if use_safetensors:
        safetensors.torch.save_file(tensors, path, metadata=metadata)
    else:
        torch.save(tensors, path)


def _prefetched_shards(model_shards: list[Path]):
    """Yield ``(path, tensors, metadata)`` while the next shard loads in the background.

    safetensors reads release the GIL, so the read overlaps the caller's merge."""
    if not model_shards:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="merge-read") as pool:
        next_read: Optional[Future] = pool.submit(_read_shard, model_shards[0])
        for idx, shard_path in enumerate(model_shards):
            assert next_read is not None
            ready = [next_read.result()]
            next_read = (
                pool.submit(_read_shard, model_shards[idx + 1])
                if idx + 1 < len(model_shards)
                else None
            )
            # Neither the suspended generator nor a completed Future should own the shard.
            yield shard_path, *ready.pop()


class _ShardWriteQueue:
    """Writes merged shards on a background thread, one in flight, so the write overlaps
    the next shard's read and merge; ``submit`` waits on the previous write."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="merge-write")
        self._pending = None

    def submit(self, *args) -> None:
        self.drain()
        self._pending = self._pool.submit(_write_shard, *args)

    def drain(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None:
            pending.result()

    def close(self) -> None:
        try:
            self.drain()
        finally:
            self._pool.shutdown(wait=True)


def copy_non_model_files(
    input_path: Path, output_path: Path, model_shards: list[Path]
) -> None:
    """
    Copy all non-model files to the output directory.

    Args:
        input_path: Source directory
        output_path: Destination directory
        model_shards: List of model shard files to skip
    """
    LOG.info("Copying non-model files to output directory...")

    shard_names = {shard.name for shard in model_shards}

    for filepath in input_path.glob("*"):
        if filepath.is_dir():
            # processors keep extra tokenizers in subfolders (e.g. alignment_tokenizer/)
            if (filepath / "tokenizer_config.json").is_file():
                shutil.copytree(
                    filepath, output_path / filepath.name, dirs_exist_ok=True
                )
            continue
        if filepath.name in shard_names:
            continue
        if (
            filepath.name.startswith("model") and filepath.suffix == ".safetensors"
        ) or (filepath.name.startswith("pytorch_model") and filepath.suffix == ".bin"):
            continue
        # Mistral repos duplicate the weights in native format; copying them would
        # leave un-merged base weights that vLLM prefers over the merged shards.
        if filepath.name.startswith("consolidated") and filepath.suffix in (
            ".safetensors",
            ".pth",
        ):
            continue
        if filepath.suffix == ".gguf":
            continue
        # Skip weight-map index files — they reference shard filenames that may
        # change during the merge (e.g. .bin → .safetensors).  A correct index
        # is regenerated after all shards have been written.
        if filepath.name.endswith(".index.json"):
            continue

        LOG.debug(f"Copying {filepath.name} to output")
        shutil.copy2(filepath, output_path)


def _find_dora_magnitude(
    lora_state: Dict[str, torch.Tensor],
    key: str,
    weight_renamings: Optional[Dict[str, str]] = None,
) -> Optional[torch.Tensor]:
    """
    Find DoRA magnitude vector for a given key.
    """
    clean_key = key[:-7] if key.endswith(".weight") else key
    mag_key = f"base_model.model.{clean_key}.lora_magnitude_vector"
    result = lora_state.get(mag_key)
    if result is not None:
        return result

    for renamed_key in _renamed_key_candidates(clean_key, weight_renamings):
        mag_key = f"base_model.model.{renamed_key}.lora_magnitude_vector"
        result = lora_state.get(mag_key)
        if result is not None:
            return result

    return None


def _dequant_block_fp8(w: torch.Tensor, si: torch.Tensor, dev: str) -> torch.Tensor:
    """FineGrainedFP8 (block-fp8): ``W`` e4m3 * ``scale_inv`` fp32 (128x128 blocks). 2D or fused-3D
    (block axes = last two dims)."""
    wf = w.to(dev).float()
    s = si.to(dev).float()
    *lead, N, K = w.shape
    sr, sc = s.shape[-2], s.shape[-1]
    # FineGrainedFP8 dims are always block-aligned; a ragged grid would need a fixed 128-block
    # pad/slice (not a floor-spread), so refuse rather than silently mis-scale.
    if N % sr or K % sc:
        raise ValueError(
            f"block-fp8 weight {tuple(w.shape)} is not aligned to its scale grid "
            f"({sr}x{sc}); FineGrainedFP8 requires block-aligned dims"
        )
    bn, bk = N // sr, K // sc
    return (wf.reshape(*lead, sr, bn, sc, bk) * s.reshape(*lead, sr, 1, sc, 1)).reshape(
        *lead, N, K
    )


# Standard OCP-MX / NVFP4 FP4 E2M1 codebook, indexed by raw 4-bit nibble (sign|2-exp|1-mantissa).
_FP4_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


_MX_BLOCK = 32  # OCP-MX block width (one e8m0 scale per 32 elements)


def _mx_block_scale(sb_bytes: torch.Tensor, N: int, K: int, dev: str) -> torch.Tensor:
    """e8m0 biased-exponent bytes [.., N, nb] -> per-element multiplier [.., N, K]. Each scale covers
    a fixed 32-wide MX block; a ragged final block (K not a multiple of 32) is trimmed."""
    s = torch.exp2(sb_bytes.to(dev).float() - 127.0)
    if s.shape[-1] * _MX_BLOCK == K:  # perfectly aligned -> memory-efficient expand
        return s[..., None].expand(*s.shape, _MX_BLOCK).reshape(*s.shape[:-1], K)
    return s.repeat_interleave(_MX_BLOCK, dim=-1)[..., :K]


def _dequant_mxfp8(w: torch.Tensor, s: torch.Tensor, dev: str) -> torch.Tensor:
    """OCP-MX fp8: ``W`` e4m3 * ``2^(e8m0_byte-127)`` (32-wide blocks along the last dim). ``s`` is the
    e8m0 scale (``float8_e8m0fnu`` or raw ``uint8``). Ragged-K safe."""
    wf = w.to(dev).float()
    *lead, N, K = w.shape
    scale = _mx_block_scale(s.view(torch.uint8), N, K, dev).reshape(*lead, N, K)
    return wf * scale


def _unpack_fp4(packed: torch.Tensor, dev: str) -> torch.Tensor:
    """Unpack a packed-e2m1 uint8 tensor [.., K/2] -> fp32 values [.., K] via the OCP LUT. Low nibble =
    element 2i, high nibble = element 2i+1 (torchao / OCP convention)."""
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=dev)
    b = packed.to(dev)
    lo = (b & 0xF).long()
    hi = ((b >> 4) & 0xF).long()
    nib = torch.stack([lo, hi], dim=-1).reshape(*b.shape[:-1], b.shape[-1] * 2)
    return lut[nib]


def _dequant_mxfp4(w: torch.Tensor, s: torch.Tensor, dev: str) -> torch.Tensor:
    """OCP-MX fp4: packed e2m1 ``W`` [.., K/2] uint8 * ``2^(e8m0-127)`` (32-wide blocks). Ragged-K safe.
    Matches the codebook + low/high nibble order the ScatterMoE MX forward uses, so the merged weight
    equals what the model computes."""
    vals = _unpack_fp4(w, dev)
    *lead, N, K = vals.shape
    scale = _mx_block_scale(s.view(torch.uint8), N, K, dev).reshape(*lead, N, K)
    return vals * scale


def _dequant_nvfp4(w, scale, scale2, dev: str) -> torch.Tensor:
    """NVFP4: packed e2m1 ``W`` [..,K/2] uint8 + e4m3 block-16 ``scale`` [..,K/16] + optional per-tensor
    ``scale_2`` (two-level; single-level when absent -> per_tensor_scale=1). Uses torchao's own
    dequantize (matches the loader). Auto-detects swizzled scales by shape and passes the flag. Raises
    if torchao is unavailable (caller degrades)."""
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

    wt = w.to(dev)
    st = scale.to(dev)
    # A scalar FP32 tensor would leave BF16 block scales in BF16 during multiplication.
    p = scale2.to(dev).float().reshape(1, 1, 1) if scale2 is not None else None
    *lead, N, K = wt.shape
    # a padded swizzled scale has more elements than the plain block-16 grid; torchao must unswizzle it
    expect = 1
    for d in (*lead, N, (K * 2) // 16):
        expect *= d
    swizzled = st.numel() != expect
    nv = NVFP4Tensor(
        wt, st, 16, torch.bfloat16, per_tensor_scale=p, is_swizzled_scales=swizzled
    )
    return nv.dequantize(torch.bfloat16)


_BNB_4BIT_STATE_RE = re.compile(r"\.quant_state\.bitsandbytes__(?:nf4|fp4)$")


def _collect_bnb_4bit_components(
    shard_tensors: Dict[str, torch.Tensor],
    extra_components: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Group the serialized bitsandbytes 4-bit quant-state components by their weight key.

    A prequantized bitsandbytes checkpoint stores the packed nibbles under the weight key itself and
    the quant state as siblings (``weight.absmax``, ``weight.quant_map``, ``weight.nested_*``,
    ``weight.quant_state.bitsandbytes__nf4``). ``extra_components`` carries the siblings that the
    checkpoint sharded away from their packed weight."""
    pool = {**(extra_components or {}), **shard_tensors}
    groups: Dict[str, Dict[str, torch.Tensor]] = {}
    for key in pool:
        match = _BNB_4BIT_STATE_RE.search(key)
        if match is None:
            continue
        weight_key = key[: match.start()]
        if weight_key not in shard_tensors:
            continue
        prefix = weight_key + "."
        groups[weight_key] = {
            name[len(prefix) :]: tensor
            for name, tensor in pool.items()
            if name.startswith(prefix)
        }
    return groups


def _load_split_bnb_4bit_components(model_shards) -> Dict[str, torch.Tensor]:
    """Load the bitsandbytes quant-state components that a shard boundary separated from their packed
    weight, so such a weight is still dequantized (and its siblings still dropped).

    Reads safetensors headers to locate the groups and only materializes the stray siblings."""
    shard_keys: list = []
    for shard in model_shards:
        if not str(shard).endswith(".safetensors"):
            if len(model_shards) > 1:
                raise ValueError(
                    "Merging a sharded bitsandbytes 4-bit .bin checkpoint is "
                    "unsupported because quantization state can be stored in a "
                    "different shard from its packed weight. Convert the base to "
                    "safetensors first."
                )
            return {}
        with safetensors.safe_open(shard, framework="pt") as f:
            shard_keys.append((shard, set(f.keys())))
    if len(shard_keys) < 2:
        return {}
    quantized: set = set()
    home: Dict[str, object] = {}
    for shard, keys in shard_keys:
        for key in keys:
            home[key] = shard
            match = _BNB_4BIT_STATE_RE.search(key)
            if match is not None:
                quantized.add(key[: match.start()])
    extra: Dict[str, torch.Tensor] = {}
    for shard, keys in shard_keys:
        wanted = sorted(
            key
            for key in keys
            if key not in quantized
            and any(
                key.rsplit(".", depth)[0] in quantized
                and home.get(key.rsplit(".", depth)[0]) != shard
                for depth in (1, 2)
            )
        )
        if not wanted:
            continue
        with safetensors.safe_open(shard, framework="pt") as f:
            for key in wanted:
                extra[key] = f.get_tensor(key)
    if extra:
        LOG.warning(
            "bitsandbytes 4-bit base: %d quant-state components are sharded away from their packed "
            "weight; loading them with the shard that holds the weight.",
            len(extra),
        )
    return extra


def _dequant_bnb_4bit(
    packed: torch.Tensor, components: Dict[str, torch.Tensor], dev: str
) -> torch.Tensor:
    """bitsandbytes 4-bit (nf4/fp4): packed nibbles + serialized quant state -> the training weight."""
    from bitsandbytes.functional import QuantState

    from axolotl.utils.nf4 import dequantize_bnb_4bit

    state = QuantState.from_dict(
        dict(components), device=dev
    )  # from_dict consumes the mapping
    # a floating-point bnb_4bit_quant_storage holds the same bytes under another dtype
    data = packed.to(dev).view(torch.uint8).reshape(-1, 1)
    expected = (math.prod(state.shape) + 1) // 2
    if data.numel() != expected:
        raise ValueError(
            f"bitsandbytes 4-bit weight holds {data.numel()} packed bytes for a "
            f"{tuple(state.shape)} tensor that needs {expected}"
        )
    return dequantize_bnb_4bit(data, state)


def _detect_bnb_4bit_base(base_model_path: Path) -> bool:
    """Whether the base ``config.json`` declares a bitsandbytes 4-bit quantization."""
    import json as _json

    config_path = base_model_path / "config.json"
    if not config_path.exists():
        return False
    try:
        quant_cfg = (
            _json.loads(config_path.read_text()).get("quantization_config") or {}
        )
    except (OSError, ValueError):
        return False
    if quant_cfg.get("quant_method") != "bitsandbytes":
        return False
    if quant_cfg.get("load_in_8bit"):
        raise ValueError(
            "bitsandbytes 8-bit bases cannot be merged: the checkpoint stores int8 weights "
            "with outlier state the merge cannot reconstruct. Merge the adapter into the "
            "unquantized base instead."
        )
    return bool(quant_cfg.get("load_in_4bit"))


def _detect_quant_format(key, w, shard_tensors, e8m0):
    """Return (fmt, {suffix: scale_tensor}) for a quantized weight ``key``, else (None, {}).
    fmt in {block_fp8, modelopt_fp8, mxfp8, nvfp4, mxfp4}."""
    si = shard_tensors.get(key + "_scale_inv")
    sc = shard_tensors.get(key + "_scale")
    sc2 = shard_tensors.get(key + "_scale_2")
    is_e8m0 = sc is not None and (
        sc.dtype == torch.uint8 or (e8m0 is not None and sc.dtype == e8m0)
    )
    if w.dtype == torch.float8_e4m3fn and si is not None:
        return "block_fp8", {"_scale_inv": si}
    if w.dtype == torch.float8_e4m3fn and is_e8m0:
        return "mxfp8", {"_scale": sc}
    # modelopt static FP8: fp32 `weight_scale` multiplier, per-tensor or block (FP8_PB_WO, 4D)
    if w.dtype == torch.float8_e4m3fn and sc is not None and sc.dtype == torch.float32:
        return "modelopt_fp8", {"_scale": sc}
    if w.dtype == torch.uint8 and sc is not None and sc.dtype == torch.float8_e4m3fn:
        scales = {"_scale": sc}
        if sc2 is not None:
            scales["_scale_2"] = sc2
        return "nvfp4", scales
    if w.dtype == torch.uint8 and is_e8m0:
        return "mxfp4", {"_scale": sc}
    return None, {}


def _modelopt_fp8_scale_grid(scale: torch.Tensor) -> torch.Tensor:
    """modelopt FP8 ``weight_scale`` as a 2D block grid: 4D [R/b, 1, C/b, 1] block, [N, 1] per-row
    or scalar per-tensor."""
    if scale.ndim == 4:
        return scale[:, 0, :, 0]
    return scale.reshape(-1, 1) if scale.numel() > 1 else scale.reshape(1, 1)


def _dequant_by_format(fmt, w, scales, dev):
    if fmt == "block_fp8":
        return _dequant_block_fp8(w, scales["_scale_inv"], dev)
    if fmt == "modelopt_fp8":
        return _dequant_block_fp8(w, _modelopt_fp8_scale_grid(scales["_scale"]), dev)
    if fmt == "mxfp8":
        return _dequant_mxfp8(w, scales["_scale"], dev)
    if fmt == "nvfp4":
        return _dequant_nvfp4(w, scales["_scale"], scales.get("_scale_2"), dev)
    return _dequant_mxfp4(w, scales["_scale"], dev)  # mxfp4


def _requant_by_format(fmt, w_bf16, scales, dev, nvfp4_scale_mode="reuse"):
    """Re-quantize a merged bf16 weight back to its original format. Returns
    ``{"": qweight, "_scale*": scale_tensors}`` matching the original scale dtypes/shapes so the
    merged checkpoint loads exactly like the base did.

    nvfp4 has two scale modes (shared quantizer in sonicmoe ``nvfp4_quant``):

    - ``reuse`` (default, unprepared adapters): keep the base scales verbatim and only re-round
      the codes. Recomputing scales shifts the whole dequant grid, re-rounding EVERY element and
      burying a small LoRA delta under uncorrelated noise, while on the original grid only
      elements the delta pushes across a code boundary change. It also keeps gate/up outer scales
      equal, which the loader's fuse otherwise reconciles by folding ratios into block scales.
    - ``fresh`` (merge-aware adapters): recompute block scales from the merged weight with the
      SAME quantizer the training fake-quant used, so the written grid is bitwise the grid the
      adapter trained against; ``_scale_2`` is passed through (the expert writer supplies the
      fused-max pts training saw)."""
    w = w_bf16.to(dev).float()
    if fmt == "block_fp8":
        si = scales["_scale_inv"]
        *lead, N, K = w.shape
        sr, sc = si.shape[-2], si.shape[-1]
        bn, bk = N // sr, K // sc
        wb = w.reshape(*lead, sr, bn, sc, bk)
        amax = wb.abs().amax(dim=(-3, -1), keepdim=True).clamp_min(1e-12)
        scale_inv = amax / 448.0
        q = (wb / scale_inv).clamp_(-448, 448).to(torch.float8_e4m3fn)
        return {
            "": q.reshape(*lead, N, K).cpu(),
            "_scale_inv": scale_inv.reshape(*lead, sr, sc).to(si.dtype).cpu(),
        }
    if fmt == "modelopt_fp8":
        # reuse the checkpoint scales: they stay valid wherever they are stored (possibly
        # another shard), and modelopt block scales are exact powers of two
        grid = _modelopt_fp8_scale_grid(scales["_scale"]).to(dev).float()
        N, K = w.shape
        sr, sk = grid.shape
        wb = w.reshape(sr, N // sr, sk, K // sk) / grid[:, None, :, None]
        return {"": wb.clamp_(-448, 448).to(torch.float8_e4m3fn).reshape(N, K).cpu()}
    if fmt == "mxfp8":
        q, ebyte = _quant_mx(w, 32)
        s = scales["_scale"]
        return {"": q.cpu(), "_scale": ebyte.view(s.dtype).cpu()}
    if fmt == "mxfp4":
        packed, ebyte = _quant_mxfp4(w)
        s = scales["_scale"]
        return {"": packed.cpu(), "_scale": ebyte.view(s.dtype).cpu()}
    # nvfp4: shared merge-identity quantizer (see docstring for the two scale modes)
    from axolotl.integrations.kernels.libs.sonicmoe.nvfp4_quant import (
        quantize_nvfp4_merge,
    )

    sc = scales["_scale"]
    sc2 = scales.get("_scale_2")
    pts = sc2.to(dev).float().reshape(()) if sc2 is not None else None
    if nvfp4_scale_mode == "fresh":
        packed, sc_out = quantize_nvfp4_merge(w, pts, scale_mode="fresh")
    else:
        packed, sc_out = quantize_nvfp4_merge(
            w,
            1.0 if pts is None else pts,
            scale_mode="reuse",
            base_block_scale=sc.to(dev),
        )
    out = {"": packed.cpu(), "_scale": sc_out.cpu()}
    if sc2 is not None:
        out["_scale_2"] = sc2.cpu()
    return out


def _quant_mx(w_f32, block):
    """bf16/f32 -> (e4m3 qdata, uint8 e8m0 exponent byte), FLOOR e8m0, 32-wide blocks along last dim."""
    *lead, N, K = w_f32.shape
    nb = K // block
    wb = w_f32.reshape(*lead, N, nb, block)
    amax = wb.abs().amax(-1).clamp_min(1e-12)
    exp = torch.floor(torch.log2(amax)) - 8.0
    q = (wb / torch.exp2(exp)[..., None]).clamp_(-448, 448).to(torch.float8_e4m3fn)
    ebyte = (exp + 127.0).clamp_(0, 254).to(torch.uint8)
    return q.reshape(*lead, N, K), ebyte


def _quant_mxfp4(w_f32):
    """f32 -> (packed e2m1 uint8 [.., K/2], uint8 e8m0 [.., K/32]); nearest-codebook, low/high nibble."""
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=w_f32.device)
    *lead, N, K = w_f32.shape
    nb = K // _MX_BLOCK
    wb = w_f32.reshape(*lead, N, nb, _MX_BLOCK)
    amax = wb.abs().amax(-1).clamp_min(1e-6)
    exp = torch.floor(torch.log2(amax / 6.0))
    wn = (wb / torch.exp2(exp)[..., None]).reshape(*lead, N, K)
    idx = (wn.unsqueeze(-1) - lut).abs().argmin(-1).to(torch.uint8)  # [.., N, K]
    packed = idx[..., 0::2] | (idx[..., 1::2] << 4)
    ebyte = (exp + 127.0).clamp_(0, 254).to(torch.uint8)
    return packed, ebyte


def _resolve_nvfp4_scale_mode(lora_config_dict, override_quantizer: bool = False):
    """Read the merge-aware quantizer-identity metadata from adapter_config.json.

    Returns the nvfp4 requant scale mode: ``reuse`` for unprepared adapters,
    ``fresh`` for merge-aware ones. A merge-aware adapter trained against one
    quantizer and merged with another silently voids the retention guarantee,
    so any identity mismatch (missing torchao, different encoder version,
    unknown scale mode / pts policy) is a hard error; ``override_quantizer``
    downgrades the encoder-version check to a warning.
    """
    meta = lora_config_dict.get("nvfp4_merge_aware")
    if meta is None or meta is False:
        return "reuse"
    if meta is True:
        meta = {}
    if not isinstance(meta, dict):
        raise ValueError(
            f"adapter_config.json nvfp4_merge_aware must be a dict, got {meta!r}"
        )
    if meta.get("backend") == "native_torchao":
        from axolotl.monkeypatch.torchao_nvfp4_merge_metadata import (
            validate_native_merge_aware_header,
        )

        validate_native_merge_aware_header(meta)
        return "reuse"
    try:
        import torchao
    except ImportError as ex:
        raise RuntimeError(
            "this adapter was trained merge-aware (nvfp4_merge_aware) and its merge "
            "requires torchao (the training quantizer); pip install torchao"
        ) from ex
    scale_mode = meta.get("scale_mode", "fresh")
    if scale_mode != "fresh":
        raise ValueError(
            f"unsupported nvfp4_merge_aware scale_mode {scale_mode!r} (expected 'fresh')"
        )
    pts_policy = meta.get("pts_policy", "base_fused_max")
    if pts_policy != "base_fused_max":
        raise ValueError(
            f"unsupported nvfp4_merge_aware pts_policy {pts_policy!r} "
            "(expected 'base_fused_max')"
        )
    recorded = meta.get("encoder")
    current = f"torchao-{torchao.__version__}"
    if recorded and recorded != current:
        msg = (
            f"merge-aware adapter was trained with encoder {recorded!r} but this "
            f"environment has {current!r}; the written grid may not be the grid the "
            "adapter trained against. Install the matching torchao version, or pass "
            "--override-quantizer to merge anyway."
        )
        if not override_quantizer:
            raise RuntimeError(msg)
        LOG.warning("%s (overridden)", msg)
    return scale_mode


def _key_has_lora(key, shape, lora_state, weight_renamings, param_wrapper_map=None):
    if _param_wrapper_target(key, param_wrapper_map, weight_renamings) is not None:
        return True
    a, b = find_lora_weights(lora_state, key, weight_renamings)
    if a is not None and b is not None:
        return True
    if len(shape) >= 3:
        pa, pb, _ = _find_param_wrapper_lora(
            lora_state, key, tuple(shape), param_wrapper_map, weight_renamings
        )
        return pa is not None and pb is not None
    return False


def _merge_device(device) -> Union[str, torch.device]:
    """``device`` if it is an available CUDA or XPU device, else the CPU."""
    kind = torch.device(device).type
    if (kind == "cuda" and torch.cuda.is_available()) or (
        kind == "xpu" and torch.xpu.is_available()
    ):
        return device
    return "cpu"


def _dequantize_quantized_shard(
    shard_tensors: Dict[str, torch.Tensor],
    device: str,
    lora_state: Optional[Dict[str, torch.Tensor]] = None,
    weight_renamings: Optional[Dict[str, str]] = None,
    dequant_all: bool = True,
    param_wrapper_map: Optional[Dict[str, ParamWrapperTarget]] = None,
    bnb_extra: Optional[Dict[str, torch.Tensor]] = None,
    foreign_scales: Optional[Dict[str, torch.Tensor]] = None,
) -> tuple[Dict[str, torch.Tensor], bool, bool, Dict]:
    """Dequantize quantized weights to bf16 so the LoRA delta folds into the true value.

    Returns ``(new_shard, any_dequantized, any_left_quantized, requant_plan)``.

    ``dequant_all=True`` dequantizes EVERY quantized weight to bf16 (the ``--dequant`` merge: output is
    bf16). Default (``dequant_all=False``) is FORMAT-PRESERVING: only LoRA-targeted quantized weights
    are dequantized (so the delta can fold correctly); ``requant_plan[key] = (fmt, scales)`` records how
    to re-quantize each back to its original format after the merge, and quantized weights with no LoRA
    are left untouched (same dtype + scales). ``any_left_quantized`` = a quantized weight was detected
    but could not be dequantized (unsupported format / torchao missing) -> keep the config.

    Formats (detected by scale sibling): block-fp8 (``_scale_inv`` fp32, 128x128), mxfp8 (``_scale``
    e8m0/32), nvfp4 (``_scale`` e4m3/16 [+ ``_scale_2``]), mxfp4 (``_scale`` e8m0/32). Covers 2D linears
    and fused-3D experts; native per-expert-unfused nvfp4/mxfp4 is not handled here.

    bitsandbytes 4-bit weights (detected by their serialized quant-state components) are ALWAYS
    dequantized, whatever ``dequant_all`` says: the merged checkpoint is bf16."""
    dev = _merge_device(device)
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    out: Dict[str, torch.Tensor] = dict(shard_tensors)
    drop: set = set()
    plan: Dict = {}
    did = False
    left = False
    lora_state = lora_state or {}
    # bitsandbytes components carry their own quant state and have no format-preserving path
    bnb_groups = _collect_bnb_4bit_components(shard_tensors, bnb_extra)
    drop.update(key for key in (bnb_extra or {}) if key in shard_tensors)
    for key, components in bnb_groups.items():
        out[key] = (
            _dequant_bnb_4bit(shard_tensors[key], components, dev)
            .to(torch.bfloat16)
            .cpu()
        )
        did = True
        drop.update(f"{key}.{name}" for name in components)
    for key, w in shard_tensors.items():
        if (
            key in drop
            or key in bnb_groups
            or key.endswith(("_scale", "_scale_inv", "_scale_2"))
        ):
            continue
        if w.ndim not in (2, 3):
            continue
        fmt, scales = _detect_quant_format(key, w, shard_tensors, e8m0)
        if fmt is None and foreign_scales:
            # sharded checkpoints may store the scale in another shard; only modelopt_fp8 reuses
            # its scales on requant, so only it can leave that shard's copy untouched
            fmt, scales = _detect_quant_format(
                key, w, {**foreign_scales, **shard_tensors}, e8m0
            )
            if fmt != "modelopt_fp8":
                fmt, scales = None, {}
        if fmt is None:
            # a low-bit weight with a scale sibling but an unrecognized format -> keep the config
            if w.dtype in (torch.float8_e4m3fn, torch.uint8) and (
                shard_tensors.get(key + "_scale_inv") is not None
                or shard_tensors.get(key + "_scale") is not None
            ):
                left = True
            continue
        # format-preserving: only touch quantized weights a LoRA actually targets
        if not dequant_all and not _key_has_lora(
            key, w.shape, lora_state, weight_renamings, param_wrapper_map
        ):
            continue
        try:
            deq = _dequant_by_format(fmt, w, scales, dev)
        except Exception as ex:  # torchao missing / shape mismatch -> leave quantized
            LOG.warning("%s dequant skipped for %s: %s", fmt, key, ex)
            left = True
            continue
        out[key] = deq.to(torch.bfloat16).cpu()
        did = True
        if dequant_all or fmt != "modelopt_fp8":
            drop.update(key + suf for suf in scales)
        if not dequant_all:
            plan[key] = (fmt, scales)  # re-quantize after the LoRA fold
    for sk in drop:
        out.pop(sk, None)
    return out, did, left, plan


_FUSED_EXPERT_LORA_RE = re.compile(
    r"\.experts" + BASE_LAYER_NESTING + r"\.lora_[AB]\.weight$"
)
_PER_EXPERT_WEIGHT_RE = re.compile(
    r"\.experts\.\d+\.(?:gate_proj|up_proj|down_proj|w1|w2|w3|gate_up_proj)\.weight$"
)


def _detect_per_expert_unfused_mismatch(model_shards, lora_state) -> bool:
    """True if the adapter carries a FUSED expert LoRA (``experts.lora_A``, targeting a fused
    ``experts.gate_up_proj`` param) but the base stores experts PER-EXPERT and unfused
    (``experts.0.gate_proj.weight`` ...). In that case the fused adapter keys match no base tensor,
    so the expert LoRA would be *silently dropped* by the shard-by-shard merge. Peeks shard keys
    only (no tensor loads)."""
    if not any(_FUSED_EXPERT_LORA_RE.search(k) for k in lora_state):
        return False
    for shard in model_shards:
        try:
            if str(shard).endswith(".safetensors"):
                with safetensors.safe_open(shard, framework="pt") as f:
                    keys = list(f.keys())
            else:
                keys = list(
                    torch.load(shard, map_location="meta", weights_only=True).keys()  # nosec B614
                )
        except Exception:  # noqa: BLE001  # nosec B112 - unreadable shard: skip the peek, not fatal
            continue
        if any(_PER_EXPERT_WEIGHT_RE.search(k) for k in keys):
            return True
    return False


def _per_expert_weights_are_packed(model_shards) -> bool:
    """True if any per-expert unfused expert weight is packed uint8 (NVFP4/MXFP4 qdata) — the layout
    the expert-merge writer understands. Reads safetensors headers only."""
    for shard in model_shards:
        try:
            if str(shard).endswith(".safetensors"):
                with safetensors.safe_open(shard, framework="pt") as f:
                    for k in f.keys():
                        if _PER_EXPERT_WEIGHT_RE.search(k) and ".experts." in k:
                            if f.get_slice(k).get_dtype() == "U8":
                                return True
            else:
                tensors = torch.load(shard, map_location="meta", weights_only=True)  # nosec B614
                for k, t in tensors.items():
                    if _PER_EXPERT_WEIGHT_RE.search(k) and t.dtype == torch.uint8:
                        return True
        except Exception:  # noqa: BLE001  # nosec B112 - unreadable shard: skip the peek, not fatal
            continue
    return False


_EXPERT_TRIPLE_RE = re.compile(
    r"^(?P<prefix>.*\.experts)\.(?P<e>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj|w1|w2|w3)\."
    r"(?P<leaf>weight|weight_scale|weight_scale_2)$"
)
_EXPERT_LEAVES = ("weight", "weight_scale", "weight_scale_2")
# (fused runtime param name, per-expert checkpoint proj names, concatenated on the row axis in order)
_EXPERT_FUSED_GROUPS = (
    ("gate_up_proj", ("gate_proj", "up_proj")),
    ("gate_up_proj", ("w1", "w3")),
    ("down_proj", ("down_proj",)),
    ("down_proj", ("w2",)),
)


def _stack_expert_tensors(tensors, device):
    if torch.device(device).type == "cuda" and all(
        t.device.type == "cpu" and t.dtype == tensors[0].dtype for t in tensors
    ):
        # Stack directly into pinned storage to avoid a second host staging copy.
        staging = torch.empty(
            (len(tensors), *tensors[0].shape), dtype=tensors[0].dtype, pin_memory=True
        )
        torch.stack(tensors, out=staging)
        return staging.to(device, non_blocking=True)
    return torch.stack(tensors).to(device)


class _ExpertOutputTransfer:
    """Bound D2H overlap and make outputs CPU-ready when leaving the context."""

    def __init__(self):
        self.stream = None
        self.pending = deque()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.stream is not None:
            self.stream.synchronize()
        self.pending.clear()

    def copy(self, packed, scale):
        if packed.device.type != "cuda":
            return packed.cpu(), scale.cpu()
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=packed.device)
        while self.pending and self.pending[0][0].query():
            self.pending.popleft()
        if len(self.pending) >= 2:
            self.pending[0][0].synchronize()
            self.pending.popleft()
        outputs = []
        try:
            for tensor in (packed, scale):
                outputs.append(torch.empty_like(tensor, device="cpu", pin_memory=True))
        except RuntimeError as exc:
            outputs.clear()
            LOG.warning(
                "Pinned output allocation failed; using pageable copies: %s", exc
            )
        else:
            outputs = tuple(outputs)
        if not outputs:
            return packed.cpu(), scale.cpu()
        self.stream.wait_stream(torch.cuda.current_stream(packed.device))
        with torch.cuda.stream(self.stream):
            for output, tensor in zip(outputs, (packed, scale), strict=True):
                output.copy_(tensor, non_blocking=True)
                tensor.record_stream(self.stream)
            complete = torch.cuda.Event()
            complete.record(self.stream)
        # Keep both sides alive until DMA finishes, including on error paths.
        self.pending.append((complete, packed, scale, outputs))
        return outputs


class _Nvfp4ExpertMergeWriter:
    """Folds a FUSED expert LoRA (PEFT ParamWrapper over ``experts.gate_up_proj``/``down_proj``)
    into a base that stores experts PER-EXPERT unfused as modelopt NVFP4
    (``experts.<i>.<proj>.{weight,weight_scale,weight_scale_2}``), where no base key matches the
    adapter and the shard merge would otherwise drop the expert LoRA.

    ``consume`` claims the per-expert quantized tensors of LoRA-targeted layers out of each shard
    (buffering across shard boundaries, since a layer's expert list can be split). When a fused
    group is complete it dequantizes each expert (torchao, the same path training saw), fuses
    to the runtime 3D layout (stack experts, concat gate-then-up rows), folds the ParamWrapper
    delta, then unfuses and re-quantizes each expert back to NVFP4, so the merged checkpoint
    keeps the base's exact per-expert layout. Under ``dequant=True`` it emits the merged FUSED
    bf16 param instead (matching the bf16 fuse pass convention).

    ``scale_mode`` selects the requant grid (see ``_requant_by_format``): ``reuse`` keeps each
    expert's base grid; ``fresh`` (merge-aware adapters) rebuilds the FUSED grid the way the
    loader's ``fuse_nvfp4_experts`` did (one per-expert pts = max across projections, per-proj
    ratios folded into block scales), merges on it, and re-quantizes with the shared training
    quantizer, emitting the fused-max pts as every projection's ``weight_scale_2``, so the next
    load fuses exactly and the written grid is bitwise the grid training snapped to.
    """

    def __init__(
        self,
        lora_state: Dict[str, torch.Tensor],
        lora_config_dict: Dict,
        expected_num_experts: int,
        device: str,
        dequant: bool = False,
        scale_mode: str = "reuse",
        param_wrapper_map: Optional[Dict[str, ParamWrapperTarget]] = None,
        weight_renamings: Optional[Dict[str, str]] = None,
        expert_chunk: int = 32,
        merge_compile: bool = False,
        merge_compile_precision: str = "strict",
    ):
        if expert_chunk < 1:
            raise ValueError(f"expert_chunk must be >= 1, got {expert_chunk}")
        self.expert_chunk = expert_chunk
        self.compiled_merge = None
        if merge_compile:
            from axolotl.cli.utils.compiled_lora_merge import CompiledExpertMerge

            if scale_mode == "fresh":
                self.compiled_merge = CompiledExpertMerge(merge_compile_precision)
            else:
                LOG.warning(
                    "merge_compile requires merge-aware NVFP4 experts; using eager merging"
                )
        self.lora_state = lora_state
        self.param_wrapper_map = param_wrapper_map
        self.weight_renamings = weight_renamings
        self.lora_config_dict = lora_config_dict
        self.num_experts = expected_num_experts
        self.dequant = dequant
        self.scale_mode = scale_mode
        self._dev = _merge_device(device)
        # prefix -> proj -> expert_idx -> {leaf: tensor}
        self.pending: Dict[str, Dict[str, Dict[int, Dict[str, torch.Tensor]]]] = {}
        self._prefix_lora: Dict[str, bool] = {}
        self._output_transfer = _ExpertOutputTransfer()
        self.merged_groups = 0
        self._delta_mag_sum = 0.0
        self._base_mag_sum = 0.0

    def _prefix_has_fused_lora(self, prefix: str) -> bool:
        has = self._prefix_lora.get(prefix)
        if has is None:
            if self.param_wrapper_map is not None:
                has = any(
                    _param_wrapper_target(
                        f"{prefix}.{name}",
                        self.param_wrapper_map,
                        self.weight_renamings,
                    )
                    is not None
                    for name, _ in _EXPERT_FUSED_GROUPS
                )
            else:
                pattern = re.compile(
                    re.escape(f"base_model.model.{prefix}")
                    + BASE_LAYER_NESTING
                    + r"\.lora_A\.weight$"
                )
                has = any(pattern.fullmatch(key) for key in self.lora_state)
            self._prefix_lora[prefix] = has
        return has

    @torch.no_grad()
    def consume(
        self, shard_tensors: Dict[str, torch.Tensor]
    ) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], int]:
        """Claim this shard's per-expert NVFP4 tensors for LoRA-targeted expert modules and emit
        the merged tensors of every layer group that is now complete. Returns
        ``(remaining_shard_tensors, emitted_tensors, merged_lora_count)``."""
        with self._output_transfer:
            return self._consume(shard_tensors)

    def _consume(self, shard_tensors):
        remaining = dict(shard_tensors)
        for key in list(remaining):
            m = _EXPERT_TRIPLE_RE.match(key)
            if m is None or not self._prefix_has_fused_lora(m["prefix"]):
                continue
            # only the packed-uint8 layout is understood; a float weight (bf16 base) flows through
            if m["leaf"] == "weight" and remaining[key].dtype != torch.uint8:
                continue
            self.pending.setdefault(m["prefix"], {}).setdefault(
                m["proj"], {}
            ).setdefault(int(m["e"]), {})[m["leaf"]] = remaining.pop(key)

        emitted: Dict[str, torch.Tensor] = {}
        merged = 0
        for prefix in list(self.pending):
            for fused_name, members in _EXPERT_FUSED_GROUPS:
                if not self._group_complete(prefix, members):
                    continue
                out, n = self._process_group(prefix, fused_name, members)
                emitted.update(out)
                merged += n
                for mp in members:
                    del self.pending[prefix][mp]
            if not self.pending[prefix]:
                del self.pending[prefix]
        self.merged_groups += merged
        return remaining, emitted, merged

    def _group_complete(self, prefix: str, members: tuple) -> bool:
        projs = self.pending[prefix]
        if not any(mp in projs for mp in members):
            return False
        expected = set(range(self.num_experts))
        return all(
            mp in projs
            and set(projs[mp]) == expected
            and all(
                all(leaf in projs[mp][e] for leaf in _EXPERT_LEAVES) for e in expected
            )
            for mp in members
        )

    def _process_group(
        self, prefix: str, fused_name: str, members: tuple
    ) -> tuple[Dict[str, torch.Tensor], int]:
        projs = self.pending[prefix]
        E = self.num_experts
        # fused shape from the packed qdata headers (rows N, packed K/2 -> K), no dequant needed
        row_counts = [projs[mp][0]["weight"].shape[0] for mp in members]
        k_dim = projs[members[0]][0]["weight"].shape[1] * 2
        fused_key = f"{prefix}.{fused_name}"
        lora_a, lora_b, _ = _find_param_wrapper_lora(
            self.lora_state,
            fused_key,
            tensor_shape=(E, sum(row_counts), k_dim),
            param_wrapper_map=self.param_wrapper_map,
            weight_renamings=self.weight_renamings,
        )
        emitted: Dict[str, torch.Tensor] = {}
        if lora_a is None or lora_b is None:
            LOG.warning(
                "expert-merge writer: no shape-matching fused LoRA for %s; "
                "passing its per-expert tensors through unchanged",
                fused_key,
            )
            for mp in members:
                for e in range(E):
                    for leaf, t in projs[mp][e].items():
                        emitted[f"{prefix}.{e}.{mp}.{leaf}"] = t
            return emitted, 0

        dev = self._dev
        fresh = self.scale_mode == "fresh"
        pts_all: list = []
        pts_fused = None
        fold: list = []
        requant_scales = {}
        if fresh:
            # mirror fuse_nvfp4_experts: one per-expert pts (max across projs), each
            # proj's ratio folded into its block scales -> dequant here == the fused
            # weight training fake-quantized against
            pts_all = [
                torch.stack(
                    [
                        projs[mp][e]["weight_scale_2"].float().reshape(())
                        for e in range(E)
                    ]
                ).view(-1, 1, 1)
                for mp in members
            ]
            pts_fused = pts_all[0]
            for pts_i in pts_all[1:]:
                pts_fused = torch.maximum(pts_fused, pts_i)
            # decided over all experts so a chunk folds exactly when the whole group would
            fold = [not torch.allclose(pts_i, pts_fused) for pts_i in pts_all]
            if not self.dequant:
                for mp in members:
                    # Preserve each checkpoint scale's rounding and independent storage.
                    scales = [
                        pts_fused[e]
                        .reshape(projs[mp][e]["weight_scale_2"].shape)
                        .to(projs[mp][e]["weight_scale_2"].dtype)
                        .clone()
                        for e in range(E)
                    ]
                    requant_scales[mp] = (
                        scales,
                        torch.stack([s.float().reshape(()) for s in scales]).to(dev),
                    )
            pts_all = [pts.to(dev) for pts in pts_all]
            pts_fused = pts_fused.to(dev)
        target = _param_wrapper_target(
            fused_key, self.param_wrapper_map, self.weight_renamings
        )
        r = lora_a.shape[0] // E
        a_3d = lora_a.reshape(E, r, lora_a.shape[-1])
        b_3d = lora_b.reshape(lora_b.shape[0], r, E)
        fused_out = (
            torch.empty((E, sum(row_counts), k_dim), dtype=torch.bfloat16)
            if self.dequant
            else None
        )
        # full-group fp32 intermediates (dequant, PEFT's weight clone, delta, sum) peak
        # near 100 GB for a 256-expert gate_up; every step is per-expert, so chunk them
        for e0 in range(0, E, self.expert_chunk):
            e1 = min(E, e0 + self.expert_chunk)
            fused = self._dequant_chunk(
                projs, members, e0, e1, pts_all, pts_fused, fold
            )
            chunk_a = a_3d[e0:e1].reshape(-1, a_3d.shape[-1]).to(dev)
            chunk_b = b_3d[:, :, e0:e1].reshape(b_3d.shape[0], -1).to(dev)

            def eager_merge(
                fused=fused, chunk_a=chunk_a, chunk_b=chunk_b, weight=(e1 - e0) / E
            ):
                delta = _build_peft_layer_and_get_delta(
                    chunk_a,
                    chunk_b,
                    self.lora_config_dict,
                    fused,
                    is_param_wrapper=True,
                    is_transposed=target.is_transposed if target else None,
                    lora_alpha_override=target.alpha if target else None,
                    canonical_fp32=fresh,
                )
                if not fresh and not self.dequant:
                    self._delta_mag_sum += float(delta.float().abs().mean()) * weight
                    self._base_mag_sum += float(fused.float().abs().mean()) * weight
                return (fused.float() + delta.float()).to(torch.bfloat16)

            merged_t = None
            if self.compiled_merge is not None and not (
                target and target.is_transposed
            ):
                alpha = (
                    target.alpha
                    if target
                    else self.lora_config_dict.get(
                        "lora_alpha", self.lora_config_dict.get("r", 1)
                    )
                )
                scaling = alpha / (
                    math.sqrt(r) if self.lora_config_dict.get("use_rslora") else r
                )
                merged_t = self.compiled_merge(
                    fused, chunk_a, chunk_b, scaling, eager_merge
                )
            if merged_t is None:
                merged_t = eager_merge()
            del fused, chunk_a, chunk_b, eager_merge

            if fused_out is not None:
                fused_out[e0:e1].copy_(merged_t)
                continue

            start = 0
            for mp, rows in zip(members, row_counts, strict=True):
                part = merged_t[:, start : start + rows, :]
                start += rows
                emitted.update(
                    self._requant_chunk(
                        projs, prefix, mp, part, e0, e1, requant_scales.get(mp)
                    )
                )
            del merged_t

        if fused_out is not None:
            emitted[fused_key] = fused_out
        return emitted, 1

    def _dequant_chunk(self, projs, members, e0, e1, pts_all, pts_fused, fold):
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

        dev = self._dev
        per_proj = []
        for i, mp in enumerate(members):
            if pts_fused is None:
                per_proj.append(
                    torch.stack(
                        [
                            _dequant_nvfp4(
                                projs[mp][e]["weight"],
                                projs[mp][e]["weight_scale"],
                                projs[mp][e]["weight_scale_2"],
                                dev,
                            )
                            for e in range(e0, e1)
                        ],
                        dim=0,
                    )
                )
                continue
            qd = _stack_expert_tensors(
                [projs[mp][e]["weight"] for e in range(e0, e1)], dev
            )
            sc = _stack_expert_tensors(
                [projs[mp][e]["weight_scale"] for e in range(e0, e1)], dev
            )
            pts = pts_fused[e0:e1]
            if fold[i]:
                sc = (sc.float() * (pts_all[i][e0:e1] / pts)).to(torch.float8_e4m3fn)
            nv = NVFP4Tensor(qd, sc, 16, torch.bfloat16, per_tensor_scale=pts)
            per_proj.append(nv.dequantize(torch.bfloat16))
        return per_proj[0] if len(per_proj) == 1 else torch.cat(per_proj, dim=1)

    def _requant_chunk(self, projs, prefix, mp, part, e0, e1, requant_scales):
        from axolotl.integrations.kernels.libs.sonicmoe.nvfp4_quant import (
            quantize_nvfp4_merge,
        )

        dev = self._dev
        if requant_scales is not None:
            scales, pts = requant_scales
            sc2_out = scales[e0:e1]
            pts = pts[e0:e1]
            packed, scale = quantize_nvfp4_merge(part.float(), pts, scale_mode="fresh")
        else:
            sc2_out = [projs[mp][e]["weight_scale_2"] for e in range(e0, e1)]
            pts = torch.stack([s.float().reshape(()) for s in sc2_out]).to(dev)
            base_sc = _stack_expert_tensors(
                [projs[mp][e]["weight_scale"] for e in range(e0, e1)], dev
            )
            packed, scale = quantize_nvfp4_merge(
                part.float(), pts, scale_mode="reuse", base_block_scale=base_sc
            )
        # one transfer per chunk; per-expert rows are disjoint views, which safetensors accepts
        packed, scale = self._copy_outputs_to_cpu(packed, scale)
        emitted = {}
        for i, e in enumerate(range(e0, e1)):
            wkey = f"{prefix}.{e}.{mp}.weight"
            emitted[wkey] = packed[i]
            emitted[wkey + "_scale"] = scale[i]
            emitted[wkey + "_scale_2"] = sc2_out[i]
        return emitted

    def _copy_outputs_to_cpu(self, packed, scale):
        return self._output_transfer.copy(packed, scale)

    def assert_drained(self) -> None:
        if self.pending:
            detail = {
                prefix: {mp: len(ed) for mp, ed in projs.items()}
                for prefix, projs in self.pending.items()
            }
            raise RuntimeError(
                f"expert-merge writer: expert groups never completed (experts seen per projection: "
                f"{detail}; expected {self.num_experts} per projection with weight/weight_scale/"
                f"weight_scale_2 each). The base checkpoint is missing per-expert tensors."
            )
        if self._base_mag_sum > 0:
            ratio = self._delta_mag_sum / self._base_mag_sum
            if ratio < 0.02:
                LOG.warning(
                    "NEAR-NO-OP expert merge: mean |LoRA delta| is %.2f%% of mean |base weight|, "
                    "far below the NVFP4 grid step (~25-50%% of the block max), so re-rounding "
                    "onto the base grid erases most of the adapter. Train with "
                    "nvfp4_merge_aware: true, merge with --dequant (bf16, fully preserves the "
                    "adapter), or serve base + adapter unmerged.",
                    100.0 * ratio,
                )


def _update_config_vocab_size(output_path: Path, vocab_size: int) -> None:
    """After carrying a resized ``embed_tokens`` into the merge, set ``vocab_size`` in the merged
    ``config.json`` (and any nested text config) so the checkpoint loads with the enlarged vocab."""
    import json as _json

    cfg_path = output_path / "config.json"
    if not cfg_path.exists():
        return
    cfg = _json.loads(cfg_path.read_text())
    changed = cfg.get("vocab_size") != vocab_size
    cfg["vocab_size"] = vocab_size
    for sub in ("text_config", "llm_config"):
        if isinstance(cfg.get(sub), dict):
            cfg[sub]["vocab_size"] = vocab_size
            changed = True
    if changed:
        cfg_path.write_text(_json.dumps(cfg, indent=2))
        LOG.info(
            "Set merged config.json vocab_size=%d (resized embeddings carried)",
            vocab_size,
        )


def _find_full_override(
    lora_state: Dict[str, torch.Tensor], key: str
) -> Optional[torch.Tensor]:
    """Return the adapter's FULL-weight override for a base ``key`` if present, else None.

    PEFT saves trainable non-LoRA modules — ``modules_to_save`` and resized ``embed_tokens`` /
    ``lm_head`` — as plain ``base_model.model.<key>`` tensors (no ``lora_A``/``lora_B``). These must
    REPLACE the base weight at merge, not be ignored (otherwise a resized vocab / trained head is
    silently dropped). Matches ``.weight`` overrides only; ignores any ``.lora_`` tensor."""
    if not key.endswith(".weight") or ".lora_" in key:
        return None
    for cand in (
        "base_model.model." + key,
        "base_model.model.model." + key,
        "base_model.model." + key.replace("modules_to_save.", ""),
    ):
        t = lora_state.get(cand)
        if t is not None and ".lora_" not in cand:
            return t
    # PEFT modules_to_save layout: ...<module>.modules_to_save.default.weight
    ms = (
        "base_model.model." + key[: -len(".weight")] + ".modules_to_save.default.weight"
    )
    return lora_state.get(ms)


def _strip_quantization_config(output_path: Path) -> None:
    """After a dequantizing merge, remove ``quantization_config`` from the merged ``config.json`` so
    the merged checkpoint loads as bf16 (not FineGrainedFP8 / bitsandbytes 4-bit) and set
    ``torch_dtype`` to bfloat16."""
    import json as _json

    cfg_path = output_path / "config.json"
    if not cfg_path.exists():
        return
    cfg = _json.loads(cfg_path.read_text())
    changed = cfg.pop("quantization_config", None) is not None
    if cfg.get("torch_dtype") not in (None, "bfloat16"):
        cfg["torch_dtype"] = "bfloat16"
        changed = True
    if changed:
        cfg_path.write_text(_json.dumps(cfg, indent=2))
        LOG.info(
            "Stripped quantization_config from merged config.json (dequantized -> bf16 merge)"
        )


_QUANT_DTYPES = {
    torch.float8_e4m3fn,
    getattr(torch, "float8_e5m2", torch.float8_e4m3fn),
    torch.uint8,
    torch.int8,
}
_WARNED_UNDEQUANT: set = set()


def _warn_if_quant_undequantized(key: str, tensor: torch.Tensor, do_nf4: bool) -> None:
    """Loudly warn (once/key) if a LoRA delta is about to be folded into a still-quantized weight
    that the shard dequant did NOT convert to a real dtype (an unhandled format — e.g. mxfp4, a
    per-tensor-fp8 with a scalar scale, or a per-expert-unfused nvfp4/mxfp4 layout). Folding into raw
    packed bytes silently corrupts the weight; NF4 is handled by the simulate_nf4 roundtrip and is
    exempt."""
    if do_nf4 or tensor.dtype not in _QUANT_DTYPES or key in _WARNED_UNDEQUANT:
        return
    _WARNED_UNDEQUANT.add(key)
    LOG.warning(
        "LoRA merge: '%s' is still %s (a quantized format the merge did not dequantize) yet a LoRA "
        "delta targets it — folding into raw quantized data is WRONG. This format is unsupported by "
        "the efficient merge (handled: bf16, nf4-sim, bnb-4bit, block-fp8, mxfp8, fused-nvfp4). For per-expert "
        "nvfp4/mxfp4 experts use the nvfp4 expert-merge writer; otherwise use merge_method: legacy.",
        key,
        tensor.dtype,
    )


_RUNTIME_PREFIXES = (
    "model.",
    "model.language_model.",
    "model.language_model.model.",
)


def _lookup_layer_entry(
    layer_type_map: Optional[Dict[str, str]], key: str
) -> Tuple[Optional[str], str]:
    """Resolve a checkpoint key to its runtime module type and the key that matched."""
    if not layer_type_map:
        return None, key
    mod_path = key.removesuffix(".weight")
    layer_type = layer_type_map.get(mod_path)
    if layer_type is not None:
        return layer_type, key
    for prefix in _RUNTIME_PREFIXES:
        layer_type = layer_type_map.get(prefix + mod_path)
        if layer_type:
            return layer_type, prefix + key
    return None, key


def _lookup_layer_type(
    layer_type_map: Optional[Dict[str, str]], key: str
) -> Optional[str]:
    """Resolve a checkpoint key to its runtime module type across prefix variations."""
    return _lookup_layer_entry(layer_type_map, key)[0]


def _runtime_key(
    key: str,
    weight_renamings: Optional[Dict[str, str]],
    layer_type_map: Optional[Dict[str, str]],
) -> str:
    """The checkpoint key's runtime spelling: the first renaming the type map knows."""
    for candidate in (key, *_renamed_key_candidates(key, weight_renamings)):
        layer_type, runtime_key = _lookup_layer_entry(layer_type_map, candidate)
        if layer_type is not None:
            return runtime_key
    candidates = _renamed_key_candidates(key, weight_renamings)
    return candidates[-1] if candidates else key


def _should_nf4_roundtrip(
    key: str,
    tensor: torch.Tensor,
    simulate_nf4: bool,
    simulate_nf4_experts: bool,
) -> bool:
    """Determine if a tensor should undergo NF4 quantization roundtrip."""
    if tensor.ndim < 2:
        return False
    if simulate_nf4:
        return True
    if simulate_nf4_experts and tensor.ndim >= 3 and "expert" in key.lower():
        return True
    return False


def _record_merge_retention(retention, base, delta, merged) -> None:
    if retention is None or merged.dtype not in (torch.bfloat16, torch.float16):
        return
    retention.update(
        delta.to(torch.float32),
        merged.float() - base.to(merged.dtype).float(),
    )
    retention.modules += 1


def _merge_tensor_with_lora(
    tensor: torch.Tensor,
    key: str,
    lora_state: Dict[str, torch.Tensor],
    scale: float,
    lora_config_dict: Dict,
    device: str,
    simulate_nf4: bool = False,
    simulate_nf4_experts: bool = False,
    nf4_blocksize: Optional[int] = None,
    nf4_double_quant: bool = True,
    nf4_backend: str = "bitsandbytes",
    nf4_skips: Optional[set[str]] = None,
    nf4_dtype: Optional[torch.dtype] = None,
    nf4_modules: Optional[set[str]] = None,
    use_dora: bool = False,
    weight_renamings: Optional[Dict[str, str]] = None,
    layer_type_map: Optional[Dict[str, str]] = None,
    param_wrapper_map: Optional[Dict[str, ParamWrapperTarget]] = None,
    canonical_fp32: bool = False,
    retention: Optional[MergeRetention] = None,
) -> tuple[torch.Tensor, bool]:
    """
    Helper function to merge a single tensor with its corresponding LoRA weights.

    Args:
        tensor: Base model tensor
        key: Tensor key/name
        lora_state: Dictionary containing LoRA weights
        scale: LoRA scaling factor (alpha/r)
        lora_config_dict: LoRA configuration dictionary
        device: Device to perform computations on
        simulate_nf4: Whether to simulate NF4 quantization roundtrip for all weights
        simulate_nf4_experts: Whether to simulate NF4 roundtrip for MoE expert tensors only
        nf4_blocksize: Block size for NF4 quantization
        nf4_double_quant: Whether to use double quantization
        use_dora: Whether to apply DoRA (Weight-Decomposed LoRA) merging
        weight_renamings: Optional key renamings from transformers conversion mapping
        retention: Accumulates how much of each delta survives the cast back to a
            half-precision base dtype

    Returns:
        Tuple of (merged tensor, whether LoRA was applied)
    """
    target = _param_wrapper_target(key, param_wrapper_map, weight_renamings)
    lora_a, lora_b = (
        (None, None)
        if target is not None
        else find_lora_weights(lora_state, key, weight_renamings)
    )

    do_nf4 = _should_nf4_roundtrip(key, tensor, simulate_nf4, simulate_nf4_experts)
    if nf4_backend == "torchao" or nf4_skips is not None:
        from axolotl.utils.nf4 import nf4_should_quantize

        # the type map and the exclusions are spelled in runtime names
        runtime_key = _runtime_key(key, weight_renamings, layer_type_map)
        do_nf4 = nf4_should_quantize(
            runtime_key,
            linear=bool(
                simulate_nf4
                and tensor.ndim == 2
                and (
                    _lookup_layer_type(layer_type_map, runtime_key) == "Linear"
                    if layer_type_map
                    else nf4_backend != "torchao"
                )
            ),
            expert=bool(
                simulate_nf4_experts and tensor.ndim >= 3 and "expert" in key.lower()
            ),
            skips=nf4_skips if nf4_skips is not None else {"lm_head", "embed_out"},
        )
    elif nf4_modules is not None:
        runtime_key = _runtime_key(key, weight_renamings, layer_type_map)
        do_nf4 = runtime_key.removesuffix(".weight") in nf4_modules or (
            simulate_nf4_experts and tensor.ndim >= 3 and "expert" in key.lower()
        )

    if lora_a is not None and lora_b is not None:
        LOG.debug(f"Merging LoRA for {key}: {lora_a.shape}, {lora_b.shape}")
        _warn_if_quant_undequantized(key, tensor, do_nf4)

        original_dtype = tensor.dtype

        # Simulate NF4 quantization roundtrip to match QLoRA training dynamics
        if do_nf4:
            tensor = _simulate_nf4_roundtrip(
                tensor,
                blocksize=nf4_blocksize,
                compress_statistics=nf4_double_quant,
                backend=nf4_backend,
                quantization_dtype=nf4_dtype,
                device=device,
            )

        magnitude = (
            _find_dora_magnitude(lora_state, key, weight_renamings)
            if use_dora
            else None
        )

        # Look up layer type from meta-device model introspection
        _layer_type = _lookup_layer_type(layer_type_map, key)

        base = tensor.to(device)
        delta = _build_peft_layer_and_get_delta(
            lora_a.to(device),
            lora_b.to(device),
            lora_config_dict,
            base,
            magnitude=magnitude.to(device) if magnitude is not None else None,
            layer_type=_layer_type,
            lora_alpha_override=_resolve_lora_alpha_for_key(
                key, lora_config_dict, weight_renamings
            ),
            canonical_fp32=canonical_fp32,
        )
        merged_tensor = (base.to(torch.float32) + delta.to(torch.float32)).to(
            original_dtype
        )
        _record_merge_retention(retention, base, delta, merged_tensor)
        return merged_tensor.detach().cpu(), True
    else:
        # Try ParamWrapper LoRA (lora_target_parameters) — the LoRA targets a
        # parent module and this weight is a sub-parameter of that module.
        if target is not None or tensor.ndim >= 3:
            pw_a, pw_b, param_name = _find_param_wrapper_lora(
                lora_state,
                key,
                tensor_shape=tuple(tensor.shape),
                param_wrapper_map=param_wrapper_map,
                weight_renamings=weight_renamings,
            )
            if pw_a is not None and pw_b is not None:
                LOG.debug(
                    f"Merging ParamWrapper LoRA for {key} "
                    f"(param={param_name}): {pw_a.shape}, {pw_b.shape}"
                )
                _warn_if_quant_undequantized(key, tensor, do_nf4)
                if do_nf4:
                    tensor = _simulate_nf4_roundtrip(
                        tensor,
                        blocksize=nf4_blocksize,
                        compress_statistics=nf4_double_quant,
                        backend=nf4_backend,
                        quantization_dtype=nf4_dtype,
                        device=device,
                    )
                original_dtype = tensor.dtype
                base = tensor.to(device)
                delta = _build_peft_layer_and_get_delta(
                    pw_a.to(device),
                    pw_b.to(device),
                    lora_config_dict,
                    base,
                    is_param_wrapper=True,
                    is_transposed=target.is_transposed if target else None,
                    lora_alpha_override=target.alpha
                    if target
                    else _resolve_lora_alpha_for_key(
                        key, lora_config_dict, weight_renamings
                    ),
                    canonical_fp32=canonical_fp32,
                )
                merged = (base.to(torch.float32) + delta.to(torch.float32)).to(
                    original_dtype
                )
                _record_merge_retention(retention, base, delta, merged)
                return merged.detach().cpu(), True

        if do_nf4:
            tensor = _simulate_nf4_roundtrip(
                tensor,
                blocksize=nf4_blocksize,
                compress_statistics=nf4_double_quant,
                backend=nf4_backend,
                quantization_dtype=nf4_dtype,
                device=device,
            )
        return tensor.detach().cpu(), False


def _get_conversion_info(
    base_model_path: Path,
    trust_remote_code: bool = False,
    meta_model=None,
) -> tuple[Dict[str, str], list]:
    """
    Load the model's config.json and check if transformers has WeightRenaming
    or WeightConverter mappings for this model type.

    Returns:
        - dict of {source_pattern: target_pattern} for simple renamings
        - list of WeightConverter objects for fuse/unfuse operations
    """
    import json as _json

    config_path = base_model_path / "config.json"
    if not config_path.exists():
        return {}, []

    try:
        with open(config_path) as f:
            model_config = _json.load(f)
    except (OSError, _json.JSONDecodeError):
        return {}, []

    model_type = model_config.get("model_type")
    if not model_type:
        return {}, []

    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming
    except ImportError:
        return {}, []

    conversions = get_checkpoint_conversion_mapping(model_type)

    # The per-model walk also yields scoped sub-module renamings, which the
    # model_type mapping omits. Converters stay on the model_type list so
    # fuse/unfuse is unchanged.
    rename_conversions = (
        _get_model_conversion_mapping(base_model_path, trust_remote_code, meta_model)
        or conversions
    )
    prefix_renaming = _base_model_prefix_renaming(meta_model)
    if not conversions and not rename_conversions:
        return prefix_renaming, []

    renamings = {}
    for conv in rename_conversions:
        if not isinstance(conv, WeightRenaming):
            continue
        # WeightRenaming stores patterns as lists internally
        src_list = (
            conv.source_patterns
            if isinstance(conv.source_patterns, list)
            else [conv.source_patterns]
        )
        tgt_list = (
            conv.target_patterns
            if isinstance(conv.target_patterns, list)
            else [conv.target_patterns]
        )
        if len(src_list) == 1 and len(tgt_list) == 1:
            scoped = _scope_renaming(
                src_list[0],
                tgt_list[0],
                getattr(conv, "scope_prefix", None),
                getattr(conv, "base_model_prefix", None),
            )
            if scoped is not None:
                renamings[scoped[0]] = scoped[1]

    # last, so composing every renaming yields the full runtime key
    renamings.update(prefix_renaming)
    weight_converters = [c for c in conversions or [] if isinstance(c, WeightConverter)]

    return renamings, weight_converters


def _base_model_prefix_renaming(meta_model) -> Dict[str, str]:
    """Prepend `base_model_prefix` to keys saved without it, as from_pretrained does."""
    prefix = getattr(meta_model, "base_model_prefix", "")
    base = getattr(meta_model, prefix, None) if prefix else None
    if base is None or base is meta_model:
        return {}
    top_level = {name for name, _ in meta_model.named_children()}
    children = sorted(
        name for name, _ in base.named_children() if name not in top_level
    )
    if not children:
        return {}
    alternation = "|".join(re.escape(name) for name in children)
    return {_ComposeOnlyPattern(rf"^(?=(?:{alternation})\.)"): f"{prefix}."}


def _scope_renaming(
    source_pattern: str,
    target_pattern: str,
    scope_prefix: Optional[str],
    base_model_prefix: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Rewrite a sub-module renaming so it matches full checkpoint keys."""
    if not scope_prefix:
        return source_pattern, target_pattern
    if source_pattern.startswith("^"):
        return (
            f"^{re.escape(scope_prefix + '.')}{source_pattern[1:]}",
            f"{scope_prefix}.{target_pattern}",
        )
    # Unanchored: first match after the scope prefix, which is kept (transformers' _scoped_match).
    prefix = re.escape(scope_prefix + ".")
    if base_model_prefix:
        prefix = f"(?:{re.escape(base_model_prefix + '.')})?{prefix}"
    shifted = re.sub(
        r"\\(\d+)", lambda m: f"\\g<{int(m.group(1)) + 1}>", target_pattern
    )
    return f"^({prefix}.*?){source_pattern}", f"\\g<1>{shifted}"


def _get_model_conversion_mapping(
    base_model_path: Path, trust_remote_code: bool = False, meta_model=None
) -> Optional[list]:
    """Resolve transformers' full conversion list, including sub-module scopes."""
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
    except ImportError:
        return None

    model = meta_model or _build_meta_model(
        base_model_path, trust_remote_code=trust_remote_code
    )
    if model is None:
        return None
    try:
        return get_model_conversion_mapping(model)
    except Exception:  # noqa: BLE001
        LOG.debug("Could not resolve per-model weight conversion mapping")
        return None


def _get_expected_num_experts(base_model_path: Path) -> Optional[int]:
    """Expert count from config.json, used to detect expert lists split across shards."""
    import json as _json

    config_path = base_model_path / "config.json"
    if not config_path.exists():
        return None
    try:
        cfg = _json.loads(config_path.read_text())
    except (OSError, _json.JSONDecodeError):
        return None
    for sub in (cfg, cfg.get("text_config"), cfg.get("llm_config")):
        if not isinstance(sub, dict):
            continue
        for key in (
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "num_routed_experts",
        ):
            val = sub.get(key)
            if isinstance(val, int) and val > 0:
                return val
    return None


class _FusedExpertCarry:
    """Holds the per-expert tensors of expert groups whose expert list is split across shards
    until the shard that completes the group, so the fuse/merge/unfuse pass always sees the
    whole list instead of leaving a partial group unmerged in every shard."""

    def __init__(self):
        # (converter index, fused key) -> {checkpoint key: tensor}
        self.pending: Dict[tuple[int, str], Dict[str, torch.Tensor]] = {}

    def take(self, converter_idx: int) -> Dict[str, torch.Tensor]:
        released: Dict[str, torch.Tensor] = {}
        for ident in [i for i in self.pending if i[0] == converter_idx]:
            released.update(self.pending.pop(ident))
        return released

    def hold(
        self, converter_idx: int, fused_key: str, tensors: Dict[str, torch.Tensor]
    ) -> None:
        self.pending[(converter_idx, fused_key)] = tensors

    def assert_drained(self) -> None:
        if not self.pending:
            return
        detail = {
            fused_key: len(tensors) for (_, fused_key), tensors in self.pending.items()
        }
        raise RuntimeError(
            "fuse/unfuse merge: expert groups never completed across all shards, so their "
            "LoRA was never merged (per-expert tensors still held, by fused key: "
            f"{detail}). The base checkpoint is missing per-expert tensors for the "
            "expert count declared in config.json."
        )


def _fuse_and_unfuse_with_merge(
    shard_tensors: Dict[str, torch.Tensor],
    weight_converters: list,
    lora_state: Dict[str, torch.Tensor],
    scale: float,
    lora_config_dict: Dict,
    device: str,
    simulate_nf4: bool = False,
    simulate_nf4_experts: bool = False,
    nf4_blocksize: Optional[int] = None,
    nf4_double_quant: bool = True,
    nf4_backend: str = "bitsandbytes",
    nf4_skips: Optional[set[str]] = None,
    nf4_dtype: Optional[torch.dtype] = None,
    nf4_modules: Optional[set[str]] = None,
    use_dora: bool = False,
    weight_renamings: Optional[Dict[str, str]] = None,
    layer_type_map: Optional[Dict[str, str]] = None,
    expected_num_experts: Optional[int] = None,
    param_wrapper_map: Optional[Dict[str, ParamWrapperTarget]] = None,
    carry: Optional[_FusedExpertCarry] = None,
    canonical_fp32: bool = False,
    inplace: bool = False,
) -> tuple[Dict[str, torch.Tensor], int, set]:
    """
    For tensors matching WeightConverter patterns (MoE expert weights):
    1. Fuse checkpoint-format tensors into runtime-format (e.g., per-expert → fused 3D)
    2. Apply NF4 roundtrip + LoRA merge on the fused tensor
    3. Save fused runtime tensors in the shard that completes each group

    ``inplace`` transfers ownership of consumed source tensors out of ``shard_tensors``.

    Returns:
        - Updated tensor dict
        - Count of merged LoRA targets
        - Set of keys that were processed (fused/merged/unfused) and should be
          skipped by the per-tensor merge pass to avoid double NF4 roundtrip
    """
    import re

    from transformers.core_model_loading import Concatenate, MergeModulelist

    result = shard_tensors if inplace else dict(shard_tensors)
    merged_count = 0
    processed_keys: set = set()  # Keys that were fuse/unfuse processed

    for converter_idx, converter in enumerate(weight_converters):
        if carry is not None:
            result.update(carry.take(converter_idx))
        src_patterns = (
            converter.source_patterns
            if isinstance(converter.source_patterns, list)
            else [converter.source_patterns]
        )
        tgt_patterns = (
            converter.target_patterns
            if isinstance(converter.target_patterns, list)
            else [converter.target_patterns]
        )

        # Build regex for each source pattern
        pattern_regexes = []
        for pat in src_patterns:
            regex_str = re.escape(pat).replace(r"\.\*\.", r"\.(\d+)\.")
            regex_str = (
                regex_str.rstrip(r"\$") if regex_str.endswith(r"\$") else regex_str
            )
            pattern_regexes.append(re.compile(r"(.*\.)?" + regex_str + "$"))

        # Group matching keys by layer prefix and source pattern
        # Store keys only so completed groups do not retain their source tensors.
        layer_groups: Dict[str, Dict[int, Dict[int, str]]] = {}

        for key in list(result.keys()):
            for pat_idx, pat_regex in enumerate(pattern_regexes):
                match = pat_regex.match(key)
                if match:
                    prefix = match.group(1) or ""
                    # Extract expert index from the matched portion
                    remaining = key[len(prefix) :]
                    expert_match = re.search(r"\.(\d+)\.", remaining)
                    expert_idx = int(expert_match.group(1)) if expert_match else 0

                    layer_groups.setdefault(prefix, {}).setdefault(pat_idx, {})[
                        expert_idx
                    ] = key
                    break

        is_expert_list = any(
            isinstance(op, MergeModulelist) for op in converter.operations
        )

        # Process each layer group
        for prefix, pat_groups in layer_groups.items():
            # Check we have all source patterns for this layer
            if not pat_groups:
                continue

            # Shards are processed one at a time, so a layer's expert list can be
            # split across shard boundaries. Fusing a partial list either crashes
            # (gate/up count mismatch in torch.cat) or silently fuses a subset of
            # experts under the fused key. Fusing still-quantized tensors is also
            # wrong: it stacks raw qdata and orphans the per-expert scale siblings.
            # Skip fusion in both cases; the per-tensor pass carries the tensors
            # through unchanged.
            index_sets = [set(g.keys()) for g in pat_groups.values()]
            complete = (
                len(pat_groups) == len(pattern_regexes)
                and all(s == index_sets[0] for s in index_sets[1:])
                and index_sets[0] == set(range(len(index_sets[0])))
                and (
                    not is_expert_list
                    or expected_num_experts is None
                    or len(index_sets[0]) == expected_num_experts
                )
            )
            skip_reason = None
            if not complete:
                expected_str = (
                    f", expected {expected_num_experts}"
                    if is_expert_list and expected_num_experts is not None
                    else ""
                )
                skip_reason = (
                    "expert list incomplete in this shard (found "
                    f"{[len(pat_groups[p]) for p in sorted(pat_groups)]} experts "
                    f"per pattern{expected_str})"
                )
            elif any(
                result[k].dtype in _QUANT_DTYPES
                or k + "_scale" in result
                or k + "_scale_inv" in result
                for g in pat_groups.values()
                for k in g.values()
            ):
                skip_reason = "tensors are still quantized (raw qdata cannot be fused)"
            if skip_reason:
                if carry is not None and not complete:
                    held_keys = [k for g in pat_groups.values() for k in g.values()]
                    carry.hold(
                        converter_idx,
                        prefix + tgt_patterns[0],
                        {k: result.pop(k) for k in held_keys},
                    )
                    LOG.info(
                        "Deferring fuse for '%s%s': %s; carrying %d per-expert "
                        "tensors to the shard that completes the group",
                        prefix,
                        tgt_patterns[0],
                        skip_reason,
                        len(held_keys),
                    )
                    continue
                LOG.info(
                    "Skipping fuse for '%s%s': %s; leaving per-expert tensors "
                    "unchanged",
                    prefix,
                    tgt_patterns[0],
                    skip_reason,
                )
                continue

            # Step 1: Fuse — MergeModulelist (stack experts) per source pattern
            fused_per_pattern = {}
            original_keys_per_pattern: Dict[int, list[str]] = {}
            for pat_idx in sorted(pat_groups.keys()):
                expert_data = pat_groups[pat_idx]
                sorted_indices = sorted(expert_data.keys())
                original_keys_per_pattern[pat_idx] = [
                    expert_data[idx] for idx in sorted_indices
                ]
                fused_per_pattern[src_patterns[pat_idx]] = torch.stack(
                    [result[expert_data[idx]] for idx in sorted_indices], dim=0
                )

            # Apply remaining operations (Concatenate)
            fused_tensor = None
            has_concat = False
            concat_dim = 1  # default

            for op in converter.operations:
                if isinstance(op, MergeModulelist):
                    pass  # Already handled
                elif isinstance(op, Concatenate):
                    has_concat = True
                    concat_dim = op.dim
                    tensors_to_cat = [
                        fused_per_pattern[sp]
                        for sp in src_patterns
                        if sp in fused_per_pattern
                    ]
                    if len(tensors_to_cat) > 1:
                        fused_tensor = torch.cat(tensors_to_cat, dim=concat_dim)
                    elif tensors_to_cat:
                        fused_tensor = tensors_to_cat[0]
                    del tensors_to_cat

            if not has_concat and len(fused_per_pattern) == 1:
                fused_tensor = next(iter(fused_per_pattern.values()))

            if fused_tensor is None:
                continue
            del fused_per_pattern

            for original_keys in original_keys_per_pattern.values():
                for key in original_keys:
                    result.pop(key)
                    processed_keys.add(key)

            # Step 2: Build the fused key name and merge LoRA
            fused_key = prefix + tgt_patterns[0]

            fused_tensor, was_merged = _merge_tensor_with_lora(
                fused_tensor,
                fused_key,
                lora_state,
                scale,
                lora_config_dict,
                device,
                simulate_nf4=simulate_nf4,
                simulate_nf4_experts=simulate_nf4_experts,
                nf4_blocksize=nf4_blocksize,
                nf4_double_quant=nf4_double_quant,
                nf4_backend=nf4_backend,
                nf4_skips=nf4_skips,
                nf4_dtype=nf4_dtype,
                nf4_modules=nf4_modules,
                use_dora=use_dora,
                weight_renamings=weight_renamings,
                layer_type_map=layer_type_map,
                param_wrapper_map=param_wrapper_map,
                canonical_fp32=canonical_fp32,
            )
            merged_count += int(was_merged)

            # Step 3: Save in fused format (runtime format) so that the merged
            # model can be loaded directly without needing WeightConverter
            # fusion during from_pretrained (which can OOM for large MoE models).
            result[fused_key] = fused_tensor.detach().cpu()
            processed_keys.add(fused_key)
            del fused_tensor

    return result, merged_count, processed_keys


def _overlay_base_config(base_dir: Path, config_source: str, overlay: Path) -> Path:
    """``overlay`` holding symlinks to every file of ``base_dir`` plus ``config_source``'s
    config.json, so every config.json reader sees the supplied config."""
    from huggingface_hub import hf_hub_download

    source = Path(config_source)
    if source.is_dir():
        config = source / "config.json"
    elif source.is_file():
        config = source
    else:
        config = Path(hf_hub_download(config_source, "config.json"))
    for entry in base_dir.iterdir():
        (overlay / entry.name).symlink_to(entry.resolve())
    shutil.copy2(config, overlay / "config.json")
    LOG.info(f"Merging with config.json from base_model_config ({config_source})")
    return overlay


# IEEE fp32: a tf32 config would otherwise round the deltas differently from training
@_ieee_matmul()
def merge_lora_sharded_efficient(
    base_model_path: Union[str, Path],
    lora_adapter_path: Union[str, Path],
    output_path: Union[str, Path],
    device: str = "cpu",
    safe_tensors: bool = True,
    simulate_nf4: bool = False,
    simulate_nf4_experts: bool = False,
    nf4_blocksize: Optional[int] = None,
    nf4_double_quant: bool = True,
    nf4_backend: str = "bitsandbytes",
    nf4_skips: Optional[set[str]] = None,
    nf4_dtype: Optional[torch.dtype] = None,
    bnb_skip_modules: Optional[list[str]] = None,
    staged_nf4: bool = False,
    trust_remote_code: bool = False,
    dequant: bool = False,
    override_quantizer: bool = False,
    revision: Optional[str] = None,
    shard_sink: Optional[Callable[[dict[str, torch.Tensor], Path, dict], None]] = None,
    merge_compile: bool = False,
    merge_compile_precision: str = "strict",
    base_model_config: Optional[str] = None,
    lora_merge_aware: Optional[str] = None,
    merge_report: Optional[dict] = None,
    shard_filter: Optional[Callable[[Path], bool]] = None,
    on_shard_merged: Optional[Callable[[Path], None]] = None,
    lora_weights: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """
    Memory-efficient LoRA merging that processes shards individually
    without loading the full model into memory.

    base_model_config: local dir, ``config.json`` path or hub repo supplying the config when
        the base ships none (e.g. Mistral-native checkpoints).

    dequant: if True, dequantize every quantized weight and write a bf16 checkpoint (strips
        quantization_config). Default False = FORMAT-PRESERVING: LoRA-targeted quantized weights are
        dequantized, the delta folded, then re-quantized back to the SAME format (fp8 stays fp8,
        nvfp4 stays nvfp4), so a large quantized base does not double in size.
    override_quantizer: proceed despite a quantizer-identity mismatch on a merge-aware
        adapter (encoder version drift); see ``_resolve_nvfp4_scale_mode``.

    Args:
        merge_compile: Compile strict FP32 merge arithmetic for merge-aware NVFP4
            expert chunks. Other merge paths remain eager.
        merge_compile_precision: "strict" validates compiled chunks against PEFT;
            "relaxed" uses compiler defaults without numerical equivalence checks.
        shard_sink: Optional writer receiving each merged CPU shard, its destination,
            and safetensors metadata. Replaces the default shard write.
        merge_report: Optional dict filled with ``merged`` (LoRA targets applied),
            ``expert_groups`` (per-expert NVFP4 groups merged, or None without the
            expert writer) and ``expert_lora_dropped``.
        shard_filter: Merge only the base shards it accepts. Shards that share a
            layer must be merged by the same call; an empty result is not an error.
        on_shard_merged: Called with each base shard once its output was emitted.
        lora_weights: Already loaded adapter tensors, shared read-only.
        nf4_backend: NF4 implementation used for the training base.
        nf4_skips: Resolved module exclusions from ``nf4_skip_modules``. When provided,
            weights are selected the way the staged loader selected them (Linear
            weights and fused experts outside the exclusions); when None on
            bitsandbytes, transformers' own Linear4bit selection is reproduced.
        nf4_dtype: Training weight dtype used before quantization.
        bnb_skip_modules: ``llm_int8_skip_modules`` the bitsandbytes training load used;
            None means transformers' default skips.
        staged_nf4: Training used CPU-staged NF4, which has no legacy merge fallback.
        simulate_nf4: Apply NF4 roundtrip to eligible base weight tensors (for QLoRA)
        simulate_nf4_experts: Apply NF4 roundtrip only to MoE expert tensors
            (for quantize_moe_experts). Expert tensors are identified by having
            "expert" in the key name and ndim >= 3.
        trust_remote_code: Whether to trust remote code when loading model
            config for layer-type introspection. Defaults to False for safety.
        lora_merge_aware: The ``lora_merge_aware`` mode the adapter was trained with;
            its merged half-precision weights are then exactly what training optimized,
            so their rounding is reported without a warning.
    """
    base_model_path = Path(base_model_path)
    lora_adapter_path = Path(lora_adapter_path)
    output_path = Path(output_path)

    config_file = lora_adapter_path / "adapter_config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"LoRA config not found: {config_file}")

    lora_config_dict = LoraConfig.from_json_file(str(config_file))
    if not lora_config_dict.get("r") or lora_config_dict["r"] <= 0:
        raise ValueError("LoRA config 'r' must be > 0")

    if dequant and lora_config_dict.get("nvfp4_merge_aware"):
        raise ValueError(
            "--dequant on a merge-aware adapter: the bf16 dequant merge writes "
            "the raw un-snapped effective weight, which is NOT the function "
            "training optimized (it can score worse than the base model). Merge "
            "without --dequant; the format-preserving NVFP4 merge is lossless "
            "for merge-aware adapters."
        )

    nvfp4_scale_mode = _resolve_nvfp4_scale_mode(lora_config_dict, override_quantizer)

    if "/" in str(base_model_path) and not base_model_path.exists():
        base_model_path = Path(
            snapshot_download(str(base_model_path), revision=revision)
        )
    config_overlay = None
    if base_model_config and not (base_model_path / "config.json").exists():
        config_overlay = tempfile.TemporaryDirectory(prefix="merge-base-")
        base_model_path = _overlay_base_config(
            base_model_path, base_model_config, Path(config_overlay.name)
        )

    bnb_4bit_base = _detect_bnb_4bit_base(base_model_path)
    bnb_split_components: Dict[str, torch.Tensor] = {}
    if bnb_4bit_base:
        if not dequant:
            LOG.warning(
                "bitsandbytes 4-bit base: the merge always writes a dequantized bf16 checkpoint "
                "(the packed 4-bit format cannot be preserved through the fold)."
            )
            dequant = True
        # the checkpoint already holds the quantized values training saw
        simulate_nf4 = False
        simulate_nf4_experts = False

    meta_model = _build_meta_model(base_model_path, trust_remote_code=trust_remote_code)

    # Check for weight conversion requirements (transformers v5)
    weight_renamings, weight_converters = _get_conversion_info(
        base_model_path, trust_remote_code=trust_remote_code, meta_model=meta_model
    )
    if weight_renamings:
        LOG.debug(f"Found {len(weight_renamings)} weight renamings for this model type")
    expected_num_experts = None
    if weight_converters:
        LOG.debug(
            f"Found {len(weight_converters)} weight converters (fuse/unfuse) for this model type. "
            f"Will fuse→merge→unfuse within each shard."
        )
        expected_num_experts = _get_expected_num_experts(base_model_path)
    fused_expert_carry = _FusedExpertCarry() if weight_converters else None

    if nvfp4_scale_mode == "fresh":
        LOG.info(
            "merge-aware adapter detected: expert weights re-quantize with fresh "
            "scales (bitwise the grid training fake-quantized against)"
        )

    use_dora = bool(lora_config_dict.get("use_dora", False))

    # Build layer type map via meta-device model introspection
    layer_type_map = _build_layer_type_map(
        base_model_path, trust_remote_code=trust_remote_code, meta_model=meta_model
    )
    if nf4_backend == "torchao" and simulate_nf4 and not layer_type_map:
        raise ValueError(
            "torchao NF4 merge requires model introspection to identify quantized Linear weights"
        )
    nf4_modules = None
    if simulate_nf4 and nf4_backend == "bitsandbytes" and nf4_skips is None:
        nf4_modules = _bnb_quantized_modules(
            base_model_path, bnb_skip_modules, trust_remote_code
        )
        if nf4_modules is None:
            LOG.warning(
                "Could not build the model to find its bitsandbytes-quantized "
                "modules; NF4-simulating every >=2-D tensor instead"
            )
    unsupported_methods = []

    # Check for AdaLoRA (Adaptive LoRA)
    if lora_config_dict.get("use_adalora", False):
        unsupported_methods.append("AdaLoRA (Adaptive LoRA)")

    # Check for VeRA (Vector-based Random Matrix Adaptation)
    if lora_config_dict.get("use_vera", False):
        unsupported_methods.append("VeRA (Vector-based Random Matrix Adaptation)")

    # Check for other advanced LoRA variants by task_type
    task_type = lora_config_dict.get("task_type", "")
    if task_type and task_type not in [
        "CAUSAL_LM",
        "SEQ_2_SEQ_LM",
        "TOKEN_CLS",
        "SEQ_CLS",
        "QUESTION_ANS",
    ]:
        unsupported_methods.append(f"Task type: {task_type}")

    # PEFT writes peft_type=ADALORA and target_r for AdaLoRA; rank_pattern/alpha_pattern alone are plain LoRA.
    if (
        lora_config_dict.get("peft_type") == "ADALORA"
        or lora_config_dict.get("target_r") is not None
    ):
        unsupported_methods.append("AdaLoRA (rank adaptation detected)")

    # Check for advanced initialization methods
    init_lora_weights = lora_config_dict.get("init_lora_weights", "")
    if init_lora_weights and init_lora_weights not in [
        "gaussian",
        "loftq",
        True,
        False,
    ]:
        unsupported_methods.append(f"Advanced initialization: {init_lora_weights}")

    if unsupported_methods:
        methods_str = ", ".join(unsupported_methods)
        recovery = (
            "Staged NF4 training has no legacy merge path, so this adapter cannot be merged."
            if staged_nf4
            else "Please use the legacy merge method for advanced LoRA variants."
        )
        raise NotImplementedError(
            f"Memory-efficient LoRA merge only supports standard LoRA. "
            f"Detected unsupported methods: {methods_str}. {recovery}"
        )

    use_rslora = bool(lora_config_dict.get("use_rslora", False))
    if use_rslora:
        scale = float(lora_config_dict["lora_alpha"]) / math.sqrt(
            float(lora_config_dict["r"])
        )
    else:
        scale = float(lora_config_dict["lora_alpha"]) / float(lora_config_dict["r"])

    LOG.debug(f"LoRA scale factor: {scale} (rslora={use_rslora})")

    if simulate_nf4:
        LOG.info(
            "NF4 simulation enabled: base weights will undergo quantize→dequantize "
            "roundtrip before LoRA merge to match QLoRA training dynamics"
        )

    lora_file = lora_adapter_path / "adapter_model.safetensors"
    if not lora_file.exists():
        lora_file = lora_adapter_path / "adapter_model.bin"
        if not lora_file.exists():
            raise FileNotFoundError(
                f"LoRA adapter weights not found in {lora_adapter_path}"
            )

    LOG.debug(f"Loading LoRA weights from {lora_file}")

    if lora_weights is not None:
        lora_state = lora_weights
    elif lora_file.suffix == ".safetensors":
        lora_state = safetensors.torch.load_file(lora_file)
    else:
        lora_state = torch.load(lora_file, map_location="cpu", weights_only=True)  # nosec B614
    LOG.debug("Keeping LoRA weights on CPU; will move per-tensor during merge")
    param_wrapper_map = build_param_wrapper_map(
        meta_model, lora_config_dict, lora_state
    )
    if param_wrapper_map is not None:
        param_wrapper_map = _MemoizedParamWrapperMap(param_wrapper_map)

    model_shards = get_model_shards(base_model_path)
    if not model_shards:
        raise FileNotFoundError(f"No model shards found in {base_model_path}")
    foreign_scales = _cross_shard_scales(base_model_path)
    if shard_filter is not None:
        model_shards = [shard for shard in model_shards if shard_filter(shard)]

    token_row_merges = _plan_trainable_token_merges(
        lora_state,
        lora_config_dict,
        model_shards,
        weight_renamings,
        meta_model,
        tie_word_embeddings=bool(
            json.loads((base_model_path / "config.json").read_text()).get(
                "tie_word_embeddings", False
            )
        )
        if (base_model_path / "config.json").exists()
        else False,
    )
    for key in token_row_merges:
        module = key.removesuffix(".weight")
        module_names = [module, *_renamed_key_candidates(module, weight_renamings)]
        if any(
            _find_full_override(lora_state, name + ".weight") is not None
            for name in module_names
        ):
            raise ValueError(
                f"Trainable token rows conflict with a full-weight override for {key}"
            )
        if any(
            adapter_key.startswith(f"base_model.model.{name}.lora_")
            for name in module_names
            for adapter_key in lora_state
        ):
            raise ValueError(
                f"Trainable token rows conflict with LoRA weights for {key}"
            )
    del meta_model

    if bnb_4bit_base:
        bnb_split_components = _load_split_bnb_4bit_components(model_shards)

    LOG.debug(f"Found {len(model_shards)} model shards in {base_model_path}")
    os.makedirs(output_path, exist_ok=True)
    copy_non_model_files(base_model_path, output_path, model_shards)

    expert_writer = None
    expert_lora_dropped = False
    if _detect_per_expert_unfused_mismatch(model_shards, lora_state):
        try:
            import torchao  # noqa: F401

            has_torchao = True
        except ImportError:
            has_torchao = False
        if not has_torchao or not _per_expert_weights_are_packed(model_shards):
            expert_lora_dropped = True
            LOG.warning(
                "MERGE INCOMPLETE: the adapter has a FUSED expert LoRA (experts.gate_up_proj/down_proj) "
                "but this base stores experts PER-EXPERT and unfused (experts.<i>.gate_proj.weight ...) "
                "in a layout the nvfp4 expert-merge writer cannot handle (%s), so the EXPERT LoRA is "
                "being DROPPED (non-expert LoRA still merges). Use merge_method: legacy (loads the "
                "full model so PEFT fuses the experts itself).",
                "torchao is not installed"
                if not has_torchao
                else "expert weights are not packed uint8 NVFP4",
            )
        else:
            n_experts = expected_num_experts or _get_expected_num_experts(
                base_model_path
            )
            if n_experts is None:
                raise RuntimeError(
                    "The adapter has a fused expert LoRA over a per-expert unfused base, but "
                    "config.json exposes no expert count (num_experts/num_local_experts/"
                    "n_routed_experts), so the expert-merge writer cannot validate layer "
                    "completeness across shards. Add the expert count to config.json or use "
                    "merge_method: legacy."
                )
            expert_writer = _Nvfp4ExpertMergeWriter(
                lora_state,
                lora_config_dict,
                n_experts,
                device,
                dequant=dequant,
                scale_mode=nvfp4_scale_mode,
                param_wrapper_map=param_wrapper_map,
                weight_renamings=weight_renamings,
                merge_compile=merge_compile,
                merge_compile_precision=merge_compile_precision,
            )
            LOG.info(
                "Adapter has a FUSED expert LoRA over a PER-EXPERT unfused NVFP4 base: using "
                "the expert-merge writer (dequant -> fuse -> fold delta -> unfuse -> requant)."
            )

    if merge_compile and expert_writer is None:
        LOG.warning(
            "merge_compile found no per-expert NVFP4 writer; using eager merging"
        )

    merged_count = 0
    total_tensors = 0
    block_fp8_dequantized = False
    left_quantized = False
    resized_vocab = None
    # Track weight_map for index regeneration: {tensor_key: shard_filename}
    weight_map: Dict[str, str] = {}
    # Accumulate real byte size and parameter count for the index metadata.
    total_size_bytes = 0
    total_parameters = 0

    retention = MergeRetention()
    write_queue = _ShardWriteQueue()
    try:
        for shard_path, shard_tensors, metadata in tqdm(
            _prefetched_shards(model_shards),
            total=len(model_shards),
            desc="Merging shards",
        ):
            merged_tensors = {}
            total_tensors += len(shard_tensors)

            from axolotl.cli.utils.native_nvfp4_merge import (
                has_native_nvfp4_weights,
                merge_native_nvfp4_shard,
            )

            native_present = has_native_nvfp4_weights(metadata)
            native_processed: set[str] = set()

            def merge_native_dense(weight, key, processed=native_processed):
                result, did_merge = _merge_tensor_with_lora(
                    weight,
                    key,
                    lora_state,
                    scale,
                    lora_config_dict,
                    device,
                    use_dora=use_dora,
                    weight_renamings=weight_renamings,
                    layer_type_map=layer_type_map,
                    param_wrapper_map=param_wrapper_map,
                    canonical_fp32=bool(lora_config_dict.get("nvfp4_merge_aware")),
                )
                if did_merge:
                    processed.add(key)
                return result, did_merge

            shard_tensors, metadata, native_merged = merge_native_nvfp4_shard(
                shard_tensors,
                metadata,
                merge_native_dense,
                dequant=dequant,
                quantization_device=device,
                merge_aware_metadata=lora_config_dict.get("nvfp4_merge_aware"),
            )
            merged_count += native_merged
            left_quantized = left_quantized or has_native_nvfp4_weights(metadata)
            block_fp8_dequantized = block_fp8_dequantized or (
                native_present and dequant and not has_native_nvfp4_weights(metadata)
            )

            # Per-expert unfused NVFP4 experts with a fused adapter: the writer claims those tensors
            # (buffered across shard boundaries) and emits the merged per-expert keys itself, so the
            # dequant/fuse/per-tensor passes below never see them.
            if expert_writer is not None:
                shard_tensors, expert_emitted, expert_merged = expert_writer.consume(
                    shard_tensors
                )
                merged_tensors.update(expert_emitted)
                merged_count += expert_merged
                del expert_emitted

            # Step 0: dequantize quantized weights so the LoRA delta folds into the TRUE weight (a raw read
            # misses the block scale). Default (dequant=False) touches only LoRA-targeted weights and plans
            # to re-quantize them back to their original format after the fold; dequant=True dequants all.
            shard_tensors, _shard_deq, _shard_left, requant_plan = (
                _dequantize_quantized_shard(
                    shard_tensors,
                    device,
                    lora_state=lora_state,
                    weight_renamings=weight_renamings,
                    dequant_all=dequant,
                    param_wrapper_map=param_wrapper_map,
                    bnb_extra=bnb_split_components,
                    foreign_scales=foreign_scales,
                )
            )
            if dequant:
                # their weights are bf16 now, wherever the weight's shard is
                for key in foreign_scales:
                    shard_tensors.pop(key, None)
            block_fp8_dequantized = block_fp8_dequantized or _shard_deq
            left_quantized = left_quantized or _shard_left

            # Step 1: Handle fused weight conversions (MoE experts) if applicable
            fused_keys: set = set()
            if weight_converters:
                shard_tensors, fused_merged, fused_keys = _fuse_and_unfuse_with_merge(
                    shard_tensors,
                    weight_converters,
                    lora_state,
                    scale,
                    lora_config_dict,
                    device,
                    simulate_nf4=simulate_nf4,
                    simulate_nf4_experts=simulate_nf4_experts,
                    nf4_blocksize=nf4_blocksize,
                    nf4_double_quant=nf4_double_quant,
                    nf4_backend=nf4_backend,
                    nf4_skips=nf4_skips,
                    nf4_dtype=nf4_dtype,
                    nf4_modules=nf4_modules,
                    use_dora=use_dora,
                    weight_renamings=weight_renamings,
                    layer_type_map=layer_type_map,
                    param_wrapper_map=param_wrapper_map,
                    expected_num_experts=expected_num_experts,
                    carry=fused_expert_carry,
                    canonical_fp32=bool(lora_config_dict.get("nvfp4_merge_aware")),
                    inplace=True,
                )
                merged_count += fused_merged

            # Step 2: Merge remaining (non-fused) tensors with LoRA
            # Skip keys already processed by fuse/unfuse to avoid double NF4 roundtrip
            tensor = merged_tensor = None
            for key in list(shard_tensors):
                tensor = shard_tensors.pop(key)
                if key in fused_keys or key in native_processed:
                    merged_tensors[key] = tensor.detach().cpu()
                    continue
                # Full-weight override (modules_to_save / resized embed_tokens+lm_head): replace, don't
                # fold LoRA. Track a vocab resize so the merged config.json stays consistent.
                override = _find_full_override(lora_state, key)
                if override is not None:
                    merged_tensors[key] = override.to(tensor.dtype).detach().cpu()
                    merged_count += 1
                    # a resized vocab shows up as a row-count change on embed_tokens AND/OR lm_head
                    # (they may be untied); catch either so the merged config.json stays consistent.
                    if (
                        key.endswith(("embed_tokens.weight", "lm_head.weight"))
                        and override.shape[0] != tensor.shape[0]
                    ):
                        resized_vocab = int(override.shape[0])
                    continue
                if key in token_row_merges:
                    merged_tensor = tensor.clone()
                    for values, indices, _ in token_row_merges[key]:
                        replacement = values.to(
                            device=merged_tensor.device, dtype=merged_tensor.dtype
                        )
                        if not torch.isfinite(replacement).all():
                            raise ValueError(
                                f"Trainable token payload becomes non-finite in {key} dtype"
                            )
                        merged_tensor.index_copy_(
                            0,
                            torch.tensor(indices, device=merged_tensor.device),
                            replacement,
                        )
                        merged_count += 1
                    merged_tensors[key] = merged_tensor.detach().cpu()
                    continue
                merged_tensor, was_merged = _merge_tensor_with_lora(
                    tensor,
                    key,
                    lora_state,
                    scale,
                    lora_config_dict,
                    device,
                    simulate_nf4=simulate_nf4,
                    simulate_nf4_experts=simulate_nf4_experts,
                    nf4_blocksize=nf4_blocksize,
                    nf4_double_quant=nf4_double_quant,
                    nf4_backend=nf4_backend,
                    nf4_skips=nf4_skips,
                    nf4_dtype=nf4_dtype,
                    nf4_modules=nf4_modules,
                    use_dora=use_dora,
                    weight_renamings=weight_renamings,
                    layer_type_map=layer_type_map,
                    param_wrapper_map=param_wrapper_map,
                    canonical_fp32=bool(lora_config_dict.get("nvfp4_merge_aware")),
                    # re-quantized weights are no longer served in the merge dtype
                    retention=None if key in requant_plan else retention,
                )
                merged_tensors[key] = merged_tensor
                if was_merged:
                    merged_count += 1
            del tensor, merged_tensor

            # Step 3 (format-preserving): re-quantize each merged weight back to its original format
            # (fresh block scales) so the output dtype matches the input (fp8 -> fp8, nvfp4 -> nvfp4).
            for key, (fmt, scales) in requant_plan.items():
                if key not in merged_tensors:
                    continue
                try:
                    requant = _requant_by_format(
                        fmt,
                        merged_tensors[key],
                        scales,
                        device,
                        nvfp4_scale_mode=nvfp4_scale_mode,
                    )
                except (
                    Exception
                ) as ex:  # torchao missing etc. -> keep the bf16 merge for this weight
                    LOG.warning("%s re-quant skipped for %s: %s", fmt, key, ex)
                    left_quantized = True
                    continue
                merged_tensors[key] = requant.pop("")
                for suf, t in requant.items():
                    merged_tensors[key + suf] = t

            output_shard_path = output_path / shard_path.name
            merged_tensors = {k: v.detach().cpu() for k, v in merged_tensors.items()}

            if not merged_tensors:
                # safetensors writes an invalid header for an empty tensor dict
                LOG.info(
                    "%s holds only expert tensors carried to a later shard; writing no file",
                    shard_path.name,
                )
                del merged_tensors, shard_tensors
                gc.collect()
                if on_shard_merged is not None:
                    on_shard_merged(shard_path)
                continue

            if shard_sink is not None:
                shard_sink(merged_tensors, output_shard_path, metadata)
            else:
                if safe_tensors and not str(output_shard_path).endswith(".safetensors"):
                    output_shard_path = output_path / (shard_path.stem + ".safetensors")
                write_queue.submit(
                    merged_tensors,
                    output_shard_path,
                    metadata,
                    safe_tensors or shard_path.suffix == ".safetensors",
                )

            for tensor_key, tensor in merged_tensors.items():
                weight_map[tensor_key] = output_shard_path.name
                total_parameters += tensor.numel()
                total_size_bytes += tensor.numel() * tensor.element_size()

            del tensor, merged_tensors, shard_tensors
            if device != "cpu":
                clear_device_cache()
            gc.collect()
            if on_shard_merged is not None:
                on_shard_merged(shard_path)
    except BaseException:
        try:
            write_queue.close()
        except Exception:  # pylint: disable=broad-exception-caught
            LOG.warning("Background shard write also failed", exc_info=True)
        raise
    write_queue.close()

    if fused_expert_carry is not None:
        fused_expert_carry.assert_drained()

    if expert_writer is not None:
        expert_writer.assert_drained()
        if expert_writer.merged_groups == 0:
            LOG.warning(
                "MERGE INCOMPLETE: the expert-merge writer matched no fused expert LoRA to any "
                "per-expert layer group (unrecognized checkpoint naming or shape mismatch); the "
                "expert LoRA was NOT merged."
            )

    # Regenerate weight-map index if the model was sharded
    if len(model_shards) > 1 and weight_map:
        import json as _json

        # keep the name config.json's transformers_weights points at
        index_name = _transformers_weights_index(base_model_path) or (
            "model.safetensors.index.json"
            if safe_tensors
            else "pytorch_model.bin.index.json"
        )
        index = {
            "metadata": {
                "total_parameters": total_parameters,
                "total_size": total_size_bytes,
            },
            "weight_map": weight_map,
        }
        with open(output_path / index_name, "w") as f:
            _json.dump(index, f, indent=2)
        LOG.debug(f"Wrote weight-map index: {index_name}")

    # Only the --dequant merge emits a bf16 checkpoint; the format-preserving default keeps the
    # quantized dtypes (and their quantization_config) intact.
    if dequant and block_fp8_dequantized and not left_quantized:
        _strip_quantization_config(output_path)
    elif block_fp8_dequantized and left_quantized:
        LOG.warning(
            "Merged some quantized weights to bf16 but others were left quantized (unsupported "
            "format); keeping quantization_config so the checkpoint still loads its quantized tensors."
        )
    if resized_vocab is not None:
        _update_config_vocab_size(output_path, resized_vocab)

    if merge_report is not None:
        merge_report.update(
            merged=merged_count,
            expert_groups=None
            if expert_writer is None
            else expert_writer.merged_groups,
            expert_lora_dropped=expert_lora_dropped,
        )
    if merged_count == 0:
        if shard_filter is not None:
            return
        if shard_sink is not None:
            raise ValueError("No LoRA weights matched the base model")
        LOG.warning(
            "No LoRA weights were matched to base model tensors. "
            "This may indicate a key name mismatch between the checkpoint format "
            "and the LoRA adapter. Consider using merge_method: legacy."
        )
    LOG.info(f"Applied LoRA to {merged_count}/{total_tensors} tensors")
    log_merge_retention(
        retention,
        "merge-lora"
        + (
            f" of a lora_merge_aware: {lora_merge_aware} adapter, whose training "
            "optimized these merged weights"
            if lora_merge_aware
            else ""
        ),
        "Serve the base model with the adapter unmerged, or retrain with "
        "lora_merge_aware: bf16 so training optimizes the merged weights.",
        warn=not lora_merge_aware,
    )
