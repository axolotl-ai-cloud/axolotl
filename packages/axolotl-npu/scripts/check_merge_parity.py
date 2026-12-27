#!/usr/bin/env python3
"""Read-only diagnostic: compare merged checkpoint against runtime LoRA.

Loads the runtime LoRA model through the official ``axolotl`` config/loader
path and the merged checkpoint through the same loader path without an adapter.
It compares fixed-prompt logits (top-1 agreement, mean/max absolute diff) and
checks that the merged embedding weight equals the base weight plus the PEFT
embedding LoRA delta. Prints one JSON object and exits non-zero when the
comparison is outside the configured tolerance.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if os.environ.get("AXOLOTL_NPU_ALLOW_SOURCE_SHADOW") == "1":
    _PACKAGE_SRC = Path(__file__).resolve().parents[1] / "src"
    if _PACKAGE_SRC.is_dir() and str(_PACKAGE_SRC) not in sys.path:
        sys.path.insert(0, str(_PACKAGE_SRC))

DEFAULT_PROMPT = "The capital of France is"
DEFAULT_MIN_TOP1_AGREEMENT = 0.99
DEFAULT_MAX_MEAN_ABS_DIFF = 0.05
DEFAULT_MAX_ABS_DIFF = 0.5
DEFAULT_MAX_EMBEDDING_DIFF = 0.05


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare merged NPU checkpoint logits/embedding against runtime LoRA."
    )
    parser.add_argument("--config", required=True, help="Axolotl config YAML path.")
    parser.add_argument(
        "--base-model", required=True, help="Base model path or repo id."
    )
    parser.add_argument(
        "--lora-model-dir", required=True, help="LoRA adapter directory."
    )
    parser.add_argument(
        "--merged-model-dir",
        required=True,
        help="Merged model directory produced by axolotl merge-lora.",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--min-top1-agreement",
        type=float,
        default=DEFAULT_MIN_TOP1_AGREEMENT,
    )
    parser.add_argument(
        "--max-mean-abs-diff", type=float, default=DEFAULT_MAX_MEAN_ABS_DIFF
    )
    parser.add_argument("--max-abs-diff", type=float, default=DEFAULT_MAX_ABS_DIFF)
    parser.add_argument(
        "--max-embedding-diff", type=float, default=DEFAULT_MAX_EMBEDDING_DIFF
    )
    return parser.parse_args(argv)


def parity_metrics(runtime_logits: Any, merged_logits: Any) -> dict[str, Any]:
    import torch

    a = runtime_logits.detach().to(torch.float32).cpu()
    b = merged_logits.detach().to(torch.float32).cpu()
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError(
            f"logit shape mismatch: runtime={tuple(a.shape)} merged={tuple(b.shape)}"
        )
    diff = (a - b).abs()
    top1_a = a.argmax(dim=-1)
    top1_b = b.argmax(dim=-1)
    agreement = float((top1_a == top1_b).to(torch.float32).mean().item())
    return {
        "top1_agreement": agreement,
        "mean_abs_diff": float(diff.mean().item()),
        "max_abs_diff": float(diff.max().item()),
        "runtime_logits_shape": list(a.shape),
    }


def _resolve_base_path(base_model: str | Path) -> Path:
    path = Path(base_model)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(base_model)))


def _load_weight_by_key(model_dir: Path, key: str) -> Any:
    from safetensors import safe_open

    index_files = sorted(model_dir.glob("*.safetensors.index.json"))
    if index_files:
        weight_map = json.loads(index_files[0].read_text(encoding="utf-8")).get(
            "weight_map", {}
        )
        shard = weight_map.get(key)
        if shard is None:
            raise KeyError(f"{key} not found in {index_files[0]}")
        with safe_open(model_dir / shard, framework="pt") as handle:
            return handle.get_tensor(key)
    shard_files = sorted(model_dir.glob("*.safetensors"))
    for shard in shard_files:
        with safe_open(shard, framework="pt") as handle:
            if key in handle.keys():
                return handle.get_tensor(key)
    raise KeyError(f"{key} not found under {model_dir}")


def _fallback_embedding_delta(
    lora_a: Any,
    lora_b: Any,
    key: str,
    adapter_config: dict[str, Any],
) -> Any:
    import torch

    if bool(adapter_config.get("use_dora", False)):
        raise NotImplementedError(
            "embedding LoRA merge with use_dora is not supported on Ascend NPU; "
            "use a standard LoRA adapter or merge_method: legacy"
        )
    rank = int(lora_a.shape[0])
    if rank <= 0 or int(lora_b.shape[-1]) != rank:
        raise ValueError(
            f"Invalid embedding LoRA shapes for {key}: "
            f"lora_embedding_A={tuple(lora_a.shape)}, "
            f"lora_embedding_B={tuple(lora_b.shape)}"
        )
    alpha = None
    alpha_pattern = adapter_config.get("alpha_pattern") or {}
    if isinstance(alpha_pattern, dict) and alpha_pattern:
        module_path = key[:-7] if key.endswith(".weight") else key
        try:
            from peft.utils.other import get_pattern_key

            matched = get_pattern_key(list(alpha_pattern), module_path)
        except Exception:
            matched = None
        if matched in alpha_pattern:
            alpha = alpha_pattern[matched]
        else:
            for pattern, value in alpha_pattern.items():
                if module_path == pattern or module_path.endswith(f".{pattern}"):
                    alpha = value
                    break
    if alpha is None:
        alpha = adapter_config.get("lora_alpha", adapter_config.get("r", 1))
    if bool(adapter_config.get("use_rslora", False)):
        scale = float(alpha) / math.sqrt(rank)
    else:
        scale = float(alpha) / float(rank)
    a = lora_a.to(torch.float32)
    b = lora_b.to(torch.float32)
    return (b @ a).transpose(0, 1) * scale


def _embedding_delta_for_parity(
    lora_a: Any,
    lora_b: Any,
    key: str,
    adapter_config: dict[str, Any],
) -> Any:
    embedding_lora_delta: Any = None
    try:
        from axolotl_npu.merge import (
            embedding_lora_delta as merge_embedding_lora_delta,
        )
    except Exception:
        pass
    else:
        embedding_lora_delta = merge_embedding_lora_delta
    if callable(embedding_lora_delta):
        return embedding_lora_delta(lora_a, lora_b, key, adapter_config, "cpu")
    return _fallback_embedding_delta(lora_a, lora_b, key, adapter_config)


def embedding_weight_metrics(
    base_model_path: Path,
    lora_model_dir: Path,
    merged_model_dir: Path,
) -> dict[str, Any]:
    import torch

    adapter_config = json.loads(
        (lora_model_dir / "adapter_config.json").read_text(encoding="utf-8")
    )
    raw_keys: set[str] = set()
    adapter_tensors: dict[str, Any] = {}
    adapter_file = lora_model_dir / "adapter_model.safetensors"
    if adapter_file.exists():
        from safetensors import safe_open

        with safe_open(adapter_file, framework="pt") as handle:
            raw_keys = set(handle.keys())
            for key in raw_keys:
                if "lora_embedding_" in key:
                    adapter_tensors[key] = handle.get_tensor(key)
    else:
        state = torch.load(
            lora_model_dir / "adapter_model.bin",
            map_location="cpu",
            weights_only=True,
        )
        raw_keys = set(state)
        adapter_tensors = {
            key: value for key, value in state.items() if "lora_embedding_" in key
        }

    embedding_lora_expected = any("lora_embedding_" in key for key in raw_keys)
    if not embedding_lora_expected:
        return {
            "embedding_lora_expected": False,
            "embedding_lora_modules": [],
            "embedding_weight_applied": None,
            "embedding_weight_max_abs_diff": 0.0,
        }

    a_modules = {
        key[: -len(".lora_embedding_A")]
        for key in adapter_tensors
        if key.endswith(".lora_embedding_A")
    }
    b_modules = {
        key[: -len(".lora_embedding_B")]
        for key in adapter_tensors
        if key.endswith(".lora_embedding_B")
    }
    embedding_modules = sorted(a_modules | b_modules)

    diffs: list[float] = []
    applied = True
    for module in embedding_modules:
        clean_module = module.removeprefix("base_model.model.")
        base_key = f"{clean_module}.weight"
        a_key = f"{module}.lora_embedding_A"
        b_key = f"{module}.lora_embedding_B"
        lora_a = adapter_tensors.get(a_key)
        lora_b = adapter_tensors.get(b_key)
        if lora_a is None or lora_b is None:
            applied = False
            continue
        base_tensor = _load_weight_by_key(base_model_path, base_key)
        merged_weight = _load_weight_by_key(merged_model_dir, base_key).to(
            torch.float32
        )
        base_weight = base_tensor.to(torch.float32)
        delta = _embedding_delta_for_parity(
            lora_a, lora_b, base_key, adapter_config
        ).to(torch.float32)
        expected = base_weight + delta
        max_diff = float((expected - merged_weight).abs().max().item())
        if base_tensor.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            cast_expected = expected.to(base_tensor.dtype).to(torch.float32)
            max_diff = min(
                max_diff,
                float((cast_expected - merged_weight).abs().max().item()),
            )
        diffs.append(max_diff)
        base_diff = float((merged_weight - base_weight).abs().max().item())
        if base_diff == 0.0 and max_diff > 0.0:
            applied = False
    if not embedding_modules:
        applied = False
    return {
        "embedding_lora_expected": True,
        "embedding_lora_modules": embedding_modules,
        "embedding_weight_applied": applied,
        "embedding_weight_max_abs_diff": max(diffs) if diffs else 0.0,
    }


def run_diagnostic(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {
        "config": str(args.config),
        "base_model": args.base_model,
        "lora_model_dir": args.lora_model_dir,
        "merged_model_dir": args.merged_model_dir,
        "prompt": args.prompt,
        "plugin_active": False,
        "device": None,
        "logits_finite": None,
        "failure_reasons": [],
        "timestamp": _utc_now(),
    }
    try:
        import torch

        from axolotl.cli.config import load_cfg
        from axolotl.cli.utils import load_model_and_tokenizer

        cfg = load_cfg(
            args.config,
            inference=True,
            lora_model_dir=args.lora_model_dir,
        )
        cfg.base_model = args.base_model
        cfg.lora_model_dir = args.lora_model_dir
        from axolotl_npu import device as npu_device
        from axolotl_npu.merge import validate_merge_adapter

        plugin_active = bool(npu_device.is_npu_active())
        result["plugin_active"] = plugin_active
        if not plugin_active:
            raise RuntimeError(
                "axolotl-npu plugin is not active; run on an Ascend NPU host"
            )
        validate_merge_adapter(args.base_model, args.lora_model_dir)

        runtime_model, tokenizer, _ = load_model_and_tokenizer(cfg=cfg, inference=True)
        device = getattr(cfg, "device", None) or "cpu"
        dtype = getattr(cfg, "torch_dtype", None)
        runtime_model = runtime_model.to(device, dtype=dtype)
        runtime_model.eval()
        batch = tokenizer(args.prompt, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            runtime_logits = runtime_model(**inputs).logits

        merged_cfg = copy.deepcopy(cfg)
        merged_cfg.base_model = args.merged_model_dir
        merged_cfg.lora_model_dir = None
        merged_cfg.adapter = None
        merged_model, _, _ = load_model_and_tokenizer(cfg=merged_cfg, inference=True)
        merged_model = merged_model.to(device, dtype=dtype)
        merged_model.eval()
        with torch.no_grad():
            merged_logits = merged_model(**inputs).logits

        logits_finite = bool(
            torch.isfinite(runtime_logits).all().item()
            and torch.isfinite(merged_logits).all().item()
        )
        result["logits_finite"] = logits_finite
        result["device"] = str(getattr(runtime_logits, "device", device))
        result.update(parity_metrics(runtime_logits, merged_logits))
        result.update(
            embedding_weight_metrics(
                _resolve_base_path(args.base_model),
                Path(args.lora_model_dir),
                Path(args.merged_model_dir),
            )
        )

        checks = [
            (not logits_finite, "non_finite_logits"),
            (
                result["top1_agreement"] < args.min_top1_agreement,
                "top1_agreement_below_threshold",
            ),
            (
                result["mean_abs_diff"] > args.max_mean_abs_diff,
                "mean_abs_diff_above_threshold",
            ),
            (
                result["max_abs_diff"] > args.max_abs_diff,
                "max_abs_diff_above_threshold",
            ),
        ]
        embedding_expected = bool(result.get("embedding_lora_expected"))
        embedding_present = bool(result.get("embedding_lora_modules"))
        if embedding_expected or embedding_present:
            max_embedding_diff = result.get("embedding_weight_max_abs_diff") or 0.0
            checks.extend(
                [
                    (
                        result.get("embedding_weight_applied") is not True,
                        "embedding_lora_not_applied",
                    ),
                    (
                        max_embedding_diff > args.max_embedding_diff,
                        "embedding_weight_diff_above_threshold",
                    ),
                ]
            )
        result["failure_reasons"] = [reason for failed, reason in checks if failed]
        return result, (0 if not result["failure_reasons"] else 1)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result, 1


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result, status = run_diagnostic(args)
    print(json.dumps(result, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
