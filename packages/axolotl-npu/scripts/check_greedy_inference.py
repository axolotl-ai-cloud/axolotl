#!/usr/bin/env python3
"""Read-only diagnostic: deterministic greedy generation via the official loader path.

This script is diagnostic evidence only; it does not replace the official
``axolotl inference`` CLI. The CLI hardcodes sampling defaults
(``do_sample=True``, ``temperature=0.9``, ``top_p=0.95``) and exposes no greedy
flag. This script instead loads the config through the official
``axolotl.cli.config.load_cfg`` path (which activates the registered
``axolotl-npu`` plugin) and loads the model through the official
``axolotl.cli.utils.load_model_and_tokenizer`` loader path. It then runs a
deterministic greedy ``model.generate`` (``do_sample=False``), prints the raw
decoded output followed by a single JSON object with decoding settings,
quality metrics (token-level repeated 8-gram ratio, max 8-gram repeat count,
distinct-token ratio, garbled-character ratio), ``degenerate`` / ``garbled`` /
``quality_ok`` flags, and optional ``expected_ok``.

When ``--disable-adapter`` is requested, the model's ``disable_adapter()``
context manager is entered around generation so adapter effects are isolated
from base-model behavior.

Exit status is zero only when the plugin is active, generation succeeds with
non-empty non-garbled non-degenerate output, and (when ``--expect`` is given)
the output contains the expected substring case-insensitively.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# By default import the installed axolotl_npu package (venv site-packages) so
# the diagnostic never shadows the wheel with the repository src tree. The
# source-tree shadow is opt-in only for explicit source development runs.
if os.environ.get("AXOLOTL_NPU_ALLOW_SOURCE_SHADOW") == "1":
    _PACKAGE_SRC = Path(__file__).resolve().parents[1] / "src"
    if _PACKAGE_SRC.is_dir() and str(_PACKAGE_SRC) not in sys.path:
        sys.path.insert(0, str(_PACKAGE_SRC))

DEFAULT_PROMPT = "The capital of France is"
DEFAULT_MAX_NEW_TOKENS = 64
NGRAM_SIZE = 8
MAX_REPEATED_NGRAM_RATIO = 0.30
MAX_NGRAM_REPEAT_COUNT = 4
MAX_GARBLED_RATIO = 0.02

# Baselines measured on Qwen2.5-0.5B greedy output:
#   pretrained base: repeated 8-gram ratio ~0.03, max count 2 (passes)
#   degenerate merged/LoRA loops: ratio 0.60-0.94, max count 3-18 (fails)
# The thresholds deliberately sit between them so ordinary long-form output is
# not flagged while repeated sentence loops fail.


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _cfg_get(cfg: Any, key: str) -> Any:
    """Read a config key from dict-like or attribute-based config objects."""
    getter = getattr(cfg, "get", None)
    if callable(getter):
        try:
            value = getter(key)
        except Exception:
            value = None
        if value is not None:
            return value
    return getattr(cfg, key, None)


def _plugin_active() -> bool:
    """Return whether the axolotl-npu plugin is registered and device-active."""
    try:
        from axolotl.integrations.base import PluginManager

        plugins = PluginManager.get_instance().plugins
        registered = any(
            type(plugin).__name__ == "NpuPlugin" or name.endswith("NpuPlugin")
            for name, plugin in plugins.items()
        )
    except Exception:
        registered = False
    if not registered:
        return False
    try:
        from axolotl_npu import device as npu_device

        return bool(npu_device.is_npu_active())
    except Exception:
        return False


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load an Axolotl config through the official loader path and run a "
            "deterministic greedy generation. This is a diagnostic script, not "
            "the official `axolotl inference` CLI."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the Axolotl YAML config (loaded with inference=True).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Prompt text used for greedy generation.",
    )
    parser.add_argument(
        "--expect",
        default=None,
        help=(
            "Optional substring expected in the generated output "
            "(case-insensitive); a mismatch exits non-zero."
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help=(
            "Maximum new tokens to generate (defaults to "
            "cfg.genesis_max_new_tokens / cfg.generation_max_new_tokens or 64)."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model override (defaults to cfg.base_model).",
    )
    parser.add_argument(
        "--lora-model-dir",
        default=None,
        help=(
            "Optional LoRA adapter directory; forwarded to load_cfg as the "
            "flat `lora_model_dir` override (requires an adapter in the config)."
        ),
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Greedy decoding repetition_penalty (default 1.0; must be > 0).",
    )
    parser.add_argument(
        "--disable-adapter",
        action="store_true",
        help=(
            "Diagnostic only: enter model.disable_adapter() as a context manager "
            "around generation to isolate adapter effects from base-model "
            "behavior."
        ),
    )
    return parser.parse_args(argv)


def _resolve_max_new_tokens(args: argparse.Namespace, cfg: Any) -> int:
    if args.max_new_tokens is not None:
        value = int(args.max_new_tokens)
    else:
        value = DEFAULT_MAX_NEW_TOKENS
        for key in ("genesis_max_new_tokens", "generation_max_new_tokens"):
            candidate = _cfg_get(cfg, key)
            if candidate is None:
                continue
            try:
                candidate_int = int(candidate)
            except (TypeError, ValueError):
                continue
            if candidate_int > 0:
                value = candidate_int
                break
    if value <= 0:
        raise ValueError("--max-new-tokens must be a positive integer")
    return value


def _extract_sequences(outputs: Any) -> Any:
    sequences = getattr(outputs, "sequences", None)
    if sequences is not None:
        return sequences
    if isinstance(outputs, Mapping) and outputs.get("sequences") is not None:
        return outputs["sequences"]
    if isinstance(outputs, (tuple, list)):
        return outputs[0]
    return outputs


def _decode_outputs(
    tokenizer: Any, sequences: Any, input_ids: Any
) -> tuple[str, str, list[int]]:
    if hasattr(sequences, "ndim") and sequences.ndim > 1:
        sequence = sequences[0]
    else:
        sequence = sequences
    seq_ids = sequence.tolist() if hasattr(sequence, "tolist") else list(sequence)

    if hasattr(input_ids, "ndim") and input_ids.ndim > 1:
        prompt_ids = input_ids[0].tolist()
    elif hasattr(input_ids, "tolist"):
        prompt_ids = input_ids.tolist()
    else:
        prompt_ids = list(input_ids)

    if seq_ids[: len(prompt_ids)] == prompt_ids:
        new_ids = seq_ids[len(prompt_ids) :]
    else:
        new_ids = seq_ids

    # Keep special tokens (default skip_special_tokens=False); they do not
    # prevent a case-insensitive --expect substring check.
    output = tokenizer.decode(new_ids)
    full_output = tokenizer.decode(seq_ids)
    return output, full_output, new_ids


def generation_metrics(new_ids: Sequence[int]) -> dict[str, Any]:
    n_tokens = len(new_ids)
    if n_tokens == 0:
        return {
            "num_tokens": 0,
            "ngram_size": NGRAM_SIZE,
            "repeated_ngram_ratio": 1.0,
            "max_ngram_repeat": 0,
            "distinct_token_ratio": 0.0,  # nosec B105  # metric, not a credential
        }
    ngram_size = min(NGRAM_SIZE, n_tokens)
    ngrams = [
        tuple(new_ids[i : i + ngram_size])
        for i in range(max(0, n_tokens - ngram_size + 1))
    ]
    counts = Counter(ngrams)
    repeated = sum(max(0, count - 1) for count in counts.values())
    return {
        "num_tokens": n_tokens,
        "ngram_size": ngram_size,
        "repeated_ngram_ratio": repeated / max(1, len(ngrams)),
        "max_ngram_repeat": max(counts.values()) if counts else 0,
        "distinct_token_ratio": len(set(new_ids)) / n_tokens,
    }


def garbled_ratio(text: str) -> float:
    if not text:
        return 0.0
    bad = sum(
        1
        for char in text
        if char == "\ufffd" or (ord(char) < 32 and char not in "\n\r\t")
    )
    return bad / len(text)


def assess_generation(output: str, new_ids: Sequence[int]) -> dict[str, Any]:
    metrics = generation_metrics(new_ids)
    garbled = garbled_ratio(output) > MAX_GARBLED_RATIO
    degenerate = (
        metrics["repeated_ngram_ratio"] > MAX_REPEATED_NGRAM_RATIO
        or metrics["max_ngram_repeat"] > MAX_NGRAM_REPEAT_COUNT
    )
    return {
        "metrics": metrics,
        "garbled_ratio": garbled_ratio(output),
        "garbled": garbled,
        "degenerate": degenerate,
        "quality_ok": bool(output.strip() and not garbled and not degenerate),
    }


def run_diagnostic(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    if args.repetition_penalty <= 0:
        raise ValueError("--repetition-penalty must be positive")
    result: dict[str, Any] = {
        "config": str(args.config),
        "model": args.model,
        "device": None,
        "prompt": args.prompt,
        "output": None,
        "full_output": None,
        "expect": args.expect,
        "expected_ok": None,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "repetition_penalty": args.repetition_penalty,
        "disable_adapter": bool(args.disable_adapter),
        "adapter_disabled": False,
        "quality_ok": None,
        "degenerate": None,
        "garbled": None,
        "garbled_ratio": None,
        "metrics": None,
        "failure_reasons": [],
        "plugin_active": False,
        "adapter": None,
        "lora_model_dir": args.lora_model_dir,
        "timestamp": _utc_now(),
    }
    try:
        from axolotl.cli.config import load_cfg

        load_kwargs: dict[str, Any] = {"inference": True}
        if args.lora_model_dir:
            # Official CLI forwards --lora-model-dir as the flat
            # `lora_model_dir` override; load_lora reads cfg.lora_model_dir.
            load_kwargs["lora_model_dir"] = args.lora_model_dir
        cfg = load_cfg(args.config, **load_kwargs)
        model_name = args.model or _cfg_get(cfg, "base_model")
        result["model"] = model_name
        if args.model:
            cfg.base_model = args.model
        if args.lora_model_dir:
            # Keep the official schema field set even when a strict config
            # drops flat load_cfg overrides, and require an adapter so the
            # loader does not silently ignore the adapter directory.
            cfg.lora_model_dir = args.lora_model_dir
            adapter = _cfg_get(cfg, "adapter")
            if not adapter:
                raise ValueError(
                    "--lora-model-dir requires the config to enable an adapter "
                    "(for example `adapter: lora`); the official loader ignores "
                    "the adapter directory when `adapter` is unset"
                )
            result["adapter"] = str(adapter)
            result["lora_model_dir"] = str(args.lora_model_dir)

        plugin_active = _plugin_active()
        result["plugin_active"] = plugin_active
        if not plugin_active:
            raise RuntimeError(
                "axolotl-npu plugin is not active after load_cfg(); install the "
                "plugin and run on an Ascend NPU host"
            )

        from transformers import GenerationConfig

        from axolotl.cli.utils import load_model_and_tokenizer

        model, tokenizer, _ = load_model_and_tokenizer(cfg=cfg, inference=True)

        import torch

        device = _cfg_get(cfg, "device") or "cpu"
        dtype = _cfg_get(cfg, "torch_dtype")
        model = model.to(device, dtype=dtype)
        model.eval()
        adapter_ctx: Any = contextlib.nullcontext()
        if args.disable_adapter:
            disable = getattr(model, "disable_adapter", None)
            if not callable(disable):
                raise RuntimeError(
                    "--disable-adapter requested but the loaded model exposes no "
                    "disable_adapter() method"
                )
            adapter_ctx = disable()
            if not (
                hasattr(adapter_ctx, "__enter__") and hasattr(adapter_ctx, "__exit__")
            ):
                raise RuntimeError(
                    "--disable-adapter requested but model.disable_adapter() did "
                    "not return a context manager exposing __enter__/__exit__"
                )
        result["device"] = str(getattr(model, "device", device))

        max_new_tokens = _resolve_max_new_tokens(args, cfg)
        result["max_new_tokens"] = max_new_tokens

        batch = tokenizer(args.prompt, return_tensors="pt")
        if not isinstance(batch, Mapping):
            batch = dict(batch)
        inputs = {key: value.to(device) for key, value in batch.items()}
        input_ids = inputs["input_ids"]

        generation_config = GenerationConfig(
            do_sample=False,
            max_new_tokens=max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            bos_token_id=getattr(tokenizer, "bos_token_id", None),
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            use_cache=True,
            return_dict_in_generate=True,
        )
        generate_kwargs: dict[str, Any] = {
            "inputs": input_ids,
            "generation_config": generation_config,
        }
        if inputs.get("attention_mask") is not None:
            generate_kwargs["attention_mask"] = inputs["attention_mask"]
        with torch.no_grad(), adapter_ctx:
            if args.disable_adapter:
                result["adapter_disabled"] = True
            generated = model.generate(**generate_kwargs)

        sequences = _extract_sequences(generated)
        output, full_output, new_ids = _decode_outputs(tokenizer, sequences, input_ids)
        result["output"] = output
        result["full_output"] = full_output
        if not new_ids or not output.strip():
            result["failure_reasons"].append("empty_output")
        else:
            assessment = assess_generation(output, new_ids)
            result.update(assessment)
            if assessment["garbled"]:
                result["failure_reasons"].append("garbled_output")
            if assessment["degenerate"]:
                result["failure_reasons"].append("degenerate_repetition")
        if args.expect is not None:
            result["expected_ok"] = args.expect.lower() in output.lower()
            if not result["expected_ok"]:
                result["failure_reasons"].append("expected_substring_missing")
        status = 0 if not result["failure_reasons"] else 1
        return result, status
    except Exception as exc:
        if not result["plugin_active"]:
            try:
                result["plugin_active"] = _plugin_active()
            except Exception:
                result["plugin_active"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result, 1


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result, status = run_diagnostic(args)
    output = result.get("output")
    if output:
        print("=" * 80)
        print(output)
        print("=" * 80)
    print(json.dumps(result, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
