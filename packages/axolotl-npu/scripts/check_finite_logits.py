#!/usr/bin/env python3
"""Read-only diagnostic: run one forward pass and report finite logits.

This script is diagnostic evidence only; it does not replace the official
``axolotl inference`` CLI. It loads the config through the official
``axolotl.cli.config.load_cfg`` path (which activates the registered
``axolotl-npu`` plugin) and loads the model through the official
``axolotl.cli.utils.load_model_and_tokenizer`` loader path. It then runs one
``torch.no_grad`` forward pass, checks ``torch.isfinite(logits).all()`` and
prints a single JSON object:

    config, model, device, logits_finite, shape, plugin_active, timestamp

Exit status is zero only when the plugin is active, the forward pass succeeds
and every logit is finite. Any failure (including non-finite logits) exits
non-zero while still printing the JSON object.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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

DEFAULT_PROMPT = "Hello"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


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
            "Load an Axolotl config through the official loader path, run one "
            "forward pass and report whether the logits are finite."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the Axolotl YAML config (loaded with inference=True).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model override (defaults to cfg.base_model).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Prompt text used for the single forward pass.",
    )
    return parser.parse_args(argv)


def _extract_logits(outputs: Any) -> Any:
    logits = getattr(outputs, "logits", None)
    if logits is not None:
        return logits
    if isinstance(outputs, Mapping) and outputs.get("logits") is not None:
        return outputs["logits"]
    if isinstance(outputs, (tuple, list)):
        return outputs[0]
    return outputs


def run_diagnostic(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {
        "config": str(args.config),
        "model": args.model,
        "device": None,
        "logits_finite": None,
        "shape": None,
        "plugin_active": False,
        "timestamp": _utc_now(),
    }
    try:
        from axolotl.cli.config import load_cfg

        cfg = load_cfg(args.config, inference=True)
        model_name = args.model or getattr(cfg, "base_model", None)
        result["model"] = model_name
        if args.model:
            cfg.base_model = args.model

        plugin_active = _plugin_active()
        result["plugin_active"] = plugin_active
        if not plugin_active:
            raise RuntimeError(
                "axolotl-npu plugin is not active after load_cfg(); install the "
                "plugin and run on an Ascend NPU host"
            )

        from axolotl.cli.utils import load_model_and_tokenizer

        model, tokenizer, _ = load_model_and_tokenizer(cfg=cfg, inference=True)

        import torch

        device = getattr(cfg, "device", None) or "cpu"
        dtype = getattr(cfg, "torch_dtype", None)
        model = model.to(device, dtype=dtype)
        model.eval()
        batch = tokenizer(args.prompt, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            try:
                outputs = model(**inputs, use_cache=False)
            except TypeError:
                outputs = model(**inputs)
        logits = _extract_logits(outputs)
        logits_finite = bool(torch.isfinite(logits).all().item())
        result["logits_finite"] = logits_finite
        result["shape"] = [
            int(dim) if isinstance(dim, (int, float)) else dim for dim in logits.shape
        ]
        result["device"] = str(getattr(logits, "device", device))
        return result, (0 if logits_finite else 2)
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
    print(json.dumps(result, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
