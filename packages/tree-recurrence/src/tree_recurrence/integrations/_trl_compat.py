# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Axolotl AI

"""Where the installed TRL keeps async GRPO, found by what it provides.

TRL 1.17 has it under ``trl.experimental.async_grpo`` (``TreeRow`` and
``patch_tree_gdn`` in ``packing``, the batchers in ``async_grpo_trainer``). TRL 1.18
moved all of it into ``trl.trainer.async_grpo_trainer``, still with a trie ``TreeRow``
and ``patch_tree_gdn``, dropped ``FixedCountBatcher`` and renamed the ``*_total``
metrics ``*_count``. TRL 1.19 stores ``TreeRow`` as chains walked by ``_walk`` and
replaces ``patch_tree_gdn`` with ``patch_tree_recurrent``, which also wraps Mamba2 and
short convs.

Nothing here imports TRL until asked to.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from types import ModuleType
from typing import Any

TRAINER = "trl.trainer.async_grpo_trainer"
EXPERIMENTAL_TRAINER = "trl.experimental.async_grpo.async_grpo_trainer"
EXPERIMENTAL_PACKING = "trl.experimental.async_grpo.packing"
# the module holding TreeRow, the tree patch and its _PATCHED record
PACKING_MODULES = (TRAINER, EXPERIMENTAL_PACKING)


def _first(names: tuple[str, ...], load: bool) -> ModuleType | None:
    for name in names:
        module = sys.modules.get(name)
        if module is not None:
            return module
    if not load:
        return None
    for name in names:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


def packing_module(load: bool = False) -> ModuleType | None:
    """TRL's module with ``TreeRow`` and the tree patch; only if already imported,
    unless ``load``."""
    return _first(PACKING_MODULES, load)


def trainer_module() -> ModuleType:
    """TRL's async GRPO trainer module."""
    module = _first((TRAINER, EXPERIMENTAL_TRAINER), load=True)
    if module is None:
        raise ImportError("TRL with async GRPO (trl>=1.17) is required")
    return module


def async_grpo_attr(name: str) -> Any:
    """``name`` from TRL's async GRPO modules, or None where TRL has none."""
    for module in (trainer_module(), packing_module(load=True)):
        if module is not None and hasattr(module, name):
            return getattr(module, name)
    return None


def in_trainer_module() -> bool:
    """Whether async GRPO lives in ``trl.trainer`` (TRL 1.18+)."""
    return trainer_module().__name__ == TRAINER


def oversize_metric() -> str:
    """The batchers' metric for a dropped oversize sample (renamed in the 1.18 move)."""
    if in_trainer_module():
        return "batch/dropped_oversize_count"
    return "batch/dropped_oversize_total"


def gated_delta_net_patch(packing: ModuleType | None) -> Callable[[Any], bool] | None:
    """TRL's patch making a model's Gated DeltaNet layers follow its trees."""
    patch_tree_recurrent = getattr(packing, "patch_tree_recurrent", None)
    if patch_tree_recurrent is not None:
        return lambda model: patch_tree_recurrent(model, "linear_attention")
    return getattr(packing, "patch_tree_gdn", None)
