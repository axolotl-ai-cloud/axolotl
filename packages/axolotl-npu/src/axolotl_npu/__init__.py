"""Standalone Ascend NPU plugin for Axolotl.

Importing this package must stay lightweight: it does not import torch or
torch_npu and has no side effects. The plugin is discovered through the
``axolotl.plugins`` entry point and only installs its patches when an NPU is
active (see :mod:`axolotl_npu.device`).
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
