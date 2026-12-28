"""Test setup for the standalone axolotl-npu package."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Default tests must exercise the installed wheel (venv site-packages). The
# repository src tree is only put on sys.path for explicit source development
# runs when AXOLOTL_NPU_TEST_SOURCE=1 is set.
_PKG_DIR = Path(__file__).resolve().parents[3] / "packages" / "axolotl-npu"
_SRC = _PKG_DIR / "src"
if os.environ.get("AXOLOTL_NPU_TEST_SOURCE") == "1":
    if str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))

try:
    from axolotl_npu import device as npu_device, patches as npu_patches  # noqa: E402
except ModuleNotFoundError as exc:
    # The package is not installed in this environment (for example root-level
    # pytest collection on a host without axolotl-npu): skip these tests instead
    # of failing collection, and do not define package-dependent fixtures.
    # Only a missing axolotl_npu package itself is ignorable; a missing internal
    # dependency (or any other ImportError from importing the package) must
    # still surface instead of silently skipping the whole test suite.
    if exc.name not in ("axolotl_npu", "axolotl_npu.patches", "axolotl_npu.device"):
        raise
    collect_ignore_glob = ["test_*.py"]
else:

    @pytest.fixture(autouse=True)
    def _reset_patches(monkeypatch):
        """Every test starts and ends without installed process patches.

        Depend on ``monkeypatch`` so our teardown runs before monkeypatch restores
        module attributes that a test may have swapped before calling install.
        The device probe cache is also cleared so monkeypatched device state in
        one test never leaks into the next via the cached active flag.
        """
        monkeypatch.delenv("AXOLOTL_NPU_DISABLE", raising=False)
        monkeypatch.delenv("AXOLOTL_NPU_ENABLE_UNVALIDATED", raising=False)
        npu_device.reset_device_probe_cache()
        npu_patches.uninstall_patches()
        yield
        npu_patches.uninstall_patches()
        npu_device.reset_device_probe_cache()
