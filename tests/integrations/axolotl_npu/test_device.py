"""Tests for NPU device probing helpers."""

from __future__ import annotations

import importlib.machinery
import os
import subprocess  # nosec B404  # test-only argv execution
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from axolotl_npu import __version__ as package_version, device


def _fake_npu(**overrides):
    defaults = {
        "is_available": lambda: True,
        "get_device_name": lambda idx=0: "Ascend910B3",
        "current_device": lambda: 0,
        "is_bf16_supported": lambda: True,
        "device_count": lambda: 8,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.fixture(autouse=True)
def _stub_torch_npu_when_missing(monkeypatch):
    try:
        import torch_npu  # noqa: F401

        return
    except ModuleNotFoundError:
        pass
    stub = ModuleType("torch_npu")
    stub.__spec__ = importlib.machinery.ModuleSpec("torch_npu", loader=None)
    monkeypatch.setitem(sys.modules, "torch_npu", stub)


def test_package_init_does_not_import_torch_or_torch_npu():
    src = Path(__file__).resolve().parents[3] / "packages" / "axolotl-npu" / "src"
    env = {
        **os.environ,
        "PYTHONPATH": f"{src}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
    }
    result = subprocess.run(  # nosec B603  # fixed argv, no shell
        [
            sys.executable,
            "-c",
            "import sys, axolotl_npu; "
            "print('torch' in sys.modules, 'torch_npu' in sys.modules); "
            "print(axolotl_npu.__version__)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.strip().splitlines()
    assert lines[0] == "False False"
    assert lines[1] == package_version


def test_npu_available_true_and_broken_probe_raises_diagnostic(monkeypatch, caplog):
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: True)
    monkeypatch.setattr(torch, "npu", _fake_npu(), raising=False)
    assert device.npu_available() is True

    def _boom():
        raise RuntimeError("driver missing")

    monkeypatch.setattr(torch, "npu", _fake_npu(is_available=_boom), raising=False)
    with caplog.at_level("ERROR", logger="axolotl_npu.device"):
        with pytest.raises(
            device.NpuEnvironmentError, match="is_available.*driver missing"
        ):
            device.npu_available()
    assert "torch.npu.is_available()" in caplog.text


def test_npu_available_without_torch_module(monkeypatch):
    monkeypatch.setattr(device, "_torch_module", lambda: None)
    assert device.npu_available() is False


def test_npu_available_normal_host_without_torch_npu_returns_false(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise ModuleNotFoundError("No module named 'torch_npu'", name="torch_npu")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(device, "_torch_npu_installed", lambda: False)
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: False)
    monkeypatch.setattr(
        device, "_torch_module", lambda: SimpleNamespace(cuda=SimpleNamespace())
    )
    assert device.npu_available() is False


def test_npu_available_present_torch_npu_import_failure_raises(monkeypatch, caplog):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise OSError("libascendcl.so: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(device, "_torch_npu_installed", lambda: True)
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: True)
    monkeypatch.setattr(device, "_torch_module", lambda: SimpleNamespace())
    with caplog.at_level("ERROR", logger="axolotl_npu.device"):
        with pytest.raises(
            device.NpuEnvironmentError, match="torch_npu.*importing it failed"
        ):
            device.npu_available()
    assert "libascendcl" in caplog.text


def test_npu_available_present_torch_npu_missing_dependency_raises(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise ModuleNotFoundError(
                "No module named 'torch_npu_dep'", name="torch_npu_dep"
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(device, "_torch_npu_installed", lambda: True)
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: True)
    monkeypatch.setattr(device, "_torch_module", lambda: SimpleNamespace())
    with pytest.raises(device.NpuEnvironmentError, match="torch_npu_dep"):
        device.npu_available()


def test_npu_available_no_hardware_with_broken_torch_npu_is_inactive_and_warns(
    monkeypatch, caplog
):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise OSError("libascendcl.so: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(device, "_torch_npu_installed", lambda: True)
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: False)
    monkeypatch.setattr(
        device,
        "_torch_module",
        lambda: SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        assert device.npu_available() is False
        assert device.is_npu_active() is False
    assert "torch_npu" in caplog.text
    assert "libascendcl" in caplog.text


def test_npu_available_hardware_present_without_torch_npu_raises(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise ModuleNotFoundError("No module named 'torch_npu'", name="torch_npu")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(device, "_torch_npu_installed", lambda: False)
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: True)
    monkeypatch.setattr(device, "_torch_module", lambda: SimpleNamespace())
    with pytest.raises(device.NpuEnvironmentError, match="NPU hardware.*torch_npu"):
        device.npu_available()


def test_npu_available_hardware_present_false_probe_raises(monkeypatch):
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: True)
    monkeypatch.setattr(
        torch, "npu", _fake_npu(is_available=lambda: False), raising=False
    )
    with pytest.raises(device.NpuEnvironmentError, match="returned False"):
        device.npu_available()


def test_npu_available_hardware_present_torch_npu_missing_attr_raises(monkeypatch):
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: True)
    monkeypatch.setattr(device, "_torch_module", lambda: SimpleNamespace())
    with pytest.raises(device.NpuEnvironmentError, match="torch.npu is unavailable"):
        device.npu_available()


def test_npu_hardware_present_detects_env_and_dev_nodes(monkeypatch):
    class _FakePath:
        manager = False
        devices: list[str] = []

        def __init__(self, value):
            self.value = str(value)

        def exists(self):
            return self.value == "/dev/davinci_manager" and self.manager

        def glob(self, pattern):
            assert pattern == "davinci*"
            return iter(self.devices)

    monkeypatch.setattr(device, "Path", _FakePath)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    assert device._npu_hardware_present() is True

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    _FakePath.manager = False
    _FakePath.devices = []
    assert device._npu_hardware_present() is False

    _FakePath.manager = True
    assert device._npu_hardware_present() is True

    _FakePath.manager = False
    _FakePath.devices = ["/dev/davinci0"]
    assert device._npu_hardware_present() is True


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_disable_env_bypasses_torch_and_cuda_probes(monkeypatch, value):
    monkeypatch.setenv("AXOLOTL_NPU_DISABLE", value)

    def _boom():
        raise AssertionError("torch must not be probed when NPU plugin is disabled")

    monkeypatch.setattr(device, "_torch_module", _boom)
    assert device._npu_disabled() is True
    assert device.npu_available() is False
    assert device.is_npu_active() is False


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "anything"])
def test_disable_env_falsey_values_do_not_disable(monkeypatch, value):
    monkeypatch.setenv("AXOLOTL_NPU_DISABLE", value)
    assert device._npu_disabled() is False


def test_disable_env_prevents_cuda_probe_exception(monkeypatch):
    def _boom():
        raise RuntimeError("cuda driver broken")

    monkeypatch.setenv("AXOLOTL_NPU_DISABLE", "1")
    monkeypatch.setattr(
        device,
        "_torch_module",
        lambda: SimpleNamespace(cuda=SimpleNamespace(is_available=_boom)),
    )
    assert device.is_npu_active() is False


def test_is_npu_active_propagates_broken_npu_environment(monkeypatch):
    def _boom():
        raise RuntimeError("npu probe broken")

    monkeypatch.setattr(device, "_npu_hardware_present", lambda: True)
    monkeypatch.setattr(torch, "npu", _fake_npu(is_available=_boom), raising=False)
    with pytest.raises(device.NpuEnvironmentError, match="npu probe broken"):
        device.is_npu_active()


def test_is_npu_active_requires_npu_and_no_cuda(monkeypatch):
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: False)
    monkeypatch.setattr(
        torch, "npu", _fake_npu(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert device.is_npu_active() is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    device.reset_device_probe_cache()
    assert device.is_npu_active() is False

    monkeypatch.setattr(
        torch, "npu", _fake_npu(is_available=lambda: False), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device.reset_device_probe_cache()
    assert device.is_npu_active() is False


def test_is_npu_active_is_cached_and_reset_device_probe_cache_reprobes(monkeypatch):
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: False)
    npu_probe_calls = []
    state = {"npu": False, "cuda": False}

    def is_available():
        npu_probe_calls.append(True)
        return state["npu"]

    monkeypatch.setattr(
        torch, "npu", _fake_npu(is_available=is_available), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: state["cuda"])

    assert not hasattr(device.is_npu_active, "cache_info")
    assert not hasattr(device.is_npu_active, "cache_clear")

    assert device.is_npu_active() is False
    assert len(npu_probe_calls) == 1
    state["npu"] = True
    # Cached result stays until reset_device_probe_cache() is called.
    assert device.is_npu_active() is False
    assert len(npu_probe_calls) == 1

    device.reset_device_probe_cache()
    assert device.is_npu_active() is True
    assert len(npu_probe_calls) == 2
    # Cache hit: repeated calls do not probe again.
    assert device.is_npu_active() is True
    assert len(npu_probe_calls) == 2

    state["cuda"] = True
    device.reset_device_probe_cache()
    assert device.is_npu_active() is False
    # CUDA priority: when CUDA is available, torch_npu is not probed.
    assert len(npu_probe_calls) == 2

    state["cuda"] = False
    state["npu"] = False
    device.reset_device_probe_cache()
    assert device.is_npu_active() is False
    assert len(npu_probe_calls) == 3


def test_is_npu_active_cache_key_tracks_activation_env(monkeypatch):
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: False)
    monkeypatch.setattr(
        torch, "npu", _fake_npu(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert device.is_npu_active() is True
    monkeypatch.setenv("AXOLOTL_NPU_DISABLE", "1")
    assert device.is_npu_active() is False
    monkeypatch.delenv("AXOLOTL_NPU_DISABLE")
    assert device.is_npu_active() is True


def test_is_npu_active_probe_error_is_not_cached(monkeypatch):
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: True)
    probe_calls = {"n": 0}

    def flaky_is_available():
        probe_calls["n"] += 1
        if probe_calls["n"] == 1:
            raise RuntimeError("npu probe broken")
        return True

    monkeypatch.setattr(
        torch, "npu", _fake_npu(is_available=flaky_is_available), raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(device.NpuEnvironmentError, match="npu probe broken"):
        device.is_npu_active()
    # The exception must not be cached: the next call re-probes and succeeds.
    assert device.is_npu_active() is True
    assert probe_calls["n"] == 2


def test_is_npu_active_cuda_host_skips_broken_npu_probe(monkeypatch):
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
    )
    npu_calls = []

    def _broken_npu_available():
        npu_calls.append(True)
        raise device.NpuEnvironmentError("broken torch_npu should not be touched")

    monkeypatch.setattr(device, "_torch_module", lambda: fake_torch)
    monkeypatch.setattr(device, "npu_available", _broken_npu_available)
    assert device.is_npu_active() is False
    assert npu_calls == []


def test_is_npu_active_cuda_probe_exception_returns_false_and_warns(
    monkeypatch, caplog
):
    def _boom():
        raise RuntimeError("cuda driver broken")

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=_boom),
    )
    npu_calls = []
    monkeypatch.setattr(device, "_torch_module", lambda: fake_torch)
    monkeypatch.setattr(
        device, "npu_available", lambda: npu_calls.append(True) or False
    )
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        assert device.is_npu_active() is False
    assert npu_calls == []
    assert "torch.cuda.is_available()" in caplog.text
    assert "treating host as non-NPU" in caplog.text


def test_is_npu_active_cuda_attribute_access_exception_returns_false(
    monkeypatch, caplog
):
    class _BrokenTorch:
        @property
        def cuda(self):
            raise RuntimeError("cuda attribute broken")

    monkeypatch.setattr(device, "_torch_module", lambda: _BrokenTorch())
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        assert device.is_npu_active() is False
    assert "could not inspect torch.cuda" in caplog.text


def test_torch_npu_installed_uses_find_spec_when_not_loaded(monkeypatch):
    import importlib.util

    monkeypatch.delitem(sys.modules, "torch_npu", raising=False)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "torch_npu" else None,
    )
    assert device._torch_npu_installed() is True

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert device._torch_npu_installed() is False


def test_torch_module_missing_torch_without_torch_npu_returns_none(monkeypatch):
    import builtins
    import importlib.util

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "torch_npu", raising=False)
    monkeypatch.setattr(sys, "path", [])
    assert importlib.util.find_spec("torch_npu") is None
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert device._torch_module() is None


def test_torch_module_import_failure_no_hardware_returns_none_with_warning(
    monkeypatch, caplog
):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("autoload torch_npu failed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(device, "_torch_npu_installed", lambda: True)
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        assert device._torch_module() is None
    assert "torch_npu" in caplog.text
    assert "autoload torch_npu failed" in caplog.text


def test_torch_module_import_failure_with_installed_torch_npu_raises(
    monkeypatch, caplog
):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("autoload torch_npu failed")
        return real_import(name, *args, **kwargs)

    # Simulate an installed torch_npu without requiring it in CPU-only CI.
    monkeypatch.delitem(sys.modules, "torch_npu", raising=False)
    monkeypatch.setattr(device, "_torch_npu_installed", lambda: True)
    assert device._torch_npu_installed() is True
    monkeypatch.setattr(device, "_npu_hardware_present", lambda: True)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with caplog.at_level("ERROR", logger="axolotl_npu.device"):
        with pytest.raises(
            device.NpuEnvironmentError,
            match=r"could not import torch.*torch_npu.*autoload torch_npu failed",
        ):
            device._torch_module()
    assert "autoload torch_npu failed" in caplog.text


def test_validate_device_family_exact_b3_positive(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(get_device_name=lambda idx=0: "Ascend910B3"),
        raising=False,
    )
    assert device.validate_device_family() == "Ascend910B3"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    device.reset_device_probe_cache()
    assert device.validate_device_family() is None


def test_validate_device_family_strips_before_exact_match(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(get_device_name=lambda idx=0: "  Ascend910B3  "),
        raising=False,
    )
    assert device.validate_device_family() == "Ascend910B3"


@pytest.mark.parametrize(
    "device_name",
    [
        "Ascend910B1",
        "Ascend910B2",
        "Ascend910_93",
        "Ascend950",
        "Ascend910C",
        "Ascend910B3X",
        "Ascend910B",
        "unknown",
    ],
)
def test_validate_device_family_inactive_for_non_b3_with_warning(
    monkeypatch, caplog, device_name
):
    monkeypatch.delenv("AXOLOTL_NPU_ENABLE_UNVALIDATED", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(
            device_count=lambda: 1,
            get_device_name=lambda idx=0, name=device_name: name,
        ),
        raising=False,
    )
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        assert device.is_npu_active() is False
        assert device.validate_device_family() is None
    assert device_name in caplog.text
    assert "Ascend910B3" in caplog.text
    assert "AXOLOTL_NPU_ENABLE_UNVALIDATED" in caplog.text
    assert "plugin remains inactive" in caplog.text


def test_is_npu_active_opt_in_allows_unvalidated_device(monkeypatch, caplog):
    monkeypatch.setenv("AXOLOTL_NPU_ENABLE_UNVALIDATED", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(
            device_count=lambda: 1,
            get_device_name=lambda idx=0: "Ascend910_93",
        ),
        raising=False,
    )
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        assert device.is_npu_active() is True
        assert device.validate_device_family() == "Ascend910_93"
    assert "AXOLOTL_NPU_ENABLE_UNVALIDATED" in caplog.text
    assert "not covered by validation" in caplog.text


@pytest.mark.parametrize("opt_in", ["0", "false", "off", ""])
def test_is_npu_active_opt_in_falsey_values_keep_unvalidated_inactive(
    monkeypatch, opt_in
):
    monkeypatch.setenv("AXOLOTL_NPU_ENABLE_UNVALIDATED", opt_in)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(
            device_count=lambda: 1,
            get_device_name=lambda idx=0: "Ascend910_93",
        ),
        raising=False,
    )
    assert device.is_npu_active() is False


def test_disable_env_overrides_unvalidated_opt_in(monkeypatch):
    monkeypatch.setenv("AXOLOTL_NPU_ENABLE_UNVALIDATED", "1")
    monkeypatch.setenv("AXOLOTL_NPU_DISABLE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(
            device_count=lambda: 1,
            get_device_name=lambda idx=0: "Ascend910_93",
        ),
        raising=False,
    )
    assert device.is_npu_active() is False


def test_validate_device_family_inactive_when_device_name_probe_fails(
    monkeypatch, caplog
):
    monkeypatch.delenv("AXOLOTL_NPU_ENABLE_UNVALIDATED", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _boom(idx=0):
        raise RuntimeError("device probe failed")

    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(device_count=lambda: 1, get_device_name=_boom),
        raising=False,
    )
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        assert device.validate_device_family() is None
    assert "unknown" in caplog.text
    assert "Ascend910B3" in caplog.text


def test_validate_device_family_scans_all_visible_devices(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen = []
    names_by_index = {
        0: "Ascend910B3",
        1: "Ascend910B3",
        2: "Ascend910B3",
    }

    def name(idx=0):
        seen.append(idx)
        return names_by_index[idx]

    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(
            current_device=lambda: 2,
            device_count=lambda: 3,
            get_device_name=name,
        ),
        raising=False,
    )
    assert device.validate_device_family() == "Ascend910B3"
    assert set(seen) == {0, 1, 2}
    assert seen.count(2) >= 1


def test_validate_device_family_uses_current_device_when_device_count_missing(
    monkeypatch,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen = []

    def name(idx=0):
        seen.append(idx)
        return "Ascend910B3"

    npu = _fake_npu(current_device=lambda: 2, get_device_name=name)
    del npu.device_count
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    assert device.validate_device_family() == "Ascend910B3"
    assert seen == [2, 2]


def test_validate_device_family_uses_visible_devices_env_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    seen = []

    def name(idx=0):
        seen.append(idx)
        return "Ascend910B3"

    npu = _fake_npu(current_device=lambda: 1, get_device_name=name)
    del npu.device_count
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    assert device.validate_device_family() == "Ascend910B3"
    assert set(seen) == {0, 1}


@pytest.mark.parametrize(
    "names",
    [
        {0: "Ascend910B3", 1: "Ascend910B1"},
        {0: "Ascend910B3", 1: "Ascend910B2"},
        {0: "Ascend910B3", 1: "Ascend910_93"},
        {0: "Ascend910B3", 1: "Ascend950"},
    ],
)
def test_validate_device_family_inactive_if_any_visible_device_is_out_of_scope(
    monkeypatch, caplog, names
):
    monkeypatch.delenv("AXOLOTL_NPU_ENABLE_UNVALIDATED", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def name(idx=0):
        return names[idx]

    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(
            current_device=lambda: 0,
            device_count=lambda: len(names),
            get_device_name=name,
        ),
        raising=False,
    )
    bad_name = names[1]
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        assert device.validate_device_family() is None
    assert bad_name in caplog.text
    assert "Ascend910B3" in caplog.text


def test_npu_capabilities(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setattr(
        torch,
        "npu",
        _fake_npu(is_bf16_supported=lambda: True),
        raising=False,
    )
    caps, env_caps = device.npu_capabilities()
    assert caps == {
        "bf16": True,
        "fp8": False,
        "tf32": False,
        "n_gpu": 4,
        "compute_capability": None,
    }
    assert isinstance(env_caps["torch_version"], str)
    assert env_caps["torch_version"] == str(torch.__version__).split("+", maxsplit=1)[0]


def test_npu_capabilities_bf16_probe_failure_is_conservative(monkeypatch, caplog):
    def _raise():
        raise RuntimeError("probe unavailable")

    monkeypatch.setattr(
        torch, "npu", _fake_npu(is_bf16_supported=_raise), raising=False
    )
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        caps, _ = device.npu_capabilities()
    assert caps["bf16"] is False
    assert "bf16 capability probe failed" in caplog.text


def test_bf16_probe_unavailable_logs_warning_and_returns_false(monkeypatch, caplog):
    npu = _fake_npu()
    del npu.is_bf16_supported
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    with caplog.at_level("WARNING", logger="axolotl_npu.device"):
        assert device._bf16_supported() is False
    assert "is_bf16_supported() is unavailable" in caplog.text


def test_npu_capabilities_invalid_world_size(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "not-a-number")
    monkeypatch.setattr(torch, "npu", _fake_npu(), raising=False)
    caps, _ = device.npu_capabilities()
    assert caps["n_gpu"] == 1
