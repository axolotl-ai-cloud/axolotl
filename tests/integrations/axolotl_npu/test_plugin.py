"""Tests for the NpuPlugin class."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from axolotl_npu import patches as npu_patches, plugin as plugin_mod
from axolotl_npu.plugin import NpuPlugin


def test_register_inactive_does_nothing(monkeypatch):
    plugin = NpuPlugin()
    calls: list[str] = []
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: False)
    monkeypatch.setattr(
        plugin_mod.npu_device,
        "validate_device_family",
        lambda: calls.append("device"),
    )
    monkeypatch.setattr(
        plugin_mod.npu_config,
        "validate_npu_config",
        lambda cfg: calls.append("config"),
    )
    monkeypatch.setattr(
        plugin_mod.npu_patches,
        "install_patches",
        lambda: calls.append("install"),
    )

    import axolotl.utils.schemas.validation as validation_mod
    from axolotl.utils.schemas.validation import SystemValidationMixin

    validation_before = validation_mod.is_torch_npu_available
    descriptor_before = SystemValidationMixin.__dict__["check_npu_config"]
    plugin.register({"model": "some-model", "sample_packing": True})

    assert calls == []
    assert validation_mod.is_torch_npu_available is validation_before
    assert SystemValidationMixin.__dict__["check_npu_config"] is descriptor_before
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}


def test_disable_env_makes_plugin_inactive(monkeypatch):
    plugin = NpuPlugin()
    monkeypatch.setenv("AXOLOTL_NPU_DISABLE", "1")

    def _boom():
        raise AssertionError("torch must not be probed when NPU plugin is disabled")

    monkeypatch.setattr(plugin_mod.npu_device, "_torch_module", _boom)
    monkeypatch.setattr(
        plugin_mod.npu_device,
        "validate_device_family",
        lambda: pytest.fail("device validation must not run"),
    )
    monkeypatch.setattr(
        plugin_mod.npu_patches,
        "install_patches",
        lambda cfg=None: pytest.fail("patches must not be installed"),
    )

    assert plugin.register({"model": "some-model"}) is None
    assert plugin.get_input_args() is None
    assert plugin.get_training_args({"optimizer": "adamw_torch_fused"}) is None
    assert npu_patches._INSTALLED is False


def test_register_active_validates_device_config_then_installs(monkeypatch):
    plugin = NpuPlugin()
    calls: list[str] = []

    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(
        plugin_mod.npu_device,
        "validate_device_family",
        lambda: calls.append("device") or "Ascend910B3",
    )
    monkeypatch.setattr(
        plugin_mod.npu_config,
        "validate_npu_config",
        lambda cfg: calls.append(("config", cfg)),
    )
    monkeypatch.setattr(
        plugin_mod.npu_patches,
        "install_patches",
        lambda cfg=None: calls.append(("install", cfg)),
    )

    cfg = {"model": "some-model"}
    plugin.register(cfg)

    assert calls == ["device", ("config", cfg), ("install", cfg)]


def test_register_active_rejects_bad_config_before_installing(monkeypatch):
    plugin = NpuPlugin()
    installed = []
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(
        plugin_mod.npu_device, "validate_device_family", lambda: "Ascend910B3"
    )
    monkeypatch.setattr(
        plugin_mod.npu_patches,
        "install_patches",
        lambda cfg=None: installed.append(cfg),
    )

    with pytest.raises(NotImplementedError, match="sample_packing"):
        plugin.register({"sample_packing": True})
    assert installed == []


def test_register_active_skips_when_device_validation_is_inactive(monkeypatch):
    plugin = NpuPlugin()
    installed = []
    validated = []
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(plugin_mod.npu_device, "validate_device_family", lambda: None)
    monkeypatch.setattr(
        plugin_mod.npu_config,
        "validate_npu_config",
        lambda cfg: validated.append(cfg),
    )
    monkeypatch.setattr(
        plugin_mod.npu_patches,
        "install_patches",
        lambda cfg=None: installed.append(cfg),
    )

    assert plugin.register({"model": "some-model"}) is None
    assert validated == []
    assert installed == []


def test_get_training_args_maps_fused_adamw(monkeypatch):
    plugin = NpuPlugin()
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: True)
    assert plugin.get_training_args({"optimizer": "adamw_torch_fused"}) == {
        "optim": "adamw_torch_npu_fused"
    }
    assert plugin.get_training_args(SimpleNamespace(optimizer="adamw_torch_fused")) == {
        "optim": "adamw_torch_npu_fused"
    }
    assert plugin.get_training_args({"optimizer": "adamw_torch"}) is None
    assert plugin.get_training_args({"optimizer": "adamw_torch_npu_fused"}) is None
    assert plugin.get_training_args({}) is None


def test_get_training_args_inactive_returns_none(monkeypatch):
    plugin = NpuPlugin()
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: False)
    assert plugin.get_training_args({"optimizer": "adamw_torch_fused"}) is None


def test_default_get_distributed_env_and_validation_error_hook(monkeypatch):
    from axolotl.integrations.base import BasePlugin

    plugin = NpuPlugin()
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: True)
    assert "get_distributed_env" not in NpuPlugin.__dict__
    assert NpuPlugin.get_distributed_env is BasePlugin.get_distributed_env
    assert plugin.get_distributed_env({}) == {}
    assert plugin.on_config_validation_error({}) is None


def test_entry_point_target_loads_via_importlib_and_axolotl_loader():
    import importlib

    from axolotl.integrations.base import BasePlugin, load_plugin

    module = importlib.import_module("axolotl_npu.plugin")
    assert module.NpuPlugin is NpuPlugin

    plugin = load_plugin("axolotl_npu.plugin:NpuPlugin")
    assert isinstance(plugin, NpuPlugin)
    assert isinstance(plugin, BasePlugin)

    dotted_plugin = load_plugin("axolotl_npu.plugin.NpuPlugin")
    assert isinstance(dotted_plugin, NpuPlugin)


def test_pyproject_declares_axolotl_plugins_entry_point():
    import tomllib
    from pathlib import Path

    pyproject = (
        Path(__file__).resolve().parents[3]
        / "packages"
        / "axolotl-npu"
        / "pyproject.toml"
    )
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    entry_points = data["project"]["entry-points"]["axolotl.plugins"]
    assert entry_points == {"axolotl-npu": "axolotl_npu.plugin:NpuPlugin"}


def test_pyproject_declares_runtime_dependencies():
    import importlib.metadata
    import tomllib
    from pathlib import Path

    from packaging.requirements import Requirement

    pyproject = (
        Path(__file__).resolve().parents[3]
        / "packages"
        / "axolotl-npu"
        / "pyproject.toml"
    )
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    requirements = {
        Requirement(item).name: Requirement(item)
        for item in data["project"]["dependencies"]
    }
    assert set(requirements) >= {"axolotl"}
    assert "pydantic" not in requirements
    installed_axolotl = importlib.metadata.version("axolotl")
    assert requirements["axolotl"].specifier.contains(
        installed_axolotl, prereleases=True
    )


def test_no_dead_unregister_plugin_api():
    assert not hasattr(NpuPlugin, "unregister")
    assert "unregister" not in NpuPlugin.__dict__


def test_on_config_validation_error_uninstalls_patches(monkeypatch):
    import axolotl.utils.schemas.validation as validation_mod
    from axolotl.utils.schemas.validation import SystemValidationMixin

    plugin = NpuPlugin()
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(
        plugin_mod.npu_device, "validate_device_family", lambda: "Ascend910B3"
    )
    original_lora_auto = validation_mod.lora_kernels_auto_enable
    original_descriptor = SystemValidationMixin.__dict__["check_npu_config"]

    npu_patches.install_patches()
    assert npu_patches._INSTALLED is True
    assert validation_mod.lora_kernels_auto_enable is not original_lora_auto
    assert SystemValidationMixin.__dict__["check_npu_config"] is original_descriptor

    plugin.on_config_validation_error({"model": "some-model"})

    assert validation_mod.lora_kernels_auto_enable is original_lora_auto
    assert SystemValidationMixin.__dict__["check_npu_config"] is original_descriptor
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}


def test_plugin_register_is_idempotent_and_patches_can_be_uninstalled(monkeypatch):
    plugin = NpuPlugin()
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(
        plugin_mod.npu_device, "validate_device_family", lambda: "Ascend910B3"
    )

    cfg = {
        "base_model": "HuggingFaceTB/SmolLM2-135M",
        "datasets": [{"path": "tatsu-lab/alpaca", "type": "alpaca"}],
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "learning_rate": 0.0001,
        "attn_implementation": "sdpa",
        "adapter": "lora",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": ["q_proj"],
    }
    plugin.register(cfg)
    assert npu_patches._INSTALLED is True

    plugin.register(cfg)
    assert npu_patches._INSTALLED is True

    assert npu_patches.uninstall_patches() is True
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}

    # Second uninstall is a no-op success.
    assert npu_patches.uninstall_patches() is True
    assert npu_patches._INSTALLED is False


def test_on_config_validation_error_preserves_foreign_overrides(monkeypatch):
    import axolotl.cli.config as cli_config

    plugin = NpuPlugin()
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(
        plugin_mod.npu_device, "validate_device_family", lambda: "Ascend910B3"
    )
    original_gpu = cli_config.gpu_capabilities
    npu_patches.install_patches()

    def foreign_gpu_capabilities():
        return ("foreign", {})

    cli_config.gpu_capabilities = foreign_gpu_capabilities
    try:
        plugin.on_config_validation_error({"model": "some-model"})
        assert cli_config.gpu_capabilities is foreign_gpu_capabilities
        assert npu_patches._INSTALLED is False
        assert "cli_config.gpu_capabilities" not in npu_patches._ORIGINALS
    finally:
        cli_config.gpu_capabilities = original_gpu
