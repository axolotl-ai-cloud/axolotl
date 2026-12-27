"""Tests for NPU inference config support, adapter loading and diagnostics."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from axolotl_npu import device as npu_device, patches as npu_patches
from axolotl_npu.plugin import NpuPlugin

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_INFERENCE = REPO_ROOT / "examples" / "npu" / "qwen2-inference.yaml"
EXAMPLE_LORA_SFT = REPO_ROOT / "examples" / "npu" / "qwen2-lora-sft.yaml"
CHECK_FINITE_LOGITS = (
    REPO_ROOT / "packages" / "axolotl-npu" / "scripts" / "check_finite_logits.py"
)

MINIMAL_CONFIG = {
    "base_model": "Qwen/Qwen2.5-0.5B",
    "datasets": [{"path": "yahma/alpaca-cleaned", "type": "alpaca"}],
    "sequence_len": 128,
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "learning_rate": 1.0e-4,
    "output_dir": "./outputs/test-inference",
    "bf16": "auto",
    "tf32": False,
    "attn_implementation": "sdpa",
    "dataloader_pin_memory": False,
    "adapter": "lora",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_target_modules": ["q_proj"],
}


def _activate_npu(monkeypatch) -> None:
    import axolotl.utils.schemas.validation as validation_mod

    monkeypatch.setattr(npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(npu_device, "validate_device_family", lambda: "Ascend910B3")
    monkeypatch.setattr(
        npu_device,
        "npu_capabilities",
        lambda: (
            {
                "bf16": True,
                "fp8": False,
                "tf32": False,
                "n_gpu": 1,
                "compute_capability": None,
            },
            {"torch_version": "2.14.0"},
        ),
    )
    monkeypatch.setattr(validation_mod, "is_torch_npu_available", lambda: True)
    monkeypatch.setattr(validation_mod, "_is_validated_ascend_npu", lambda: True)


def _isolate_load_cfg(monkeypatch) -> None:
    import axolotl.cli.config as cli_config

    for name in (
        "preload_forkserver_modules",
        "prepare_debug_log",
        "normalize_config",
        "normalize_cfg_datasets",
        "prepare_optim_env",
        "setup_wandb_env_vars",
        "setup_mlflow_env_vars",
        "setup_comet_env_vars",
        "setup_trackio_env_vars",
    ):
        monkeypatch.setattr(cli_config, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli_config.TELEMETRY_MANAGER, "send_event", lambda *args, **kwargs: None
    )


@pytest.fixture
def npu_plugin_discoverable(monkeypatch):
    """Ensure the NpuPlugin schema mixin is discoverable in minimal test envs."""
    import axolotl.integrations.base as base

    original = base.get_builtin_plugins
    plugin_name = "axolotl_npu.plugin.NpuPlugin"

    def _get_builtin_plugins():
        names = tuple(original())
        if plugin_name not in names:
            names = (*names, plugin_name)
        return names

    monkeypatch.setattr(base, "get_builtin_plugins", _get_builtin_plugins)
    return plugin_name


def _write_config(tmp_path: Path, name: str, data: dict) -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Schema extension point: NpuPlugin.get_input_args()
# ---------------------------------------------------------------------------


def test_get_input_args_declares_npu_args_extension_when_active(monkeypatch):
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: True)
    assert NpuPlugin().get_input_args() == "axolotl_npu.args.NpuArgs"


def test_get_input_args_returns_none_when_inactive(monkeypatch):
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: False)
    assert NpuPlugin().get_input_args() is None


def test_merge_input_args_adds_inference_field_and_keeps_existing_fields(
    monkeypatch, npu_plugin_discoverable
):
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: True)
    from axolotl.integrations.config import merge_input_args

    wcap_cls, input_cls = merge_input_args()
    for cls in (wcap_cls, input_cls):
        assert "inference" in cls.model_fields
        assert cls.model_fields["inference"].default is False
        # Existing base/plugin fields remain present after the merge.
        for field_name in ("base_model", "lora_r", "context_parallel"):
            assert field_name in cls.model_fields

    from axolotl_npu.args import NpuArgs

    assert NpuArgs().inference is False
    assert NpuArgs(inference=True).inference is True
    assert NpuArgs(inference=False).inference is False
    assert NpuArgs.model_validate({"inference": "false"}).inference is False
    assert NpuArgs.model_validate({"inference": "true"}).inference is True


def test_merge_input_args_does_not_inject_inference_when_npu_inactive(
    monkeypatch, npu_plugin_discoverable
):
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: False)
    from axolotl.integrations.config import merge_input_args

    wcap_cls, input_cls = merge_input_args()
    for cls in (wcap_cls, input_cls):
        assert "inference" not in cls.model_fields
        # Upstream fields remain untouched.
        for field_name in ("base_model", "lora_r", "context_parallel"):
            assert field_name in cls.model_fields


# ---------------------------------------------------------------------------
# validate_config / load_cfg retain inference (strict true and false)
# ---------------------------------------------------------------------------


def test_validate_config_preserves_inference_with_and_without_capabilities(
    monkeypatch, npu_plugin_discoverable
):
    _activate_npu(monkeypatch)
    npu_patches.install_patches()
    from axolotl.utils.config import validate_config
    from axolotl.utils.dict import DictDefault

    caps = {
        "bf16": True,
        "fp8": False,
        "tf32": False,
        "n_gpu": 1,
        "compute_capability": None,
    }
    env_caps = {"torch_version": "2.14.0"}

    for value in (True, False):
        out = validate_config(DictDefault({**MINIMAL_CONFIG, "inference": value}))
        assert out["inference"] is value

        out_caps = validate_config(
            DictDefault({**MINIMAL_CONFIG, "inference": value}),
            capabilities=caps,
            env_capabilities=env_caps,
        )
        assert out_caps["inference"] is value

    default_out = validate_config(DictDefault(dict(MINIMAL_CONFIG)))
    assert default_out["inference"] is False
    default_caps = validate_config(
        DictDefault(dict(MINIMAL_CONFIG)),
        capabilities=caps,
        env_capabilities=env_caps,
    )
    assert default_caps["inference"] is False


def test_load_cfg_preserves_inference_strict_false_cli_override(
    monkeypatch, tmp_path, npu_plugin_discoverable
):
    _activate_npu(monkeypatch)
    _isolate_load_cfg(monkeypatch)
    from axolotl.cli.config import load_cfg

    yaml_without_inference = _write_config(
        tmp_path, "strict_false_no_inference.yaml", {"strict": False, **MINIMAL_CONFIG}
    )
    assert load_cfg(str(yaml_without_inference), inference=True).inference is True
    assert load_cfg(str(yaml_without_inference), inference=False).inference is False
    assert load_cfg(str(yaml_without_inference)).inference is False

    yaml_with_false = _write_config(
        tmp_path,
        "strict_false_false.yaml",
        {"strict": False, **MINIMAL_CONFIG, "inference": False},
    )
    assert load_cfg(str(yaml_with_false)).inference is False
    assert load_cfg(str(yaml_with_false), inference=True).inference is True

    yaml_with_true = _write_config(
        tmp_path,
        "strict_false_true.yaml",
        {"strict": False, **MINIMAL_CONFIG, "inference": True},
    )
    assert load_cfg(str(yaml_with_true)).inference is True
    assert load_cfg(str(yaml_with_true), inference=False).inference is False


def test_load_cfg_preserves_inference_strict_true_yaml_field(
    monkeypatch, tmp_path, npu_plugin_discoverable
):
    _activate_npu(monkeypatch)
    _isolate_load_cfg(monkeypatch)
    from axolotl.cli.config import load_cfg

    yaml_true = _write_config(
        tmp_path,
        "strict_true_true.yaml",
        {"strict": True, **MINIMAL_CONFIG, "inference": True},
    )
    assert load_cfg(str(yaml_true)).inference is True

    yaml_false = _write_config(
        tmp_path,
        "strict_true_false.yaml",
        {"strict": True, **MINIMAL_CONFIG, "inference": False},
    )
    assert load_cfg(str(yaml_false)).inference is False
    # The key exists in the YAML, so strict-mode CLI override still applies.
    assert load_cfg(str(yaml_false), inference=True).inference is True


def test_model_loader_init_syncs_inference_flag(monkeypatch):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    calls = []

    def fake_init(
        self,
        cfg,
        tokenizer,
        *,
        processor=None,
        inference=False,
        reference_model=False,
        **kwargs,
    ):
        calls.append(inference)

    monkeypatch.setattr(model_mod.ModelLoader, "__init__", fake_init)
    npu_patches.install_patches()
    wrapped = model_mod.ModelLoader.__init__
    assert wrapped is not fake_init
    assert npu_patches._ORIGINALS["ModelLoader.__init__"][2] is fake_init

    cfg = SimpleNamespace(inference=False)
    wrapped(SimpleNamespace(), cfg, object(), inference=True)
    assert cfg.inference is True
    assert calls[-1] is True

    dict_cfg = {"inference": False}
    wrapped(SimpleNamespace(), dict_cfg, object(), inference=True)
    assert dict_cfg["inference"] is True

    training_cfg = SimpleNamespace(inference=False, adapter="lora")
    wrapped(SimpleNamespace(), training_cfg, object(), inference=False)
    assert training_cfg.inference is False

    monkeypatch.setattr(npu_device, "is_npu_active", lambda: False)
    inactive_cfg = SimpleNamespace(inference=False)
    wrapped(SimpleNamespace(), inactive_cfg, object(), inference=True)
    assert inactive_cfg.inference is False

    npu_patches.uninstall_patches()
    assert model_mod.ModelLoader.__init__ is fake_init


# ---------------------------------------------------------------------------
# Example configs pass schema + plugin gate
# ---------------------------------------------------------------------------


def test_load_cfg_strict_cli_inference_without_yaml_field(
    monkeypatch, tmp_path, npu_plugin_discoverable
):
    _activate_npu(monkeypatch)
    _isolate_load_cfg(monkeypatch)
    from axolotl.cli.config import load_cfg

    no_adapter = {k: v for k, v in MINIMAL_CONFIG.items() if k != "adapter"}
    for name, cfg in (
        ("strict_no_inference_base.yaml", no_adapter),
        ("strict_no_inference_lora.yaml", MINIMAL_CONFIG),
    ):
        path = _write_config(tmp_path, name, {"strict": True, **cfg})
        loaded = load_cfg(str(path), inference=True)
        assert loaded.adapter == cfg.get("adapter")


def test_model_loader_rejects_training_without_adapter(monkeypatch):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    def fake_init(
        self,
        cfg,
        tokenizer,
        *,
        processor=None,
        inference=False,
        reference_model=False,
        **kwargs,
    ):
        return None

    monkeypatch.setattr(model_mod.ModelLoader, "__init__", fake_init)
    npu_patches.install_patches()
    wrapped = model_mod.ModelLoader.__init__

    training_cfg = {"inference": False}
    with pytest.raises(NotImplementedError, match="adapter"):
        wrapped(SimpleNamespace(), training_cfg, object(), inference=False)

    inference_cfg = {"inference": False}
    wrapped(SimpleNamespace(), inference_cfg, object(), inference=True)
    assert inference_cfg["inference"] is True

    attr_inference_cfg = SimpleNamespace(inference=False)
    wrapped(SimpleNamespace(), attr_inference_cfg, object(), inference=True)
    assert attr_inference_cfg.inference is True

    npu_patches.uninstall_patches()


def test_model_loader_training_rejects_yaml_inference_true_without_adapter(monkeypatch):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    def fake_init(
        self,
        cfg,
        tokenizer,
        *,
        processor=None,
        inference=False,
        reference_model=False,
        **kwargs,
    ):
        return None

    monkeypatch.setattr(model_mod.ModelLoader, "__init__", fake_init)
    npu_patches.install_patches()
    wrapped = model_mod.ModelLoader.__init__

    mapping_cfg = {"inference": True, "strict": False}
    with pytest.raises(NotImplementedError, match="adapter"):
        wrapped(SimpleNamespace(), mapping_cfg, object(), inference=False)
    assert mapping_cfg["inference"] is False

    attr_cfg = SimpleNamespace(inference=True, strict=True)
    with pytest.raises(NotImplementedError, match="adapter"):
        wrapped(SimpleNamespace(), attr_cfg, object())
    assert attr_cfg.inference is False

    npu_patches.uninstall_patches()


def test_model_loader_training_overrides_yaml_inference_and_keeps_adapter_trainable(
    monkeypatch,
):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    init_calls = []

    def fake_init(
        self,
        cfg,
        tokenizer,
        *,
        processor=None,
        inference=False,
        reference_model=False,
        **kwargs,
    ):
        init_calls.append(inference)

    adapter_calls = []
    frozen_flags = []

    class FakeAdapterModel:
        def requires_grad_(self, flag):
            frozen_flags.append(flag)
            return self

    def fake_load_adapter(model, cfg, adapter, inference=False, config_only=False):
        adapter_calls.append(inference)
        return (FakeAdapterModel(), None)

    monkeypatch.setattr(model_mod.ModelLoader, "__init__", fake_init)
    monkeypatch.setattr(model_mod, "load_adapter", fake_load_adapter)
    npu_patches.install_patches()
    wrapped_init = model_mod.ModelLoader.__init__
    wrapped_load_adapter = model_mod.load_adapter
    assert wrapped_init is not fake_init
    assert wrapped_load_adapter is not fake_load_adapter

    mapping_cfg = {"inference": True, "adapter": "lora"}
    wrapped_init(SimpleNamespace(), mapping_cfg, object(), inference=False)
    assert mapping_cfg["inference"] is False
    assert init_calls[-1] is False

    attr_cfg = SimpleNamespace(inference=True, adapter="lora")
    wrapped_init(SimpleNamespace(), attr_cfg, object(), inference=False)
    assert attr_cfg.inference is False
    assert init_calls[-1] is False

    for cfg in (mapping_cfg, attr_cfg):
        result = wrapped_load_adapter(object(), cfg, "lora")
        assert isinstance(result[0], FakeAdapterModel)
        assert adapter_calls[-1] is False
        assert frozen_flags == []

    npu_patches.uninstall_patches()


def test_model_loader_string_inference_false_is_treated_as_training(monkeypatch):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    def fake_init(
        self,
        cfg,
        tokenizer,
        *,
        processor=None,
        inference=False,
        reference_model=False,
        **kwargs,
    ):
        return None

    monkeypatch.setattr(model_mod.ModelLoader, "__init__", fake_init)
    npu_patches.install_patches()
    wrapped = model_mod.ModelLoader.__init__

    no_adapter_cfg = {"inference": True}
    with pytest.raises(NotImplementedError, match="adapter"):
        wrapped(SimpleNamespace(), no_adapter_cfg, object(), inference="false")
    assert no_adapter_cfg["inference"] is False

    attr_no_adapter_cfg = SimpleNamespace(inference=True)
    with pytest.raises(NotImplementedError, match="adapter"):
        wrapped(SimpleNamespace(), attr_no_adapter_cfg, object(), inference="false")
    assert attr_no_adapter_cfg.inference is False

    lora_cfg = {"inference": True, "adapter": "lora"}
    wrapped(SimpleNamespace(), lora_cfg, object(), inference="false")
    assert lora_cfg["inference"] is False

    attr_lora_cfg = SimpleNamespace(inference=True, adapter="lora")
    wrapped(SimpleNamespace(), attr_lora_cfg, object(), inference="false")
    assert attr_lora_cfg.inference is False

    npu_patches.uninstall_patches()


def test_model_loader_string_inference_true_is_treated_as_inference(monkeypatch):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    def fake_init(
        self,
        cfg,
        tokenizer,
        *,
        processor=None,
        inference=False,
        reference_model=False,
        **kwargs,
    ):
        return None

    monkeypatch.setattr(model_mod.ModelLoader, "__init__", fake_init)
    npu_patches.install_patches()
    wrapped = model_mod.ModelLoader.__init__

    mapping_cfg = {"inference": False}
    wrapped(SimpleNamespace(), mapping_cfg, object(), inference="true")
    assert mapping_cfg["inference"] is True

    attr_cfg = SimpleNamespace(inference=False)
    wrapped(SimpleNamespace(), attr_cfg, object(), inference="true")
    assert attr_cfg.inference is True

    npu_patches.uninstall_patches()


def test_model_loader_training_fail_closed_when_cfg_inference_cannot_be_normalized(
    monkeypatch,
):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    def fake_init(
        self,
        cfg,
        tokenizer,
        *,
        processor=None,
        inference=False,
        reference_model=False,
        **kwargs,
    ):
        return None

    monkeypatch.setattr(model_mod.ModelLoader, "__init__", fake_init)
    npu_patches.install_patches()
    wrapped = model_mod.ModelLoader.__init__

    class ReadOnlyInferenceCfg:
        def __init__(self):
            self.adapter = "lora"

        @property
        def inference(self):
            return True

    with pytest.raises(RuntimeError, match=r"normalize cfg\.inference"):
        wrapped(SimpleNamespace(), ReadOnlyInferenceCfg(), object(), inference=False)

    class StaleGetterCfg:
        def __init__(self):
            self.adapter = "lora"
            self.inference = False

        def get(self, key, default=None):
            return {"inference": True, "adapter": "lora"}.get(key, default)

    with pytest.raises(RuntimeError, match=r"normalize cfg\.inference"):
        wrapped(SimpleNamespace(), StaleGetterCfg(), object(), inference=False)

    with pytest.raises(RuntimeError, match=r"normalize cfg\.inference"):
        wrapped(SimpleNamespace(), None, object(), inference=False)

    npu_patches.uninstall_patches()


def test_qwen2_inference_example_yaml_passes_load_cfg(
    monkeypatch, npu_plugin_discoverable
):
    _activate_npu(monkeypatch)
    _isolate_load_cfg(monkeypatch)
    from axolotl.cli.config import load_cfg

    raw = yaml.safe_load(EXAMPLE_INFERENCE.read_text(encoding="utf-8"))
    for key in (
        "base_model",
        "output_dir",
        "sequence_len",
        "max_new_tokens",
        "bf16",
        "tf32",
        "attn_implementation",
        "dataloader_pin_memory",
    ):
        assert key in raw, key
    assert raw["bf16"] == "auto"
    assert raw["tf32"] is False
    assert raw["attn_implementation"] == "sdpa"
    assert raw["dataloader_pin_memory"] is False
    assert not any(key == "adapter" or key.startswith("lora_") for key in raw), (
        f"inference example must not define adapter/lora fields: {sorted(raw)}"
    )

    cfg = load_cfg(str(EXAMPLE_INFERENCE))
    assert cfg.inference is True
    assert cfg.adapter is None
    assert cfg.lora_model_dir is None
    assert cfg.attn_implementation == "sdpa"
    assert cfg.tf32 is False
    assert cfg.dataloader_pin_memory is False
    assert cfg.base_model == raw["base_model"]
    assert cfg.output_dir == raw["output_dir"]
    assert cfg.sequence_len == raw["sequence_len"]


def test_qwen2_lora_sft_example_passes_load_cfg_for_inference(
    monkeypatch, tmp_path, npu_plugin_discoverable
):
    _activate_npu(monkeypatch)
    _isolate_load_cfg(monkeypatch)
    from axolotl.cli.config import load_cfg

    adapter_dir = tmp_path / "adapter"
    cfg = load_cfg(
        str(EXAMPLE_LORA_SFT),
        inference=True,
        lora_model_dir=str(adapter_dir),
    )
    assert cfg.inference is True
    assert cfg.adapter == "lora"
    assert cfg.lora_model_dir == str(adapter_dir)
    assert cfg.attn_implementation == "sdpa"

    training_cfg = load_cfg(str(EXAMPLE_LORA_SFT))
    assert training_cfg.inference is False


# ---------------------------------------------------------------------------
# load_adapter wrapper (single patch point)
# ---------------------------------------------------------------------------


def _install_adapter_recorder(monkeypatch):
    import axolotl.loaders.model as model_mod

    calls: list[dict] = []

    def fake_load_adapter(model, cfg, adapter, inference=False, config_only=False):
        calls.append(
            {
                "model": model,
                "cfg": cfg,
                "adapter": adapter,
                "inference": inference,
                "config_only": config_only,
            }
        )
        if getattr(fake_load_adapter, "raise_error", None) is not None:
            raise fake_load_adapter.raise_error
        return ("loaded", adapter), None

    monkeypatch.setattr(model_mod, "load_adapter", fake_load_adapter)
    return model_mod, fake_load_adapter, calls


def test_model_adapter_patch_forwards_cfg_inference_and_respects_explicit(
    monkeypatch,
):
    _activate_npu(monkeypatch)
    model_mod, fake, calls = _install_adapter_recorder(monkeypatch)
    model = object()
    true_cfg = SimpleNamespace(inference=True)
    false_cfg = SimpleNamespace(inference=False)

    npu_patches.install_patches()
    wrapped = model_mod.load_adapter
    assert wrapped is not fake
    assert getattr(wrapped, "__axolotl_npu_wrapped__", False)
    assert npu_patches._ORIGINALS["model.load_adapter"][2] is fake

    # Omitted inference derives from cfg.
    assert wrapped(model, true_cfg, "lora") == (("loaded", "lora"), None)
    assert calls[-1]["inference"] is True
    assert calls[-1]["config_only"] is False

    wrapped(model, false_cfg, "lora")
    assert calls[-1]["inference"] is False

    # Mapping and missing-field fallbacks.
    wrapped(model, {"inference": True}, "lora")
    assert calls[-1]["inference"] is True
    wrapped(model, SimpleNamespace(), "lora")
    assert calls[-1]["inference"] is False

    # Explicit inference=False + config_only=True (DPO reference) is untouched.
    wrapped(model, true_cfg, "lora", inference=False, config_only=True)
    assert calls[-1]["inference"] is False
    assert calls[-1]["config_only"] is True

    # Positional arguments follow upstream order (inference, config_only).
    wrapped(model, true_cfg, "lora", False, True)
    assert calls[-1]["inference"] is False
    assert calls[-1]["config_only"] is True

    # config_only passed alone preserves cfg-derived inference.
    wrapped(model, true_cfg, "lora", config_only=True)
    assert calls[-1]["inference"] is True
    assert calls[-1]["config_only"] is True

    # Explicit inference=True wins over cfg.inference=False.
    wrapped(model, false_cfg, "lora", inference=True)
    assert calls[-1]["inference"] is True

    # Exceptions propagate unchanged.
    fake.raise_error = ValueError("adapter failure")
    with pytest.raises(ValueError, match="adapter failure"):
        wrapped(model, true_cfg, "lora")


def test_model_adapter_patch_freezes_loaded_inference_adapter(monkeypatch):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    frozen_flags = []

    class FakeAdapterModel:
        def requires_grad_(self, flag):
            frozen_flags.append(flag)
            return self

    fake_model = FakeAdapterModel()

    def fake_adapter(model, cfg, adapter, inference=False, config_only=False):
        return (fake_model, None)

    monkeypatch.setattr(model_mod, "load_adapter", fake_adapter)
    npu_patches.install_patches()
    wrapped = model_mod.load_adapter

    wrapped(object(), SimpleNamespace(inference=True), "lora")
    assert frozen_flags == [False]

    frozen_flags.clear()
    wrapped(object(), SimpleNamespace(inference=True), "lora", inference=False)
    assert frozen_flags == []

    frozen_flags.clear()
    wrapped(
        object(),
        SimpleNamespace(inference=True),
        "lora",
        inference=True,
        config_only=True,
    )
    assert frozen_flags == []

    monkeypatch.setattr(npu_device, "is_npu_active", lambda: False)
    frozen_flags.clear()
    wrapped(object(), SimpleNamespace(inference=True), "lora")
    assert frozen_flags == []


def test_model_adapter_patch_freeze_failure_is_fail_closed(monkeypatch):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    class BrokenAdapterModel:
        def requires_grad_(self, flag):
            raise RuntimeError("freeze failed")

    def fake_adapter(model, cfg, adapter, inference=False, config_only=False):
        return (BrokenAdapterModel(), None)

    monkeypatch.setattr(model_mod, "load_adapter", fake_adapter)
    npu_patches.install_patches()
    wrapped = model_mod.load_adapter

    with pytest.raises(
        RuntimeError,
        match=r"Could not freeze NPU inference adapter parameters.*freeze failed",
    ):
        wrapped(object(), SimpleNamespace(inference=True), "lora")

    with pytest.raises(
        RuntimeError,
        match=r"Could not freeze NPU inference adapter parameters.*freeze failed",
    ):
        npu_patches._freeze_inference_adapter_result(BrokenAdapterModel())


def test_model_adapter_patch_delegates_inactive_and_restores(monkeypatch):
    _activate_npu(monkeypatch)
    model_mod, fake, calls = _install_adapter_recorder(monkeypatch)
    model = object()
    cfg = SimpleNamespace(inference=True)

    npu_patches.install_patches()
    wrapped = model_mod.load_adapter

    # Repeated install is idempotent and keeps the same wrapper/original.
    npu_patches.install_patches()
    npu_patches._install_model_adapter_patch()
    assert model_mod.load_adapter is wrapped
    assert npu_patches._ORIGINALS["model.load_adapter"][2] is fake

    _activate_inactive = lambda: False
    monkeypatch.setattr(npu_device, "is_npu_active", _activate_inactive)
    wrapped(model, cfg, "lora")
    assert calls[-1]["inference"] is False  # delegated original default
    wrapped(model, cfg, "lora", True, True)
    assert calls[-1]["inference"] is True
    assert calls[-1]["config_only"] is True

    npu_patches.uninstall_patches()
    assert model_mod.load_adapter is fake


def test_model_adapter_patch_is_required_and_rolls_back(monkeypatch):
    _activate_npu(monkeypatch)
    import axolotl.loaders.model as model_mod

    original_gpu = __import__(
        "axolotl.cli.config", fromlist=["gpu_capabilities"]
    ).gpu_capabilities
    monkeypatch.setattr(npu_patches, "_install_model_adapter_patch", lambda: None)

    with pytest.raises(RuntimeError, match="model.load_adapter"):
        npu_patches.install_patches()

    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}
    import axolotl.cli.config as cli_config

    assert cli_config.gpu_capabilities is original_gpu
    assert not hasattr(model_mod.load_adapter, "__axolotl_npu_wrapped__")


# ---------------------------------------------------------------------------
# check_finite_logits.py diagnostic script
# ---------------------------------------------------------------------------


@pytest.fixture
def script_module():
    spec = importlib.util.spec_from_file_location(
        "check_finite_logits", CHECK_FINITE_LOGITS
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _fake_loader(monkeypatch, script_module, logits: torch.Tensor):
    calls: dict = {}

    def fake_load_cfg(config, **kwargs):
        calls["load_cfg"] = (config, kwargs)
        return SimpleNamespace(
            base_model="fake/base-model",
            device="cpu",
            torch_dtype=torch.float32,
            inference=kwargs.get("inference"),
        )

    class FakeModel:
        def to(self, device, dtype=None):
            calls["to"] = (device, dtype)
            return self

        def eval(self):
            calls["eval"] = True
            return self

        def __call__(self, **kwargs):
            calls["model_kwargs"] = kwargs
            return SimpleNamespace(logits=logits)

    class FakeTokenizer:
        def __call__(self, prompt, return_tensors=None):
            calls["tokenizer"] = (prompt, return_tensors)
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    def fake_load_model_and_tokenizer(*, cfg, inference=False):
        calls["loader"] = (cfg, inference)
        return FakeModel(), FakeTokenizer(), None

    monkeypatch.setattr("axolotl.cli.config.load_cfg", fake_load_cfg, raising=False)
    monkeypatch.setattr(
        "axolotl.cli.utils.load_model_and_tokenizer",
        fake_load_model_and_tokenizer,
        raising=False,
    )
    monkeypatch.setattr(script_module, "_plugin_active", lambda: True)
    return calls


def test_check_finite_logits_arg_parsing(script_module):
    parsed = script_module.parse_args(["--config", "cfg.yaml"])
    assert parsed.config == "cfg.yaml"
    assert parsed.model is None
    assert parsed.prompt == script_module.DEFAULT_PROMPT

    parsed_override = script_module.parse_args(
        ["--config", "cfg.yaml", "--model", "fake/model", "--prompt", "hi"]
    )
    assert parsed_override.model == "fake/model"
    assert parsed_override.prompt == "hi"

    with pytest.raises(SystemExit) as excinfo:
        script_module.parse_args([])
    assert excinfo.value.code == 2


def test_check_finite_logits_success_uses_official_path(
    monkeypatch, capsys, script_module
):
    logits = torch.ones((1, 3, 4))
    calls = _fake_loader(monkeypatch, script_module, logits)

    status = script_module.main(["--config", "cfg.yaml"])
    assert status == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert set(
        (
            "config",
            "model",
            "device",
            "logits_finite",
            "shape",
            "plugin_active",
            "timestamp",
        )
    ).issubset(payload)
    assert payload["config"] == "cfg.yaml"
    assert payload["model"] == "fake/base-model"
    assert payload["device"] == "cpu"
    assert payload["logits_finite"] is True
    assert payload["shape"] == [1, 3, 4]
    assert payload["plugin_active"] is True
    assert isinstance(payload["timestamp"], str) and payload["timestamp"]

    # Both load_cfg and the official loader were invoked with inference=True.
    assert calls["load_cfg"] == ("cfg.yaml", {"inference": True})
    assert calls["loader"][1] is True
    assert calls["loader"][0].base_model == "fake/base-model"


def test_check_finite_logits_non_finite_logits_reports_false_and_fails(
    monkeypatch, capsys, script_module
):
    logits = torch.tensor([[[1.0, float("nan"), float("inf")]]])
    _fake_loader(monkeypatch, script_module, logits)

    status = script_module.main(["--config", "cfg.yaml"])
    assert status != 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["logits_finite"] is False
    assert payload["shape"] == [1, 1, 3]


def test_check_finite_logits_missing_plugin_active_fails(
    monkeypatch, capsys, script_module
):
    loader_called = []

    def fake_load_cfg(config, **kwargs):
        return SimpleNamespace(
            base_model="fake/base-model",
            device="cpu",
            torch_dtype=torch.float32,
            inference=kwargs.get("inference"),
        )

    monkeypatch.setattr("axolotl.cli.config.load_cfg", fake_load_cfg, raising=False)
    monkeypatch.setattr(
        "axolotl.cli.utils.load_model_and_tokenizer",
        lambda **kwargs: loader_called.append(kwargs),
        raising=False,
    )
    monkeypatch.setattr(script_module, "_plugin_active", lambda: False)

    status = script_module.main(["--config", "cfg.yaml"])
    assert status != 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["plugin_active"] is False
    assert payload["logits_finite"] is None
    assert payload["shape"] is None
    assert "error" in payload
    assert loader_called == []


def test_check_finite_logits_load_failure_is_nonzero_with_json(
    monkeypatch, capsys, script_module
):
    def failing_load_cfg(config, **kwargs):
        raise FileNotFoundError(f"missing config: {config}")

    monkeypatch.setattr("axolotl.cli.config.load_cfg", failing_load_cfg, raising=False)
    monkeypatch.setattr(script_module, "_plugin_active", lambda: False)

    status = script_module.main(["--config", "missing.yaml", "--model", "m/x"])
    assert status != 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["config"] == "missing.yaml"
    assert payload["model"] == "m/x"
    assert payload["device"] is None
    assert payload["logits_finite"] is None
    assert payload["shape"] is None
    assert "FileNotFoundError" in payload["error"]
