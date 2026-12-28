"""Tests for runtime patches: idempotency, active behavior and inactive delegation."""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from axolotl_npu import device as npu_device, patches as npu_patches


def _set_active(monkeypatch, active: bool) -> None:
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: active)
    if active:
        monkeypatch.setattr(npu_device, "validate_device_family", lambda: "Ascend910B3")


@pytest.mark.parametrize(
    "value",
    ["", "   ", "false", "False", "none", "null", "0", "no", "off", " OFF "],
)
def test_cfg_enabled_unified_falsey_string_tokens(value):
    assert npu_patches._cfg_enabled(value) is False


@pytest.mark.parametrize("value", [True, "true", "True", "1", "yes", "on", "auto"])
def test_cfg_enabled_truthy_tokens(value):
    assert npu_patches._cfg_enabled(value) is True


def test_install_patches_validates_device_family_when_active(monkeypatch):
    calls = []
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(
        npu_device,
        "validate_device_family",
        lambda: calls.append("validate") or "Ascend910B3",
    )
    monkeypatch.setattr(npu_patches, "_precheck_steps", lambda cfg: {})
    npu_patches.install_patches()
    assert calls == ["validate"]


def test_install_patches_skips_device_family_validation_when_inactive(monkeypatch):
    calls = []
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: False)
    monkeypatch.setattr(
        npu_device,
        "validate_device_family",
        lambda: calls.append("validate") or None,
    )
    npu_patches.install_patches()
    assert calls == []


def test_install_patches_skips_when_device_validation_inactive(monkeypatch):
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(npu_device, "validate_device_family", lambda: None)
    monkeypatch.setattr(
        npu_patches,
        "_precheck_steps",
        lambda cfg: pytest.fail("precheck must not run for inactive device"),
    )
    npu_patches.install_patches()
    assert npu_patches._INSTALLED is False


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_install_patches_is_idempotent(monkeypatch):
    _set_active(monkeypatch, True)
    import axolotl.cli.config as cli_config
    import axolotl.loaders.model as model_mod

    original_gpu = cli_config.gpu_capabilities
    original_device_map = model_mod.ModelLoader._set_device_map_config

    npu_patches.install_patches()
    gpu_after_first = cli_config.gpu_capabilities
    device_map_after_first = model_mod.ModelLoader._set_device_map_config

    npu_patches.install_patches()
    assert cli_config.gpu_capabilities is gpu_after_first
    assert model_mod.ModelLoader._set_device_map_config is device_map_after_first
    assert gpu_after_first is not original_gpu
    assert device_map_after_first is not original_device_map
    assert getattr(gpu_after_first, "__axolotl_npu_wrapped__", False)
    assert getattr(gpu_after_first, "__axolotl_npu_original__", None) is original_gpu


def test_patches_not_installed_when_inactive(monkeypatch):
    _set_active(monkeypatch, False)
    import axolotl.utils.schemas.validation as validation_mod
    from axolotl.utils.schemas.validation import SystemValidationMixin

    original = validation_mod.is_torch_npu_available
    original_descriptor = SystemValidationMixin.__dict__["check_npu_config"]
    npu_patches.install_patches()
    assert validation_mod.is_torch_npu_available is original
    assert SystemValidationMixin.__dict__["check_npu_config"] is original_descriptor
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}


def test_install_patches_rolls_back_when_step_raises(monkeypatch):
    _set_active(monkeypatch, True)
    import axolotl.cli.config as cli_config

    original_gpu_capabilities = cli_config.gpu_capabilities

    def _boom():
        raise RuntimeError("simulated install failure")

    monkeypatch.setattr(npu_patches, "_install_model_loader_patches", _boom)

    with pytest.raises(RuntimeError, match="simulated install failure"):
        npu_patches.install_patches()

    assert cli_config.gpu_capabilities is original_gpu_capabilities
    assert npu_patches._ORIGINALS == {}
    assert npu_patches._INSTALLED is False


def test_install_patches_rolls_back_when_required_key_missing(monkeypatch):
    _set_active(monkeypatch, True)
    monkeypatch.setattr(npu_patches, "_install_capabilities_patch", lambda: None)

    with pytest.raises(RuntimeError, match="required patch keys"):
        npu_patches.install_patches()

    assert npu_patches._ORIGINALS == {}
    assert npu_patches._INSTALLED is False


def test_optional_patch_failure_is_skipped_and_rolled_back(monkeypatch, caplog):
    _set_active(monkeypatch, True)
    import axolotl.cli.config as cli_config
    import axolotl.monkeypatch.loss.chunked as chunked_mod

    original_chunked = chunked_mod._build_chunked_ce_loss_fn
    original_gpu = cli_config.gpu_capabilities

    def _partial_optional_failure():
        # Register a partial key first, then fail: the whole step must roll back.
        npu_patches._replace_attr(
            chunked_mod,
            "_build_chunked_ce_loss_fn",
            lambda *a, **k: "partial",
            "chunked._build_chunked_ce_loss_fn",
        )
        raise RuntimeError("optional chunked failure")

    monkeypatch.setattr(
        npu_patches, "_install_chunked_loss_patch", _partial_optional_failure
    )

    with caplog.at_level("WARNING", logger="axolotl_npu.patches"):
        npu_patches.install_patches()

    assert npu_patches._INSTALLED is True
    assert "_install_chunked_loss_patch" in npu_patches.get_skipped_patches()
    assert npu_patches._SKIPPED_PATCHES == ["_install_chunked_loss_patch"]
    assert "optional chunked failure" in caplog.text
    # The partially modified optional key was rolled back.
    assert chunked_mod._build_chunked_ce_loss_fn is original_chunked
    assert "chunked._build_chunked_ce_loss_fn" not in npu_patches._ORIGINALS
    # Required patches before and after the optional step still installed.
    assert cli_config.gpu_capabilities is not original_gpu
    assert "lora.LoRA_Embedding.backward" in npu_patches._ORIGINALS


def test_required_p2p_patch_failure_aborts_and_rolls_back(monkeypatch):
    _set_active(monkeypatch, True)
    import axolotl.utils.environment as env_mod

    original_env = env_mod.check_cuda_p2p_ib_support

    def _partial_required_failure():
        npu_patches._replace_attr(
            env_mod,
            "check_cuda_p2p_ib_support",
            lambda *a, **k: True,
            "env.check_cuda_p2p_ib_support",
        )
        raise RuntimeError("p2p probe requires NPU context")

    monkeypatch.setattr(npu_patches, "_install_p2p_patches", _partial_required_failure)

    with pytest.raises(RuntimeError, match="p2p"):
        npu_patches.install_patches()

    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}
    assert npu_patches._SKIPPED_PATCHES == []
    assert env_mod.check_cuda_p2p_ib_support is original_env


def test_required_p2p_patch_missing_keys_aborts(monkeypatch):
    _set_active(monkeypatch, True)
    import axolotl.utils.environment as env_mod

    original_env = env_mod.check_cuda_p2p_ib_support
    monkeypatch.setattr(npu_patches, "_install_p2p_patches", lambda: None)

    with pytest.raises(
        RuntimeError, match="required patch keys.*env.check_cuda_p2p_ib_support"
    ):
        npu_patches.install_patches()

    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}
    assert npu_patches._SKIPPED_PATCHES == []
    assert env_mod.check_cuda_p2p_ib_support is original_env


def test_optional_missing_keys_are_skipped_without_breaking_install(
    monkeypatch, caplog
):
    _set_active(monkeypatch, True)
    monkeypatch.setattr(npu_patches, "_install_chunked_loss_patch", lambda: None)

    with caplog.at_level("WARNING", logger="axolotl_npu.patches"):
        npu_patches.install_patches()

    assert npu_patches._INSTALLED is True
    assert npu_patches.get_skipped_patches() == ["_install_chunked_loss_patch"]
    assert "optional patch step" in caplog.text
    assert "validation.lora_kernels_auto_enable" in npu_patches._ORIGINALS
    assert "lora.LoRA_Embedding.backward" in npu_patches._ORIGINALS


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


def test_gpu_capabilities_active_returns_npu_caps(monkeypatch):
    _set_active(monkeypatch, True)
    import axolotl.cli.config as cli_config

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        raising=False,
    )
    npu_patches.install_patches()

    caps, env_caps = cli_config.gpu_capabilities()
    assert caps == {
        "bf16": True,
        "fp8": False,
        "tf32": False,
        "n_gpu": 1,
        "compute_capability": None,
    }
    assert "torch_version" in env_caps
    assert cli_config.compute_supports_fp8() is False


def test_gpu_capabilities_delegates_when_inactive(monkeypatch):
    import axolotl.cli.config as cli_config

    sentinel = ({"sentinel": True}, {"torch_version": "sentinel"})
    monkeypatch.setattr(cli_config, "gpu_capabilities", lambda: sentinel)
    monkeypatch.setattr(cli_config, "compute_supports_fp8", lambda: True)
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    _set_active(monkeypatch, False)
    assert cli_config.gpu_capabilities() is sentinel
    assert cli_config.compute_supports_fp8() is True


# ---------------------------------------------------------------------------
# ModelLoader / PatchManager
# ---------------------------------------------------------------------------


def test_model_loader_device_map_uses_local_rank(monkeypatch):
    import axolotl.loaders.model as model_mod

    model_loader = model_mod.ModelLoader
    calls = []

    def fake_original(self):
        calls.append("orig")
        self.model_kwargs["device_map"] = "npu:0"

    monkeypatch.setattr(model_loader, "_set_device_map_config", fake_original)
    _set_active(monkeypatch, True)
    monkeypatch.setenv("LOCAL_RANK", "3")
    npu_patches.install_patches()

    loader = SimpleNamespace(model_kwargs={})
    model_loader._set_device_map_config(loader)
    assert calls == ["orig"]
    assert loader.model_kwargs["device_map"] == "npu:3"

    # Non-npu device maps and dict (FSDP) maps are untouched.
    dict_loader = SimpleNamespace(model_kwargs={"device_map": {"npu": 0}})
    npu_patches._fix_npu_device_map(dict_loader)
    assert dict_loader.model_kwargs["device_map"] == {"npu": 0}

    _set_active(monkeypatch, False)
    monkeypatch.setenv("LOCAL_RANK", "5")
    loader2 = SimpleNamespace(model_kwargs={})
    model_loader._set_device_map_config(loader2)
    assert loader2.model_kwargs["device_map"] == "npu:0"


def test_model_loader_attention_is_strict_without_fallback(monkeypatch):
    import axolotl.loaders.model as model_mod

    assert not hasattr(npu_patches, "_fallback_npu_attention")

    model_loader = model_mod.ModelLoader
    calls = []

    def fake_original(self):
        calls.append(getattr(self.cfg, "attn_implementation", None))

    monkeypatch.setattr(model_loader, "_set_attention_config", fake_original)
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    # Valid values pass through unchanged.
    for impl in (None, "sdpa", "eager"):
        cfg = SimpleNamespace(attn_implementation=impl)
        model_loader._set_attention_config(SimpleNamespace(cfg=cfg))
        assert cfg.attn_implementation == impl
    assert calls == [None, "sdpa", "eager"]

    # Invalid values raise instead of being silently rewritten to sdpa.
    for bad_impl in ("flash_attention_2", "", "   ", "bogus"):
        cfg = SimpleNamespace(attn_implementation=bad_impl)
        with pytest.raises(NotImplementedError, match="attn_implementation"):
            model_loader._set_attention_config(SimpleNamespace(cfg=cfg))
        assert cfg.attn_implementation == bad_impl
    assert calls == [None, "sdpa", "eager"]

    # Supported legacy flag alone is canonicalized by the shared gate.
    cfg_legacy = SimpleNamespace(sdp_attention=True)
    model_loader._set_attention_config(SimpleNamespace(cfg=cfg_legacy))
    assert cfg_legacy.attn_implementation == "sdpa"
    assert not hasattr(cfg_legacy, "sdp_attention")
    assert calls[-1] == "sdpa"

    # Unsupported legacy backends are rejected even when attn is unset.
    cfg_flash = SimpleNamespace(attn_implementation=None, flash_attention=True)
    with pytest.raises(NotImplementedError, match="flash_attention"):
        model_loader._set_attention_config(SimpleNamespace(cfg=cfg_flash))

    # Inactive hosts delegate untouched.
    _set_active(monkeypatch, False)
    cfg_inactive = SimpleNamespace(attn_implementation="flash_attention_2")
    model_loader._set_attention_config(SimpleNamespace(cfg=cfg_inactive))
    assert cfg_inactive.attn_implementation == "flash_attention_2"
    assert calls[-1] == "flash_attention_2"


def test_patch_manager_skips_attention_hijack_on_npu(monkeypatch):
    import axolotl.loaders.patch_manager as pm_mod

    calls = []

    def fake_original(self):
        calls.append("orig")

    monkeypatch.setattr(pm_mod.PatchManager, "_patch_attention", fake_original)
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    pm_mod.PatchManager._patch_attention(SimpleNamespace())
    assert calls == []

    _set_active(monkeypatch, False)
    pm_mod.PatchManager._patch_attention(SimpleNamespace())
    assert calls == ["orig"]


def test_embedding_only_lora_kernel_still_patches_model(monkeypatch):
    from peft import PeftModel

    import axolotl.loaders.patch_manager as pm_mod
    import axolotl.monkeypatch.lora_kernels as lora_kernels_mod

    calls = []

    def fake_original(self, model):
        calls.append("orig")

    def fake_apply_lora_kernel_patches(model, cfg):
        calls.append(("apply", cfg.lora_embedding_kernel))
        return model

    monkeypatch.setattr(pm_mod.PatchManager, "_apply_lora_kernel_patch", fake_original)
    monkeypatch.setattr(pm_mod, "rl_trainer_builds_adapter", lambda cfg: False)
    monkeypatch.setattr(
        lora_kernels_mod, "apply_lora_kernel_patches", fake_apply_lora_kernel_patches
    )
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    cfg = SimpleNamespace(
        lora_embedding_kernel=True,
        lora_mlp_kernel=False,
        lora_qkv_kernel=False,
        lora_o_kernel=False,
    )
    model = PeftModel.__new__(PeftModel)
    pm_mod.PatchManager._apply_lora_kernel_patch(SimpleNamespace(cfg=cfg), model)
    assert calls == [("apply", True)]

    cfg.lora_mlp_kernel = True
    pm_mod.PatchManager._apply_lora_kernel_patch(SimpleNamespace(cfg=cfg), model)
    assert calls[-1] == "orig"

    _set_active(monkeypatch, False)
    pm_mod.PatchManager._apply_lora_kernel_patch(SimpleNamespace(cfg=cfg), model)
    assert calls[-1] == "orig"


def test_embedding_only_lora_kernel_non_peft_model_noops_and_rl_defers(
    monkeypatch, caplog
):
    import axolotl.loaders.patch_manager as pm_mod
    from axolotl.utils.schemas.enums import RLType

    _set_active(monkeypatch, True)
    npu_patches.install_patches()
    cfg = SimpleNamespace(
        adapter=None,
        rl=None,
        lora_embedding_kernel=True,
        lora_mlp_kernel=False,
        lora_qkv_kernel=False,
        lora_o_kernel=False,
    )
    model = object()

    # Real (unmocked) apply_lora_kernel_patches raises TypeError for non-PEFT
    # models; the NPU wrapper must keep upstream's no-op behavior here.
    with caplog.at_level("DEBUG", logger="axolotl_npu.patches"):
        assert (
            pm_mod.PatchManager._apply_lora_kernel_patch(
                SimpleNamespace(cfg=cfg), model
            )
            is None
        )
    assert "Skipping fused LoRA embedding kernel patch" in caplog.text

    # DPO/IPO/KTO adapter training still defers to the RL trainer build hook.
    cfg.adapter = "lora"
    cfg.rl = RLType.DPO
    caplog.clear()
    with caplog.at_level("INFO", logger="axolotl_npu.patches"):
        assert (
            pm_mod.PatchManager._apply_lora_kernel_patch(
                SimpleNamespace(cfg=cfg), model
            )
            is None
        )
    assert "Deferring the fused LoRA embedding kernel patch" in caplog.text


def test_rl_builder_applies_embedding_only_kernel_on_npu(monkeypatch):
    from peft import PeftModel

    import axolotl.core.builders.rl as rl_mod
    import axolotl.loaders.patch_manager as pm_mod
    import axolotl.monkeypatch.lora_kernels as lora_kernels_mod

    calls = []

    def fake_original_hook(self, trainer):
        calls.append("orig")
        return trainer

    def fake_apply(model, cfg):
        calls.append(("apply_embedding", model, cfg.lora_embedding_kernel))
        return model

    monkeypatch.setattr(
        rl_mod.HFRLTrainerBuilder, "hook_post_create_trainer", fake_original_hook
    )
    monkeypatch.setattr(lora_kernels_mod, "apply_lora_kernel_patches", fake_apply)
    monkeypatch.setattr(pm_mod, "rl_trainer_builds_adapter", lambda cfg: True)
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    model = PeftModel.__new__(PeftModel)
    cfg = SimpleNamespace(
        lora_embedding_kernel=True,
        lora_mlp_kernel=False,
        lora_qkv_kernel=False,
        lora_o_kernel=False,
    )
    trainer = SimpleNamespace(model=model)
    result = rl_mod.HFRLTrainerBuilder.hook_post_create_trainer(
        SimpleNamespace(cfg=cfg), trainer
    )
    assert result is trainer
    assert calls == ["orig", ("apply_embedding", model, True)]

    # Same trainer is only patched once.
    calls.clear()
    rl_mod.HFRLTrainerBuilder.hook_post_create_trainer(
        SimpleNamespace(cfg=cfg), trainer
    )
    assert calls == ["orig"]

    # When another kernel is enabled, upstream's RL hook owns the patch.
    cfg.lora_mlp_kernel = True
    calls.clear()
    rl_mod.HFRLTrainerBuilder.hook_post_create_trainer(
        SimpleNamespace(cfg=cfg), trainer
    )
    assert calls == ["orig"]

    # No RL adapter / non-PEFT model / embedding disabled: only delegate.
    cfg.lora_mlp_kernel = False
    monkeypatch.setattr(pm_mod, "rl_trainer_builds_adapter", lambda cfg: False)
    calls.clear()
    rl_mod.HFRLTrainerBuilder.hook_post_create_trainer(
        SimpleNamespace(cfg=cfg), trainer
    )
    assert calls == ["orig"]

    monkeypatch.setattr(pm_mod, "rl_trainer_builds_adapter", lambda cfg: True)
    calls.clear()
    rl_mod.HFRLTrainerBuilder.hook_post_create_trainer(
        SimpleNamespace(cfg=cfg), SimpleNamespace(model=object())
    )
    assert calls == ["orig"]

    cfg.lora_embedding_kernel = False
    calls.clear()
    rl_mod.HFRLTrainerBuilder.hook_post_create_trainer(
        SimpleNamespace(cfg=cfg), trainer
    )
    assert calls == ["orig"]

    # Inactive hosts only delegate.
    cfg.lora_embedding_kernel = True
    _set_active(monkeypatch, False)
    calls.clear()
    rl_mod.HFRLTrainerBuilder.hook_post_create_trainer(
        SimpleNamespace(cfg=cfg), trainer
    )
    assert calls == ["orig"]

    npu_patches.uninstall_patches()
    assert rl_mod.HFRLTrainerBuilder.hook_post_create_trainer is fake_original_hook


def test_rl_builder_patch_is_optional_and_rolls_back(monkeypatch):
    import axolotl.core.builders.rl as rl_mod

    original_hook = rl_mod.HFRLTrainerBuilder.hook_post_create_trainer
    _set_active(monkeypatch, True)

    def _partial_rl_failure():
        npu_patches._replace_attr(
            rl_mod.HFRLTrainerBuilder,
            "hook_post_create_trainer",
            lambda self, trainer: trainer,
            "rl_builder.hook_post_create_trainer",
            class_attr=True,
        )
        raise RuntimeError("rl builder unavailable")

    monkeypatch.setattr(npu_patches, "_install_rl_builder_patch", _partial_rl_failure)

    npu_patches.install_patches()

    assert npu_patches._INSTALLED is True
    assert "_install_rl_builder_patch" in npu_patches.get_skipped_patches()
    assert "rl_builder.hook_post_create_trainer" not in npu_patches._ORIGINALS
    assert rl_mod.HFRLTrainerBuilder.hook_post_create_trainer is original_hook


# ---------------------------------------------------------------------------
# Peer-to-peer probing
# ---------------------------------------------------------------------------


def test_check_npu_p2p_support_world_size_one(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    probe = MagicMock()
    set_device = MagicMock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=set_device,
        ),
        raising=False,
    )
    assert npu_patches.check_npu_p2p_support() is True
    probe.assert_not_called()
    set_device.assert_not_called()
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_check_npu_p2p_support_initializes_context_before_probe(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    call_order = []

    def set_device(rank):
        call_order.append(("set_device", rank))

    def probe(local_rank, peer):
        call_order.append(("probe", local_rank, peer))
        return True

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=set_device,
        ),
        raising=False,
    )
    assert npu_patches.check_npu_p2p_support() is True
    assert call_order == [("set_device", 1), ("probe", 1, 2)]
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_check_npu_p2p_support_unsupported_sets_hccl_only(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    probe = MagicMock(return_value=False)
    set_device = MagicMock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=set_device,
        ),
        raising=False,
    )
    assert npu_patches.check_npu_p2p_support() is True
    set_device.assert_called_once_with(0)
    probe.assert_called_once_with(0, 1)
    assert os.environ.get("HCCL_P2P_DISABLE") == "1"
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_check_npu_p2p_support_preserves_preexisting_env(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("HCCL_P2P_DISABLE", "0")
    monkeypatch.setenv("NCCL_P2P_DISABLE", "0")
    probe = MagicMock(return_value=False)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=MagicMock(),
        ),
        raising=False,
    )
    assert npu_patches.check_npu_p2p_support() is True
    assert os.environ["HCCL_P2P_DISABLE"] == "0"
    assert os.environ["NCCL_P2P_DISABLE"] == "0"


def test_check_npu_p2p_support_supported_leaves_env_unset(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "7")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    probe = MagicMock(return_value=True)
    set_device = MagicMock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=set_device,
        ),
        raising=False,
    )
    assert npu_patches.check_npu_p2p_support() is True
    set_device.assert_called_once_with(7)
    probe.assert_called_once_with(7, 6)
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.getenv("NCCL_P2P_DISABLE") is None


@pytest.mark.parametrize(
    "context_error",
    [
        RuntimeError("NPU error 107002: context is empty"),
        RuntimeError("context is empty"),
    ],
)
def test_check_npu_p2p_support_retries_once_on_empty_context_error(
    monkeypatch, context_error
):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    set_device = MagicMock()
    probe = MagicMock(side_effect=[context_error, True])
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=set_device,
        ),
        raising=False,
    )
    assert npu_patches.check_npu_p2p_support() is True
    assert set_device.call_count == 2
    assert probe.call_count == 2
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_check_npu_p2p_support_retry_keeps_real_unsupported(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    probe = MagicMock(side_effect=[RuntimeError("context is empty 107002"), False])
    set_device = MagicMock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=set_device,
        ),
        raising=False,
    )
    assert npu_patches.check_npu_p2p_support() is True
    assert probe.call_count == 2
    assert set_device.call_count == 2
    assert os.environ.get("HCCL_P2P_DISABLE") == "1"
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_check_npu_p2p_support_device_context_manager_fallback(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    events = []

    class _DeviceContext:
        def __init__(self, rank):
            self.rank = rank

        def __enter__(self):
            events.append(("enter", self.rank))
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit", self.rank))
            return False

    attempts = {"count": 0}

    def probe(local_rank, peer):
        events.append(("probe", local_rank, peer))
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("context is empty (107002)")
        return True

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            device=lambda rank: _DeviceContext(rank),
        ),
        raising=False,
    )
    assert npu_patches.check_npu_p2p_support() is True
    assert events == [
        ("enter", 0),
        ("probe", 0, 1),
        ("exit", 0),
        ("enter", 0),
        ("probe", 0, 1),
        ("exit", 0),
    ]
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_check_npu_p2p_support_probe_exception_fails_fast(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("NCCL_P2P_DISABLE", "0")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)

    def _boom(*args):
        raise RuntimeError("device unavailable")

    set_device = MagicMock()
    probe = MagicMock(side_effect=_boom)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=set_device,
        ),
        raising=False,
    )
    with pytest.raises(RuntimeError) as exc_info:
        npu_patches.check_npu_p2p_support()
    message = str(exc_info.value)
    assert "HCCL_P2P_DISABLE=1" in message
    assert "all ranks" in message
    assert "refusing to assume P2P support" in message
    set_device.assert_called_once_with(0)
    probe.assert_called_once_with(0, 1)
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.environ["NCCL_P2P_DISABLE"] == "0"


def test_check_npu_p2p_support_context_retry_exhausted_fails_fast(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    probe = MagicMock(side_effect=RuntimeError("NPU error 107002: context is empty"))
    set_device = MagicMock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=set_device,
        ),
        raising=False,
    )
    with pytest.raises(RuntimeError) as exc_info:
        npu_patches.check_npu_p2p_support()
    assert "HCCL_P2P_DISABLE=1" in str(exc_info.value)
    assert "all ranks" in str(exc_info.value)
    assert set_device.call_count == 2
    assert probe.call_count == 2
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_check_npu_p2p_support_validates_local_rank_against_device_count(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "8")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    probe = MagicMock()
    set_device = MagicMock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 8,
            set_device=set_device,
        ),
        raising=False,
    )
    with pytest.raises(RuntimeError) as exc_info:
        npu_patches.check_npu_p2p_support()
    message = str(exc_info.value)
    assert "LOCAL_RANK=8" in message
    assert "HCCL_P2P_DISABLE=1" in message
    probe.assert_not_called()
    set_device.assert_not_called()
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_check_npu_p2p_support_requires_two_visible_devices(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    probe = MagicMock()
    set_device = MagicMock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 1,
            set_device=set_device,
        ),
        raising=False,
    )
    with pytest.raises(RuntimeError) as exc_info:
        npu_patches.check_npu_p2p_support()
    assert "HCCL_P2P_DISABLE=1" in str(exc_info.value)
    probe.assert_not_called()
    set_device.assert_not_called()
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.getenv("NCCL_P2P_DISABLE") is None


@pytest.mark.parametrize("local_rank,peer", [(0, 1), (1, 0)])
def test_check_npu_p2p_support_all_ranks_agree_on_unsupported(
    monkeypatch, local_rank, peer
):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    probe = MagicMock(return_value=False)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 2,
            set_device=MagicMock(),
        ),
        raising=False,
    )
    assert npu_patches.check_npu_p2p_support() is True
    probe.assert_called_once_with(local_rank, peer)
    assert os.environ["HCCL_P2P_DISABLE"] == "1"
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_check_npu_p2p_support_single_vs_multi_rank_env_consistency(monkeypatch):
    probe = MagicMock(return_value=False)
    set_device = MagicMock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            can_device_access_peer=probe,
            device_count=lambda: 2,
            set_device=set_device,
        ),
        raising=False,
    )

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("HCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    assert npu_patches.check_npu_p2p_support() is True
    probe.assert_not_called()
    set_device.assert_not_called()
    assert os.getenv("HCCL_P2P_DISABLE") is None
    assert os.getenv("NCCL_P2P_DISABLE") is None

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert npu_patches.check_npu_p2p_support() is True
    probe.assert_called_once_with(0, 1)
    set_device.assert_called_once_with(0)
    assert os.environ["HCCL_P2P_DISABLE"] == "1"
    assert os.getenv("NCCL_P2P_DISABLE") is None


def test_p2p_wrappers_dispatch_when_active(monkeypatch):
    import axolotl.utils.environment as env_mod
    import axolotl.utils.trainer as trainer_mod

    calls = []
    monkeypatch.setattr(
        npu_patches,
        "check_npu_p2p_support",
        lambda: calls.append("probe") or True,
    )
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    assert env_mod.check_cuda_p2p_ib_support() is True
    assert trainer_mod.check_cuda_p2p_ib_support() is True
    assert calls == ["probe", "probe"]


def test_p2p_wrappers_delegate_when_inactive(monkeypatch):
    import axolotl.utils.environment as env_mod
    import axolotl.utils.trainer as trainer_mod

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(env_mod, "accelerate_check_cuda_p2p_ib_support", lambda: False)
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    _set_active(monkeypatch, False)
    assert env_mod.check_cuda_p2p_ib_support() is False
    assert trainer_mod.check_cuda_p2p_ib_support() is False


# ---------------------------------------------------------------------------
# Gradient clipping
# ---------------------------------------------------------------------------


class _FakeCPUValue:
    def __init__(self, fail_on_to: bool = False):
        self.device = torch.device("cpu")
        self.fail_on_to = fail_on_to
        self.to_calls: list[Any] = []

    def to(self, device):
        self.to_calls.append(device)
        if self.fail_on_to:
            raise AssertionError("should not stage to a device")
        return _FakeStaged(device)


class _FakeStaged:
    def __init__(self, device):
        self.device = device
        self.to_calls: list[Any] = []

    def to(self, device):
        self.to_calls.append(device)
        return ("reduced", self.device, device)


def _mock_distributed(monkeypatch, *, backend_config: str, backend: str):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(
        torch.distributed, "get_backend_config", lambda group=None: backend_config
    )
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: backend)
    recorded = []

    def fake_all_reduce(tensor, op=None, group=None):
        recorded.append((tensor, op, group))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    return recorded


def test_gradient_clipping_active_hccl_stages_to_npu(monkeypatch):
    import axolotl.utils.gradient_clipping as gc_mod

    recorded = _mock_distributed(monkeypatch, backend_config="npu:hccl", backend="hccl")
    staged_device = SimpleNamespace(type="npu")
    monkeypatch.setattr(
        npu_patches, "_collective_device", lambda group=None: staged_device
    )
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    value = _FakeCPUValue()
    out = gc_mod._all_reduce_scalar(value, "SUM", group="g")
    assert out == ("reduced", staged_device, torch.device("cpu"))
    assert len(recorded) == 1
    staged_tensor, op, group = recorded[0]
    assert staged_tensor.device is staged_device
    assert op == "SUM"
    assert group == "g"


def test_gradient_clipping_non_hccl_delegates_original(monkeypatch):
    import axolotl.utils.gradient_clipping as gc_mod

    recorded = _mock_distributed(monkeypatch, backend_config="cpu:gloo", backend="gloo")
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    value = _FakeCPUValue(fail_on_to=True)
    out = gc_mod._all_reduce_scalar(value, "SUM", group=None)
    assert out is value
    assert len(recorded) == 1 and recorded[0][0] is value


def test_gradient_clipping_unknown_backend_delegates_original(monkeypatch):
    import axolotl.utils.gradient_clipping as gc_mod

    recorded = _mock_distributed(
        monkeypatch, backend_config="undefined", backend="undefined"
    )

    def _no_default_group():
        raise RuntimeError("no default group")

    monkeypatch.setattr(
        torch.distributed.distributed_c10d, "_get_default_group", _no_default_group
    )
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    value = _FakeCPUValue(fail_on_to=True)
    out = gc_mod._all_reduce_scalar(value, "SUM", group=None)
    assert out is value
    assert len(recorded) == 1 and recorded[0][0] is value


def test_gradient_clipping_inactive_delegates_original(monkeypatch):
    import axolotl.utils.gradient_clipping as gc_mod

    recorded = _mock_distributed(monkeypatch, backend_config="npu:hccl", backend="hccl")
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    _set_active(monkeypatch, False)
    value = _FakeCPUValue(fail_on_to=True)
    out = gc_mod._all_reduce_scalar(value, "SUM", group=None)
    # Original checks backend != "nccl" and all-reduces the CPU tensor directly.
    assert out is value
    assert len(recorded) == 1 and recorded[0][0] is value
    assert value.to_calls == []


def test_collective_device_parses_npu_hccl(monkeypatch):
    _mock_distributed(monkeypatch, backend_config="npu:hccl", backend="hccl")
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_available=lambda: True, current_device=lambda: 0),
        raising=False,
    )
    try:
        device = torch.device("npu", 0)
    except Exception:
        pytest.skip("torch build does not know the npu device type")
    assert npu_patches._collective_device() == device


# ---------------------------------------------------------------------------
# Distributed mesh
# ---------------------------------------------------------------------------


def test_resolve_mesh_patch_adds_npu_device_kind(monkeypatch):
    import inspect

    import axolotl.utils.distributed as ax_dist

    _set_active(monkeypatch, True)
    npu_patches.install_patches()
    ax_dist._resolve_layout.cache_clear()

    mesh = ax_dist.resolve_cfg_mesh({"tensor_parallel_size": 1}, world_size=1)
    assert mesh.device_kind == "npu"

    explicit = ax_dist.resolve_mesh({}, world_size=1, device_kind="cuda")
    assert explicit.device_kind == "cuda"

    signature = inspect.signature(ax_dist.resolve_mesh)
    for name in ("world_size", "world_size_source", "device_kind"):
        assert signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        ax_dist.resolve_mesh({}, 1)

    declared = ax_dist.resolve_mesh(
        {}, world_size=1, world_size_source="declared", device_kind="cuda"
    )
    assert declared.world_size_source == "declared"
    assert declared.device_kind == "cuda"

    _set_active(monkeypatch, False)
    ax_dist._resolve_layout.cache_clear()
    mesh_cuda = ax_dist.resolve_cfg_mesh({"tensor_parallel_size": 1}, world_size=1)
    assert mesh_cuda.device_kind == "cuda"


def test_resolve_layout_cache_keyed_by_device_kind_and_state(monkeypatch):
    import axolotl.utils.distributed as ax_dist

    _set_active(monkeypatch, True)
    npu_patches.install_patches()
    ax_dist._resolve_layout.cache_clear()
    info = ax_dist._resolve_layout.cache_info()
    assert (info.hits, info.misses, info.currsize) == (0, 0, 0)

    cfg = {"tensor_parallel_size": 1}
    first = ax_dist.resolve_cfg_mesh(cfg, world_size=1)
    assert first.device_kind == "npu"
    info = ax_dist._resolve_layout.cache_info()
    assert (info.hits, info.misses, info.currsize) == (0, 1, 1)

    # Same key hits the cache.
    second = ax_dist.resolve_cfg_mesh(cfg, world_size=1)
    assert second is first
    info = ax_dist._resolve_layout.cache_info()
    assert (info.hits, info.misses, info.currsize) == (1, 1, 1)

    # Explicit cuda is respected and does not reuse the cached npu mesh.
    explicit = ax_dist.resolve_mesh(cfg, world_size=1, device_kind="cuda")
    assert explicit.device_kind == "cuda"

    # Switching active state clears the keyed cache and recomputes.
    _set_active(monkeypatch, False)
    inactive = ax_dist.resolve_cfg_mesh(cfg, world_size=1)
    assert inactive.device_kind == "cuda"
    info = ax_dist._resolve_layout.cache_info()
    assert (info.hits, info.misses, info.currsize) == (0, 1, 1)

    _set_active(monkeypatch, True)
    active_again = ax_dist.resolve_cfg_mesh(cfg, world_size=1)
    assert active_again.device_kind == "npu"
    info = ax_dist._resolve_layout.cache_info()
    assert (info.hits, info.misses, info.currsize) == (0, 1, 1)


def test_resolve_mesh_switches_device_kind_without_manual_cache_clear(monkeypatch):
    import axolotl.utils.distributed as ax_dist

    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    _set_active(monkeypatch, False)
    mesh_inactive = ax_dist.resolve_cfg_mesh({"tensor_parallel_size": 1}, world_size=1)
    assert mesh_inactive.device_kind == "cuda"

    _set_active(monkeypatch, True)
    mesh_active = ax_dist.resolve_cfg_mesh({"tensor_parallel_size": 1}, world_size=1)
    assert mesh_active.device_kind == "npu"

    _set_active(monkeypatch, False)
    mesh_inactive_again = ax_dist.resolve_cfg_mesh(
        {"tensor_parallel_size": 1}, world_size=1
    )
    assert mesh_inactive_again.device_kind == "cuda"


def test_install_uninstall_clear_distributed_cache(monkeypatch):
    import axolotl.utils.distributed as ax_dist

    original = ax_dist._resolve_layout
    original.cache_clear()
    _set_active(monkeypatch, False)
    ax_dist.resolve_cfg_mesh({"tensor_parallel_size": 1}, world_size=1)
    assert original.cache_info().currsize == 1

    _set_active(monkeypatch, True)
    npu_patches.install_patches()
    installed = ax_dist._resolve_layout
    assert installed is not original
    assert original.cache_info().currsize == 0
    assert (installed.cache_info().hits, installed.cache_info().misses) == (0, 0)

    ax_dist.resolve_cfg_mesh({"tensor_parallel_size": 1}, world_size=1)
    assert installed.cache_info().currsize == 1

    npu_patches.uninstall_patches()
    assert ax_dist._resolve_layout is original
    assert original.cache_info().currsize == 0
    assert (original.cache_info().hits, original.cache_info().misses) == (0, 0)
    assert original.cache_info().maxsize == 32


def test_build_parallelism_config_world_size_2_ddp_uses_npu_device_mesh(monkeypatch):
    import axolotl.utils.distributed as ax_dist

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(ax_dist, "get_device_type", lambda: SimpleNamespace(type="npu"))

    captured = []

    def fake_build_device_mesh(self, device_type):
        captured.append(device_type)
        return ("mesh", device_type)

    monkeypatch.setattr(
        ax_dist.ParallelismConfig, "build_device_mesh", fake_build_device_mesh
    )
    original_build = ax_dist.build_parallelism_config

    _set_active(monkeypatch, True)
    npu_patches.install_patches()
    ax_dist._resolve_layout.cache_clear()

    cfg = {"dp_replicate_size": None}
    pc, mesh = ax_dist.build_parallelism_config(cfg)
    assert isinstance(pc, ax_dist.ParallelismConfig)
    # World size 2 DDP derives an internal dp_shard_size=2 mesh; keep it valid.
    assert pc.dp_shard_size == 2
    assert mesh == ("mesh", "npu")
    assert captured[-1] == "npu"
    assert "ParallelismConfig.build_device_mesh" in npu_patches._ORIGINALS
    assert ax_dist.build_parallelism_config is original_build
    assert not getattr(
        ax_dist.build_parallelism_config, "__axolotl_npu_wrapped__", False
    )

    # Non-cuda device kinds and inactive hosts delegate unchanged.
    assert pc.build_device_mesh("cpu") == ("mesh", "cpu")
    assert captured[-1] == "cpu"
    assert pc.build_device_mesh("cuda") == ("mesh", "npu")

    _set_active(monkeypatch, False)
    monkeypatch.setattr(ax_dist, "get_device_type", lambda: torch.device("cuda"))
    pc2, mesh2 = ax_dist.build_parallelism_config(cfg)
    assert isinstance(pc2, ax_dist.ParallelismConfig)
    assert pc2.dp_shard_size == 2
    assert mesh2 == ("mesh", "cuda")
    assert captured[-1] == "cuda"

    npu_patches.uninstall_patches()
    assert ax_dist.ParallelismConfig.build_device_mesh is fake_build_device_mesh


# ---------------------------------------------------------------------------
# Chunked cross-entropy
# ---------------------------------------------------------------------------


def test_chunked_loss_returns_eager_loss_on_npu(monkeypatch):
    import axolotl.monkeypatch.loss.chunked as chunked_mod

    fake_original = MagicMock(return_value="compiled-orig")
    monkeypatch.setattr(chunked_mod, "_build_chunked_ce_loss_fn", fake_original)
    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    loss_fn = chunked_mod._build_chunked_ce_loss_fn(4, -100)
    assert isinstance(loss_fn, chunked_mod.CEWithChunkedOutputLoss)
    assert loss_fn.num_output_chunks == 4
    assert loss_fn.ignore_index == -100
    assert not hasattr(loss_fn.compute_cross_entropy, "_torchdynamo_orig_callable")
    fake_original.assert_not_called()

    _set_active(monkeypatch, False)
    assert chunked_mod._build_chunked_ce_loss_fn(2, -100) == "compiled-orig"
    fake_original.assert_called_once_with(2, -100)


# ---------------------------------------------------------------------------
# LoRA kernel auto-enable
# ---------------------------------------------------------------------------


def test_lora_kernel_auto_enable_patch_active_and_inactive_delegation(monkeypatch):
    import axolotl.utils.schemas.config as schema_config
    import axolotl.utils.schemas.validation as validation_mod

    calls = []

    def fake_original(get):
        calls.append(get)
        return "original-result"

    monkeypatch.setattr(validation_mod, "lora_kernels_auto_enable", fake_original)
    monkeypatch.setattr(schema_config, "lora_kernels_auto_enable", fake_original)

    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    getter = lambda key: None  # noqa: E731
    assert validation_mod.lora_kernels_auto_enable(getter) is False
    assert schema_config.lora_kernels_auto_enable(getter) is False
    assert (
        schema_config.lora_kernels_auto_enable
        is validation_mod.lora_kernels_auto_enable
    )
    assert calls == []

    _set_active(monkeypatch, False)
    assert validation_mod.lora_kernels_auto_enable(getter) == "original-result"
    assert schema_config.lora_kernels_auto_enable(getter) == "original-result"
    assert calls == [getter, getter]


# ---------------------------------------------------------------------------
# LoRA embedding backward
# ---------------------------------------------------------------------------


def test_lora_embedding_patch_preserves_staticmethod_and_cpu_behavior(monkeypatch):
    import axolotl.kernels.lora as lora_mod

    _set_active(monkeypatch, True)
    npu_patches.install_patches()

    descriptor = lora_mod.LoRA_Embedding.__dict__["backward"]
    assert isinstance(descriptor, staticmethod)
    assert getattr(descriptor.__func__, "__axolotl_npu_wrapped__", False)
    assert hasattr(descriptor.__func__, "__wrapped__")

    torch.manual_seed(0)
    vocab, hidden, rank = 16, 8, 4
    W = torch.randn(vocab, hidden)
    A = torch.randn(rank, vocab, requires_grad=True)
    B = torch.randn(hidden, rank, requires_grad=True)
    x = torch.tensor([[0, 1, 2], [3, 4, 0]])
    s = 0.5

    out = lora_mod.LoRA_Embedding.apply(
        x, W, A, B, s, None, None, None, 2.0, False, False
    )
    grad = torch.randn_like(out)
    d_A, d_B = torch.autograd.grad(out, (A, B), grad)

    A_ref = A.detach().clone().requires_grad_()
    B_ref = B.detach().clone().requires_grad_()
    ref = torch.nn.functional.embedding(x, W) + s * (
        torch.nn.functional.embedding(x, A_ref.t()) @ B_ref.t()
    )
    expected_A, expected_B = torch.autograd.grad(ref, (A_ref, B_ref), grad)
    torch.testing.assert_close(d_A, expected_A, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(d_B, expected_B, atol=1e-5, rtol=1e-5)


def test_lora_embedding_npu_backward_helper_matches_reference():
    torch.manual_seed(1)
    vocab, hidden, rank = 12, 6, 3
    A = torch.randn(rank, vocab)
    B = torch.randn(hidden, rank)
    W = torch.randn(vocab, hidden)
    x = torch.tensor([[0, 1, 1, 2], [3, 4, 0, 4]])
    padding_idx = 0
    scale_grad_by_freq = True
    s = 0.7

    after_A = torch.nn.functional.embedding(
        x,
        A.t(),
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
    )
    out = torch.nn.functional.embedding(
        x,
        W,
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
    ) + s * (after_A @ B.t())
    grad_output = torch.randn_like(out)

    ctx = SimpleNamespace(
        s=s,
        has_dora=False,
        has_lora=True,
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
        saved_tensors=(x, A.to(out.dtype), B.to(out.dtype), after_A),
    )
    result = npu_patches._lora_embedding_backward_npu(ctx, grad_output)
    d_A, d_B, d_mag = result[2], result[3], result[5]
    assert d_mag is None

    A_ref = A.clone().requires_grad_()
    B_ref = B.clone().requires_grad_()
    after_A_ref = torch.nn.functional.embedding(
        x,
        A_ref.t(),
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
    )
    ref = torch.nn.functional.embedding(
        x,
        W,
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
    ) + s * (after_A_ref @ B_ref.t())
    expected_A, expected_B = torch.autograd.grad(ref, (A_ref, B_ref), grad_output)
    torch.testing.assert_close(d_A, expected_A, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(d_B, expected_B, atol=1e-5, rtol=1e-5)


def test_lora_embedding_npu_backward_dora_helper_matches_reference():
    torch.manual_seed(2)
    vocab, hidden, rank = 12, 6, 3
    A = torch.randn(rank, vocab)
    B = torch.randn(hidden, rank)
    W = torch.randn(vocab, hidden)
    magnitude = torch.rand(hidden) + 0.5
    x = torch.tensor([[0, 1, 1, 2], [3, 4, 0, 4]])
    padding_idx = 0
    scale_grad_by_freq = True
    s = 0.7

    weight_norm = torch.linalg.norm(W + s * (B @ A).t(), dim=0).detach()
    mag_scale = magnitude / weight_norm
    after_A = torch.nn.functional.embedding(
        x,
        A.t(),
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
    )
    pre_scaled = torch.nn.functional.embedding(
        x,
        W,
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
    ) + s * (after_A @ B.t())
    out = mag_scale.unsqueeze(0) * pre_scaled
    grad_output = torch.randn_like(out)

    ctx = SimpleNamespace(
        s=s,
        has_dora=True,
        has_lora=True,
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
        saved_tensors=(x, A, B, after_A, magnitude, mag_scale, pre_scaled),
    )
    result = npu_patches._lora_embedding_backward_npu(ctx, grad_output)
    d_A, d_B, d_mag = result[2], result[3], result[5]

    A_ref = A.clone().requires_grad_()
    B_ref = B.clone().requires_grad_()
    mag_ref = magnitude.clone().requires_grad_()
    weight_norm_ref = torch.linalg.norm(W + s * (B_ref @ A_ref).t(), dim=0).detach()
    mag_scale_ref = mag_ref / weight_norm_ref
    after_A_ref = torch.nn.functional.embedding(
        x,
        A_ref.t(),
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
    )
    pre_scaled_ref = torch.nn.functional.embedding(
        x,
        W,
        padding_idx=padding_idx,
        scale_grad_by_freq=scale_grad_by_freq,
    ) + s * (after_A_ref @ B_ref.t())
    ref = mag_scale_ref.unsqueeze(0) * pre_scaled_ref
    expected_A, expected_B, expected_mag = torch.autograd.grad(
        ref, (A_ref, B_ref, mag_ref), grad_output
    )
    torch.testing.assert_close(d_A, expected_A, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(d_B, expected_B, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(d_mag, expected_mag, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Patch robustness: locking, ownership, rollback failures, fail-closed optionals
# ---------------------------------------------------------------------------


def test_install_uninstall_use_reentrant_lock_and_concurrent_calls_are_safe(
    monkeypatch,
):
    _set_active(monkeypatch, True)
    import axolotl.cli.config as cli_config

    assert isinstance(npu_patches._PATCH_LOCK, type(threading.RLock()))
    original_gpu = cli_config.gpu_capabilities
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def install_worker():
        try:
            barrier.wait()
            npu_patches.install_patches()
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def uninstall_worker_barrier():
        try:
            uninstall_barrier.wait()
            if npu_patches.uninstall_patches() is not True:
                raise AssertionError("concurrent uninstall failed")
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    installers = [threading.Thread(target=install_worker) for _ in range(4)]
    for thread in installers:
        thread.start()
    for thread in installers:
        thread.join()
    assert errors == []
    assert npu_patches._INSTALLED is True
    assert cli_config.gpu_capabilities is not original_gpu

    uninstall_barrier = threading.Barrier(4)

    uninstallers = [threading.Thread(target=uninstall_worker_barrier) for _ in range(4)]
    for thread in uninstallers:
        thread.start()
    for thread in uninstallers:
        thread.join()
    assert errors == []
    assert npu_patches._INSTALLED is False
    assert cli_config.gpu_capabilities is original_gpu


def test_uninstall_preserves_foreign_replacement_and_releases_record(monkeypatch):
    _set_active(monkeypatch, True)
    import axolotl.cli.config as cli_config

    original_gpu = cli_config.gpu_capabilities
    npu_patches.install_patches()

    def foreign_gpu_capabilities():
        return ("foreign", {})

    cli_config.gpu_capabilities = foreign_gpu_capabilities
    try:
        assert npu_patches.uninstall_patches() is True
        assert cli_config.gpu_capabilities is foreign_gpu_capabilities
        assert "cli_config.gpu_capabilities" not in npu_patches._ORIGINALS
        assert npu_patches._INSTALLED is False
    finally:
        cli_config.gpu_capabilities = original_gpu


def test_uninstall_restore_failure_retains_state_and_can_retry(monkeypatch, caplog):
    _set_active(monkeypatch, True)
    import axolotl.cli.config as cli_config

    original_gpu = cli_config.gpu_capabilities
    npu_patches.install_patches()

    real_setattr = setattr
    failed_once = {"value": False}

    def flaky_setattr(obj, name, value):
        if name == "gpu_capabilities" and not failed_once["value"]:
            failed_once["value"] = True
            raise RuntimeError("injected restore failure")
        return real_setattr(obj, name, value)

    monkeypatch.setattr(npu_patches, "setattr", flaky_setattr, raising=False)
    with caplog.at_level("WARNING", logger="axolotl_npu.patches"):
        assert npu_patches.uninstall_patches() is False

    assert npu_patches._INSTALLED is True
    assert "cli_config.gpu_capabilities" in npu_patches._ORIGINALS
    assert npu_patches.get_uninstall_failures() == ["cli_config.gpu_capabilities"]
    assert "could not restore" in caplog.text
    assert cli_config.gpu_capabilities is not original_gpu

    with caplog.at_level("WARNING", logger="axolotl_npu.patches"):
        assert npu_patches.uninstall_patches() is True
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}
    assert npu_patches.get_uninstall_failures() == []
    assert cli_config.gpu_capabilities is original_gpu


def test_required_upstream_symbol_precheck_reports_clear_error(monkeypatch):
    _set_active(monkeypatch, True)
    import axolotl.cli.config as cli_config

    real_gpu_capabilities = cli_config.gpu_capabilities
    del cli_config.gpu_capabilities
    try:
        with pytest.raises(
            RuntimeError,
            match=r"cannot install patch step '_install_capabilities_patch'.*gpu_capabilities",
        ):
            npu_patches.install_patches()
        assert npu_patches._INSTALLED is False
        assert npu_patches._ORIGINALS == {}
    finally:
        cli_config.gpu_capabilities = real_gpu_capabilities


def test_optional_patch_unavailable_is_exposed_when_config_does_not_need_it(
    monkeypatch, caplog
):
    _set_active(monkeypatch, True)
    import axolotl.monkeypatch.loss.chunked as chunked_mod

    monkeypatch.delattr(chunked_mod, "_build_chunked_ce_loss_fn")
    with caplog.at_level("WARNING", logger="axolotl_npu.patches"):
        npu_patches.install_patches({"chunked_cross_entropy": False})
    assert npu_patches._INSTALLED is True
    assert npu_patches.get_skipped_patches() == ["_install_chunked_loss_patch"]
    unavailable = npu_patches.get_unavailable_patches()
    assert "_install_chunked_loss_patch" in unavailable
    assert "_build_chunked_ce_loss_fn" in unavailable["_install_chunked_loss_patch"]
    assert "unavailable" in caplog.text


def test_optional_chunked_loss_missing_fails_closed_when_config_requires_it(
    monkeypatch,
):
    _set_active(monkeypatch, True)
    import axolotl.monkeypatch.loss.chunked as chunked_mod

    monkeypatch.delattr(chunked_mod, "_build_chunked_ce_loss_fn")
    with pytest.raises(
        RuntimeError,
        match=r"_install_chunked_loss_patch.*required by config.*chunked_cross_entropy",
    ):
        npu_patches.install_patches({"chunked_cross_entropy": True})
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}


def test_optional_chunked_loss_failure_fails_closed_when_config_requires_it(
    monkeypatch,
):
    _set_active(monkeypatch, True)

    def _boom():
        raise RuntimeError("chunked install failed")

    monkeypatch.setattr(npu_patches, "_install_chunked_loss_patch", _boom)
    with pytest.raises(
        RuntimeError,
        match=r"_install_chunked_loss_patch.*required by config.*chunked_cross_entropy",
    ):
        npu_patches.install_patches({"chunked_cross_entropy": True})
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}


def test_dpo_embedding_kernel_requires_rl_builder_patch(monkeypatch):
    _set_active(monkeypatch, True)

    def _boom():
        raise RuntimeError("rl builder install failed")

    monkeypatch.setattr(npu_patches, "_install_rl_builder_patch", _boom)
    cfg = {
        "adapter": "lora",
        "rl": "dpo",
        "lora_embedding_kernel": True,
    }
    with pytest.raises(
        RuntimeError,
        match=r"_install_rl_builder_patch.*required by config.*lora_embedding_kernel",
    ):
        npu_patches.install_patches(cfg)
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}


def test_unrelated_optional_patch_failure_records_unavailable_and_continues(
    monkeypatch, caplog
):
    _set_active(monkeypatch, True)
    import axolotl.core.builders.rl as rl_mod

    original_hook = rl_mod.HFRLTrainerBuilder.hook_post_create_trainer

    def _boom():
        raise RuntimeError("rl builder install failed")

    monkeypatch.setattr(npu_patches, "_install_rl_builder_patch", _boom)
    with caplog.at_level("WARNING", logger="axolotl_npu.patches"):
        npu_patches.install_patches({"adapter": "lora", "rl": "dpo"})
    assert npu_patches._INSTALLED is True
    assert npu_patches.get_skipped_patches() == ["_install_rl_builder_patch"]
    assert "_install_rl_builder_patch" in npu_patches.get_unavailable_patches()
    assert rl_mod.HFRLTrainerBuilder.hook_post_create_trainer is original_hook
    assert "rl builder install failed" in caplog.text


def test_install_rollback_failure_blocks_reinstall_until_uninstall_succeeds(
    monkeypatch, caplog
):
    _set_active(monkeypatch, True)
    import axolotl.cli.config as cli_config

    original_gpu = cli_config.gpu_capabilities
    real_setattr = setattr
    fail_restore = {"enabled": True}

    def flaky_setattr(obj, name, value):
        if (
            fail_restore["enabled"]
            and obj is cli_config
            and name == "gpu_capabilities"
            and value is original_gpu
        ):
            raise RuntimeError("injected rollback restore failure")
        return real_setattr(obj, name, value)

    monkeypatch.setattr(npu_patches, "setattr", flaky_setattr, raising=False)

    def bad_wrapper():
        return ("bad", {})

    real_capabilities_install = npu_patches._install_capabilities_patch

    def partial_install_then_fail():
        npu_patches._replace_attr(
            cli_config,
            "gpu_capabilities",
            bad_wrapper,
            "cli_config.gpu_capabilities",
        )
        raise RuntimeError("simulated install failure")

    monkeypatch.setattr(
        npu_patches, "_install_capabilities_patch", partial_install_then_fail
    )
    with caplog.at_level("ERROR", logger="axolotl_npu.patches"):
        with pytest.raises(
            RuntimeError,
            match=r"rollback could not restore keys.*gpu_capabilities",
        ):
            npu_patches.install_patches()

    assert npu_patches._INSTALLED is True
    assert npu_patches.get_uninstall_failures() == ["cli_config.gpu_capabilities"]
    assert cli_config.gpu_capabilities is bad_wrapper
    entry = npu_patches._ORIGINALS["cli_config.gpu_capabilities"]
    assert entry[2] is original_gpu
    assert entry[3] is bad_wrapper

    # Reinstall must be rejected before clearing failure state or double-wrapping.
    with pytest.raises(
        RuntimeError,
        match=r"partially installed/uninstalled state.*gpu_capabilities",
    ):
        npu_patches.install_patches()
    assert cli_config.gpu_capabilities is bad_wrapper
    assert npu_patches._ORIGINALS["cli_config.gpu_capabilities"] == entry
    assert npu_patches.get_uninstall_failures() == ["cli_config.gpu_capabilities"]

    fail_restore["enabled"] = False
    assert npu_patches.uninstall_patches() is True
    assert cli_config.gpu_capabilities is original_gpu
    assert npu_patches._ORIGINALS == {}
    assert npu_patches._UNINSTALL_FAILURES == []
    assert npu_patches._INSTALLED is False

    # Clean reinstall works after the successful uninstall.
    monkeypatch.setattr(
        npu_patches, "_install_capabilities_patch", real_capabilities_install
    )
    npu_patches.install_patches()
    assert npu_patches._INSTALLED is True
    assert cli_config.gpu_capabilities is not original_gpu
    assert npu_patches.uninstall_patches() is True
    assert cli_config.gpu_capabilities is original_gpu


def test_dpo_embedding_kernel_enum_rl_type_requires_rl_builder_patch(monkeypatch):
    from axolotl.utils.schemas.enums import RLType

    _set_active(monkeypatch, True)

    def _boom():
        raise RuntimeError("rl builder install failed")

    monkeypatch.setattr(npu_patches, "_install_rl_builder_patch", _boom)
    cfg = SimpleNamespace(
        adapter="lora",
        rl=RLType.DPO,
        lora_embedding_kernel=True,
    )
    with pytest.raises(
        RuntimeError,
        match=r"_install_rl_builder_patch.*required by config.*lora_embedding_kernel",
    ):
        npu_patches.install_patches(cfg)
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}


@pytest.mark.parametrize(
    ("module_name", "symbol", "step_name"),
    [
        (
            "axolotl.utils.schemas.config",
            "lora_kernels_auto_enable",
            "_install_lora_kernel_auto_enable_patch",
        ),
        (
            "axolotl.kernels.utils",
            "torch_amp_custom_bwd",
            "_install_lora_embedding_patch",
        ),
        (
            "axolotl.utils.distributed",
            "MESH_READS_PARTIAL",
            "_install_distributed_patches",
        ),
        (
            "axolotl.utils.distributed",
            "get_device_type",
            "_install_distributed_patches",
        ),
        (
            "axolotl.loaders.model",
            "ModelLoader._set_device_map_config",
            "_install_model_loader_patches",
        ),
        (
            "axolotl.loaders.model",
            "ModelLoader.__init__",
            "_install_model_adapter_patch",
        ),
        (
            "axolotl.loaders.patch_manager",
            "PatchManager._apply_lora_kernel_patch",
            "_install_patch_manager_patch",
        ),
    ],
)
def test_precheck_covers_reviewed_upstream_symbols(
    monkeypatch, module_name, symbol, step_name
):
    import functools
    import importlib

    _set_active(monkeypatch, True)
    module = importlib.import_module(module_name)
    if "." in symbol:
        owner_path, attr = symbol.rsplit(".", 1)
        owner = functools.reduce(getattr, owner_path.split("."), module)
        monkeypatch.delattr(owner, attr)
    else:
        monkeypatch.delattr(module, symbol)
    with pytest.raises(RuntimeError, match=rf"{step_name}.*{symbol}"):
        npu_patches.install_patches()
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}


def test_precheck_signature_mismatch_fails_closed(monkeypatch):
    import axolotl.loaders.model as model_mod

    def bad_load_adapter(model, cfg):
        return None

    monkeypatch.setattr(model_mod, "load_adapter", bad_load_adapter)
    with pytest.raises(
        RuntimeError,
        match=(
            r"_install_model_adapter_patch.*load_adapter.*"
            r"signature is missing required parameter\(s\) adapter"
        ),
    ):
        npu_patches._precheck_steps(None)


def test_precheck_uninspectable_signature_reports_clear_reason(monkeypatch):
    import axolotl.cli.utils.lora_merge as lora_merge

    monkeypatch.setattr(lora_merge, "_get_conversion_info", 123)
    with pytest.raises(
        RuntimeError,
        match=(
            r"_install_merge_patches.*_get_conversion_info.*"
            r"signature could not be inspected"
        ),
    ):
        npu_patches._precheck_steps(None)


def test_install_patches_signature_mismatch_fails_closed_and_rolls_back(monkeypatch):
    _set_active(monkeypatch, True)
    import axolotl.utils.distributed as ax_dist

    monkeypatch.setattr(ax_dist, "resolve_mesh", lambda layout: None)
    with pytest.raises(
        RuntimeError,
        match=r"_install_distributed_patches.*resolve_mesh.*signature is missing",
    ):
        npu_patches.install_patches()
    assert npu_patches._INSTALLED is False
    assert npu_patches._ORIGINALS == {}
