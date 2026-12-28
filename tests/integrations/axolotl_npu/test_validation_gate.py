"""Validation gate: plugin config scope and upstream check_npu_config integration."""

from __future__ import annotations

import pytest
from axolotl_npu import device as npu_device, patches as npu_patches
from axolotl_npu.config import validate_npu_config

from axolotl.utils.schemas import validation as validation_mod
from axolotl.utils.schemas.config import (
    AxolotlConfigWCapabilities,
    AxolotlInputConfig,
)
from axolotl.utils.schemas.validation import SystemValidationMixin

BASE_CFG = {
    "base_model": "HuggingFaceTB/SmolLM2-135M",
    "datasets": [{"path": "tatsu-lab/alpaca", "type": "alpaca"}],
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "learning_rate": 0.0001,
    "adapter": "lora",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_target_modules": ["q_proj"],
}
CAPS = {
    "bf16": False,
    "fp8": False,
    "tf32": False,
    "n_gpu": 1,
    "compute_capability": None,
}
ENV_CAPS = {"torch_version": "2.14.0"}


def _cfg(**overrides):
    return {**BASE_CFG, **overrides}


def _wcap_cfg(**overrides):
    return {
        **_cfg(**overrides),
        "capabilities": dict(CAPS),
        "env_capabilities": dict(ENV_CAPS),
    }


def _activate_npu(monkeypatch):
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(npu_device, "validate_device_family", lambda: "Ascend910B3")
    monkeypatch.setattr(validation_mod, "is_torch_npu_available", lambda: True)
    monkeypatch.setattr(validation_mod, "_is_validated_ascend_npu", lambda: True)


def _activate_unvalidated_npu(monkeypatch):
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(npu_device, "validate_device_family", lambda: "Ascend910B3")
    monkeypatch.setattr(validation_mod, "is_torch_npu_available", lambda: True)
    monkeypatch.setattr(validation_mod, "_is_validated_ascend_npu", lambda: False)


# ---------------------------------------------------------------------------
# Accepted / rejected config matrix on real Pydantic classes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls_kind", ["input", "wcap"])
@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_real_config_classes_accept_sdpa_and_eager_on_validated_device(
    monkeypatch, cls_kind, attn
):
    _activate_npu(monkeypatch)
    if cls_kind == "input":
        model = AxolotlInputConfig(**_cfg(attn_implementation=attn))
    else:
        model = AxolotlConfigWCapabilities(**_wcap_cfg(attn_implementation=attn))
    assert model.attn_implementation == attn


def test_real_config_unset_attention_accepted(monkeypatch):
    _activate_npu(monkeypatch)
    AxolotlInputConfig(**_cfg())
    AxolotlConfigWCapabilities(**_wcap_cfg())


@pytest.mark.parametrize("cls_kind", ["input", "wcap"])
def test_unvalidated_npu_still_rejects_sdpa(monkeypatch, cls_kind):
    _activate_unvalidated_npu(monkeypatch)
    if cls_kind == "input":
        with pytest.raises(NotImplementedError, match="sdpa"):
            AxolotlInputConfig(**_cfg(attn_implementation="sdpa"))
    else:
        with pytest.raises(NotImplementedError, match="sdpa"):
            AxolotlConfigWCapabilities(**_wcap_cfg(attn_implementation="sdpa"))


def test_legacy_sdp_attention_is_normalized_through_schema(monkeypatch):
    _activate_npu(monkeypatch)
    cfg = _cfg()
    cfg["sdp_attention"] = True
    model = AxolotlInputConfig(**cfg)
    assert model.attn_implementation == "sdpa"
    assert getattr(model, "sdp_attention", None) in (None, False)


def test_legacy_sdp_attention_rejected_on_unvalidated_npu(monkeypatch):
    _activate_unvalidated_npu(monkeypatch)
    cfg = _cfg()
    cfg["sdp_attention"] = True
    with pytest.raises(NotImplementedError, match="sdpa"):
        AxolotlInputConfig(**cfg)


@pytest.mark.parametrize("flag", ["flash_attention", "xformers_attention"])
def test_legacy_unsupported_attention_flags_rejected_by_plugin_gate(monkeypatch, flag):
    _activate_npu(monkeypatch)
    with pytest.raises(NotImplementedError, match=f"{flag}|attn_implementation"):
        validate_npu_config(_cfg(**{flag: True}))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"attn_implementation": "flash_attention_2"}, "attn_implementation"),
        ({"context_parallel_size": 2}, "context_parallel_size"),
        ({"layer_offloading": True}, "layer_offloading"),
        (
            {
                "activation_checkpointing": {
                    "enabled": True,
                    "offload": {"hidden_states": "cpu"},
                }
            },
            "activation_checkpointing.offload.hidden_states",
        ),
    ],
)
def test_plugin_gate_rejects_unsupported_scope(monkeypatch, overrides, match):
    _activate_npu(monkeypatch)
    with pytest.raises(NotImplementedError, match=match):
        validate_npu_config(_cfg(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"activation_offloading": True},
        {"activation_offloading": "legacy"},
        {"gradient_checkpointing": "offload"},
        {
            "gradient_checkpointing": True,
            "activation_offloading": "hidden_states",
        },
    ],
)
def test_legacy_offload_keys_rejected_by_plugin_gate(monkeypatch, overrides):
    _activate_npu(monkeypatch)
    with pytest.raises(NotImplementedError):
        validate_npu_config(_cfg(**overrides))


@pytest.mark.parametrize(
    ("overrides", "key"),
    [
        ({"tf32": True}, "tf32"),
        (
            {
                "load_in_4bit": True,
                "adapter": "qlora",
                "lora_r": 16,
                "lora_alpha": 32,
                "lora_target_modules": ["q_proj"],
            },
            "load_in_4bit",
        ),
        (
            {
                "load_in_8bit": True,
                "adapter": "lora",
                "lora_r": 16,
                "lora_alpha": 32,
                "lora_target_modules": ["q_proj"],
            },
            "load_in_8bit",
        ),
    ],
)
def test_plugin_owned_non_attention_checks_reject(monkeypatch, overrides, key):
    _activate_npu(monkeypatch)
    with pytest.raises(NotImplementedError) as excinfo:
        validate_npu_config(_cfg(attn_implementation="sdpa", **overrides))
    message = str(excinfo.value)
    assert key in message
    assert "not supported on Ascend NPU" in message


@pytest.mark.parametrize("cls_kind", ["input", "wcap"])
def test_upstream_non_attention_checks_still_reject(monkeypatch, cls_kind):
    _activate_npu(monkeypatch)
    if cls_kind == "input":
        cfg = _cfg(attn_implementation="sdpa", optimizer="adamw_8bit")
        cls = AxolotlInputConfig
    else:
        cfg = _wcap_cfg(attn_implementation="sdpa", optimizer="adamw_8bit")
        cls = AxolotlConfigWCapabilities
    with pytest.raises(NotImplementedError) as excinfo:
        cls(**cfg)
    # Upstream's original wording (lowercase "npu") proves the upstream
    # validator still runs for fields the plugin does not own.
    assert "currently not supported in Ascend npu" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Dynamic merged classes and real validate_config path
# ---------------------------------------------------------------------------


def test_dynamic_merged_classes_and_validate_config_end_to_end(monkeypatch):
    from axolotl.integrations.config import merge_input_args
    from axolotl.utils.config import validate_config
    from axolotl.utils.dict import DictDefault

    _activate_npu(monkeypatch)

    _, merged_input = merge_input_args()
    model = merged_input(**_cfg(attn_implementation="sdpa"))
    assert model.attn_implementation == "sdpa"
    with pytest.raises(NotImplementedError, match="attn_implementation"):
        merged_input(**_cfg(attn_implementation="flash_attention_2"))
    with pytest.raises(NotImplementedError, match="context_parallel_size"):
        validate_npu_config(_cfg(context_parallel_size=2))

    # Real validate_config path with and without capabilities.
    out_with_caps = validate_config(
        DictDefault(_cfg(attn_implementation="sdpa")),
        capabilities=dict(CAPS),
        env_capabilities=dict(ENV_CAPS),
    )
    assert out_with_caps.attn_implementation == "sdpa"
    out_plain = validate_config(DictDefault(_cfg(attn_implementation="sdpa")))
    assert out_plain.attn_implementation == "sdpa"
    with pytest.raises(NotImplementedError):
        validate_config(DictDefault(_cfg(attn_implementation="flash_attention_2")))
    with pytest.raises(NotImplementedError):
        validate_config(DictDefault(_cfg(attn_implementation="sdpa", tf32=True)))


# ---------------------------------------------------------------------------
# Patch install/uninstall does not touch the upstream validator
# ---------------------------------------------------------------------------


def test_install_uninstall_do_not_touch_upstream_validator(monkeypatch):
    _activate_npu(monkeypatch)
    original_flag = validation_mod.is_torch_npu_available
    original_descriptor = SystemValidationMixin.__dict__["check_npu_config"]
    original_validator = AxolotlInputConfig.__pydantic_decorators__.model_validators[
        "check_npu_config"
    ].func

    npu_patches.install_patches()
    assert validation_mod.is_torch_npu_available is original_flag
    assert SystemValidationMixin.__dict__["check_npu_config"] is original_descriptor
    assert (
        AxolotlInputConfig.__pydantic_decorators__.model_validators[
            "check_npu_config"
        ].func
        is original_validator
    )

    npu_patches.uninstall_patches()
    assert validation_mod.is_torch_npu_available is original_flag
    assert SystemValidationMixin.__dict__["check_npu_config"] is original_descriptor
    assert (
        AxolotlInputConfig.__pydantic_decorators__.model_validators[
            "check_npu_config"
        ].func
        is original_validator
    )


def test_coexistence_with_other_plugin_patch_restored(monkeypatch):
    _activate_npu(monkeypatch)
    import axolotl.utils.schemas.config as schema_config

    calls = []

    def other_plugin_lora(auto_enable_getter):
        calls.append("other")
        return "other-result"

    monkeypatch.setattr(validation_mod, "lora_kernels_auto_enable", other_plugin_lora)
    monkeypatch.setattr(schema_config, "lora_kernels_auto_enable", other_plugin_lora)

    npu_patches.install_patches()
    assert npu_patches._INSTALLED is True

    getter = lambda key: None  # noqa: E731
    monkeypatch.setattr(npu_device, "is_npu_active", lambda: False)
    assert validation_mod.lora_kernels_auto_enable(getter) == "other-result"
    assert calls == ["other"]

    npu_patches.uninstall_patches()
    assert validation_mod.lora_kernels_auto_enable is other_plugin_lora
    assert schema_config.lora_kernels_auto_enable is other_plugin_lora
