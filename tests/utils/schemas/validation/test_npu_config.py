"""Tests for Ascend NPU config validation in check_npu_config."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from axolotl.utils.config import validate_config
from axolotl.utils.dict import DictDefault
from axolotl.utils.schemas import validation as validation_mod


def _set_fake_npu(
    monkeypatch,
    *,
    available: bool = True,
    names: tuple[str, ...] = ("Ascend910B3",),
    cuda_available: bool = False,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    npu = SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: len(names),
        get_device_name=lambda index: names[index],
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)


def _base_cfg():
    return DictDefault(
        base_model="HuggingFaceTB/SmolLM2-135M",
        learning_rate=1e-3,
        datasets=[{"path": "mhenrichsen/alpaca_2k_test", "type": "alpaca"}],
        micro_batch_size=1,
        gradient_accumulation_steps=1,
    )


def _activate_npu_validation(monkeypatch, *, validated: bool):
    monkeypatch.setattr(validation_mod, "is_torch_npu_available", lambda: True)
    monkeypatch.setattr(validation_mod, "_is_validated_ascend_npu", lambda: validated)


class TestValidatedAscendNpuHelper:
    def test_accepts_ascend_910b3(self, monkeypatch):
        _set_fake_npu(monkeypatch, names=("Ascend910B3",))
        assert validation_mod._is_validated_ascend_npu() is True

    def test_accepts_multi_card_ascend_910b3_and_whitespace(self, monkeypatch):
        _set_fake_npu(monkeypatch, names=(" Ascend910B3 ", "Ascend910B3"))
        assert validation_mod._is_validated_ascend_npu() is True

    @pytest.mark.parametrize(
        "names",
        [
            ("Ascend910B4",),
            ("Ascend910_9391",),
            ("Ascend910B3", "Ascend910B4"),
            (),
        ],
    )
    def test_rejects_unvalidated_or_mixed_devices(self, monkeypatch, names):
        _set_fake_npu(monkeypatch, names=names)
        assert validation_mod._is_validated_ascend_npu() is False

    def test_cuda_keeps_priority(self, monkeypatch):
        _set_fake_npu(monkeypatch, names=("Ascend910B3",), cuda_available=True)
        assert validation_mod._is_validated_ascend_npu() is False

    def test_unavailable_or_missing_npu(self, monkeypatch):
        _set_fake_npu(monkeypatch, available=False)
        assert validation_mod._is_validated_ascend_npu() is False
        monkeypatch.delattr(torch, "npu", raising=False)
        assert validation_mod._is_validated_ascend_npu() is False

    def test_probe_exception_is_not_validated(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        def _boom():
            raise RuntimeError("probe failed")

        monkeypatch.setattr(
            torch,
            "npu",
            SimpleNamespace(is_available=_boom),
            raising=False,
        )
        assert validation_mod._is_validated_ascend_npu() is False

    def test_device_name_exception_is_not_validated(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        def _boom(index):
            raise RuntimeError("device name probe failed")

        npu = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=_boom,
        )
        monkeypatch.setattr(torch, "npu", npu, raising=False)
        assert validation_mod._is_validated_ascend_npu() is False


class TestCheckNpuConfigAttention:
    def test_sdpa_allowed_on_validated_910b3(self, monkeypatch):
        _activate_npu_validation(monkeypatch, validated=True)
        validated = validate_config(
            _base_cfg() | DictDefault(attn_implementation="sdpa")
        )
        assert validated.attn_implementation == "sdpa"

    def test_sdpa_rejected_on_unvalidated_npu(self, monkeypatch):
        _activate_npu_validation(monkeypatch, validated=False)
        with pytest.raises(NotImplementedError, match="sdpa"):
            validate_config(_base_cfg() | DictDefault(attn_implementation="sdpa"))

    def test_other_unsupported_attention_still_rejected(self, monkeypatch):
        _activate_npu_validation(monkeypatch, validated=True)
        with pytest.raises(NotImplementedError, match="flash_attention_2"):
            validate_config(
                _base_cfg() | DictDefault(attn_implementation="flash_attention_2")
            )

    def test_legacy_sdp_attention_allowed_on_validated_910b3(self, monkeypatch):
        _activate_npu_validation(monkeypatch, validated=True)
        validated = validate_config(_base_cfg() | DictDefault(sdp_attention=True))
        assert validated.attn_implementation == "sdpa"

    def test_legacy_sdp_attention_rejected_on_unvalidated_npu(self, monkeypatch):
        _activate_npu_validation(monkeypatch, validated=False)
        with pytest.raises(NotImplementedError, match="sdpa"):
            validate_config(_base_cfg() | DictDefault(sdp_attention=True))

    def test_sdpa_allowed_when_npu_not_available(self, monkeypatch):
        monkeypatch.setattr(validation_mod, "is_torch_npu_available", lambda: False)
        validated = validate_config(
            _base_cfg() | DictDefault(attn_implementation="sdpa")
        )
        assert validated.attn_implementation == "sdpa"

    def test_cuda_host_with_torch_npu_keeps_upstream_rejection(self, monkeypatch):
        monkeypatch.setattr(validation_mod, "is_torch_npu_available", lambda: True)
        _set_fake_npu(monkeypatch, names=("Ascend910B3",), cuda_available=True)
        with pytest.raises(NotImplementedError, match="sdpa"):
            validate_config(_base_cfg() | DictDefault(attn_implementation="sdpa"))

    def test_legacy_flash_attention_rejected_on_validated_device(self, monkeypatch):
        _activate_npu_validation(monkeypatch, validated=True)
        with pytest.raises(NotImplementedError, match="flash_attention"):
            validate_config(_base_cfg() | DictDefault(flash_attention=True))


class TestCheckNpuConfigNonAttention:
    def test_quantization_and_tf32_still_rejected_on_validated_910b3(self, monkeypatch):
        _activate_npu_validation(monkeypatch, validated=True)
        with pytest.raises(NotImplementedError, match="tf32"):
            validate_config(_base_cfg() | DictDefault(tf32=True))
        with pytest.raises(NotImplementedError, match="load_in_4bit"):
            validate_config(
                _base_cfg()
                | DictDefault(
                    adapter="lora",
                    lora_r=16,
                    lora_alpha=32,
                    lora_target_modules=["q_proj"],
                    load_in_4bit=True,
                )
            )
        with pytest.raises(NotImplementedError, match="load_in_8bit"):
            validate_config(
                _base_cfg()
                | DictDefault(
                    adapter="lora",
                    lora_r=16,
                    lora_alpha=32,
                    lora_target_modules=["q_proj"],
                    load_in_8bit=True,
                )
            )

    def test_bit_optimizer_still_rejected_on_validated_910b3(self, monkeypatch):
        _activate_npu_validation(monkeypatch, validated=True)
        with pytest.raises(NotImplementedError, match="adamw_8bit"):
            validate_config(_base_cfg() | DictDefault(optimizer="adamw_8bit"))
