"""Tests for shared configuration lookup and entry-point helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from axolotl_npu import (
    config as npu_config,
    patches as npu_patches,
    plugin as plugin_mod,
)
from axolotl_npu._util import cfg_get


class _GetterWithDefault:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


class _GetterWithoutDefault:
    def __init__(self, values):
        self.values = values
        self.calls = []

    def get(self, key):
        self.calls.append(key)
        return self.values[key]


class _ExplodingGetter:
    def get(self, key, default=None):
        raise RuntimeError("getter failure")


class _ExplodingAttr:
    def __getattr__(self, name):
        raise RuntimeError("attr failure")


def test_cfg_get_none_config_returns_default():
    assert cfg_get(None, "missing") is None
    assert cfg_get(None, "missing", "fallback") == "fallback"


def test_cfg_get_mapping_semantics():
    assert cfg_get({"key": "value"}, "key") == "value"
    assert cfg_get({"key": None}, "key", "fallback") is None
    assert cfg_get({}, "key", "fallback") == "fallback"


def test_cfg_get_object_get_with_and_without_default():
    with_default = _GetterWithDefault({"key": "value"})
    assert cfg_get(with_default, "key") == "value"
    assert cfg_get(with_default, "missing", "fallback") == "fallback"

    without_default = _GetterWithoutDefault({"key": "value"})
    assert cfg_get(without_default, "key") == "value"
    assert without_default.calls == ["key"]
    assert cfg_get(without_default, "missing", "fallback") == "fallback"


def test_cfg_get_getattr_and_none_value():
    cfg = SimpleNamespace(key="value", none_value=None)
    assert cfg_get(cfg, "key") == "value"
    assert cfg_get(cfg, "none_value", "fallback") is None
    assert cfg_get(cfg, "missing", "fallback") == "fallback"


def test_cfg_get_swallows_lookup_failures():
    assert cfg_get(_ExplodingGetter(), "key", "fallback") == "fallback"
    assert cfg_get(_ExplodingAttr(), "key", "fallback") == "fallback"


def test_config_plugin_and_patches_share_cfg_get(monkeypatch):
    monkeypatch.setattr(plugin_mod.npu_device, "is_npu_active", lambda: True)

    plugin = plugin_mod.NpuPlugin()
    assert plugin.get_training_args({"optimizer": "adamw_torch_fused"}) == {
        "optim": "adamw_torch_npu_fused"
    }
    assert plugin.get_training_args(SimpleNamespace(optimizer="adamw_torch_fused")) == {
        "optim": "adamw_torch_npu_fused"
    }
    assert plugin.get_training_args(None) is None

    npu_config.validate_npu_config(
        SimpleNamespace(
            attn_implementation="sdpa", optimizer="adamw_torch", adapter="lora"
        )
    )
    with pytest.raises(NotImplementedError, match="sample_packing"):
        npu_config.validate_npu_config(SimpleNamespace(sample_packing=True))

    assert npu_patches._cfg_inference_flag({"inference": "true"}) is True
    assert npu_patches._cfg_inference_flag({"inference": "on"}) is True
    assert npu_patches._cfg_inference_flag(SimpleNamespace(inference=True)) is True
    assert npu_patches._cfg_inference_flag({"inference": "false"}) is False
    assert npu_patches._cfg_inference_flag({"inference": "off"}) is False
    assert npu_patches._cfg_inference_flag(None) is False
    assert npu_patches._cfg_inference_flag(object()) is False

    with pytest.raises(RuntimeError, match=r"normalize cfg\.inference"):
        npu_patches._cfg_set_inference(None, False)
