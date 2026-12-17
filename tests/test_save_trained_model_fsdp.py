"""CPU coverage for the FSDP branch of save_trained_model."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch.distributed.fsdp import StateDictType

from axolotl import train
from axolotl.train import save_trained_model
from axolotl.utils.dict import DictDefault


def _fsdp_trainer(tmp_path, plugin_type=StateDictType.FULL_STATE_DICT):
    # save_initial_configs writes config.json before training starts
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["FSDPLlamaForCausalLM"]})
    )
    plugin = SimpleNamespace(state_dict_type=plugin_type)

    def set_state_dict_type(state_dict_type=None):
        if state_dict_type is not None:
            plugin.state_dict_type = StateDictType[state_dict_type]

    plugin.set_state_dict_type = MagicMock(side_effect=set_state_dict_type)
    return SimpleNamespace(
        is_fsdp_enabled=True,
        accelerator=SimpleNamespace(
            state=SimpleNamespace(fsdp_plugin=plugin),
            is_main_process=True,
            wait_for_everyone=MagicMock(),
        ),
        save_model=MagicMock(),
    )


@pytest.mark.parametrize(
    "extra_cfg",
    [{}, {"fsdp": ["full_shard"]}],
    ids=["no_fsdp_keys", "legacy_fsdp_only"],
)
def test_fsdp_enabled_without_fsdp_config(tmp_path, monkeypatch, extra_cfg):
    last_checkpoint = MagicMock()
    monkeypatch.setattr(train, "determine_last_checkpoint", last_checkpoint)
    trainer = _fsdp_trainer(tmp_path)
    cfg = DictDefault({"output_dir": str(tmp_path), **extra_cfg})

    save_trained_model(cfg, trainer, torch.nn.Linear(1, 1))

    trainer.accelerator.state.fsdp_plugin.set_state_dict_type.assert_not_called()
    trainer.save_model.assert_called_once_with(str(tmp_path))
    last_checkpoint.assert_not_called()
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["architectures"] == ["LlamaForCausalLM"]


def test_sharded_plugin_without_fsdp_config_merges(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint-10"
    monkeypatch.setattr(
        train, "determine_last_checkpoint", MagicMock(return_value=str(checkpoint))
    )

    def fake_merge(checkpoint_dir, output_path):
        Path(output_path).mkdir()
        (Path(output_path) / "model.safetensors").write_text("weights")

    merge = MagicMock(side_effect=fake_merge)
    monkeypatch.setattr(
        "axolotl.cli.merge_sharded_fsdp_weights.merge_fsdp_weights", merge
    )
    trainer = _fsdp_trainer(tmp_path, StateDictType.SHARDED_STATE_DICT)
    cfg = DictDefault({"output_dir": str(tmp_path)})

    save_trained_model(cfg, trainer, torch.nn.Linear(1, 1))

    merge.assert_called_once_with(
        checkpoint_dir=str(checkpoint / "pytorch_model_fsdp_0"),
        output_path=str(tmp_path / "merged"),
    )
    assert (tmp_path / "model.safetensors").read_text() == "weights"
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize(
    "fsdp_config,plugin_type,expected_call,expected",
    [
        (
            {"state_dict_type": "FULL_STATE_DICT"},
            StateDictType.FULL_STATE_DICT,
            "FULL_STATE_DICT",
            "FULL_STATE_DICT",
        ),
        (
            {"state_dict_type": "SHARDED_STATE_DICT"},
            StateDictType.FULL_STATE_DICT,
            "SHARDED_STATE_DICT",
            "SHARDED_STATE_DICT",
        ),
        (
            {
                "state_dict_type": "SHARDED_STATE_DICT",
                "final_state_dict_type": "FULL_STATE_DICT",
            },
            StateDictType.SHARDED_STATE_DICT,
            "FULL_STATE_DICT",
            "FULL_STATE_DICT",
        ),
        # no type configured: accelerate's FSDP2 default is sharded
        (
            {"fsdp_version": 2},
            StateDictType.SHARDED_STATE_DICT,
            None,
            "SHARDED_STATE_DICT",
        ),
    ],
    ids=["full", "sharded", "final_overrides", "plugin_default"],
)
def test_fsdp_config_state_dict_type(
    tmp_path, monkeypatch, fsdp_config, plugin_type, expected_call, expected
):
    last_checkpoint = MagicMock(return_value=None)
    monkeypatch.setattr(train, "determine_last_checkpoint", last_checkpoint)
    trainer = _fsdp_trainer(tmp_path, plugin_type)
    cfg = DictDefault({"output_dir": str(tmp_path), "fsdp_config": fsdp_config})

    save_trained_model(cfg, trainer, torch.nn.Linear(1, 1))

    plugin = trainer.accelerator.state.fsdp_plugin
    plugin.set_state_dict_type.assert_called_once_with(expected_call)
    assert plugin.state_dict_type.name == expected
    trainer.save_model.assert_called_once_with(str(tmp_path))
    if expected == "SHARDED_STATE_DICT":
        last_checkpoint.assert_called_once_with(cfg, update=False)
    else:
        last_checkpoint.assert_not_called()
