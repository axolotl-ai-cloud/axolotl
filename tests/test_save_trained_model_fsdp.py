"""CPU coverage for the FSDP branch of save_trained_model."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from axolotl import train
from axolotl.train import save_trained_model
from axolotl.utils.dict import DictDefault


def _fsdp_trainer(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["FSDPLlamaForCausalLM"]})
    )
    plugin = SimpleNamespace(set_state_dict_type=MagicMock())
    return SimpleNamespace(
        is_fsdp_enabled=True,
        accelerator=SimpleNamespace(
            state=SimpleNamespace(fsdp_plugin=plugin),
            is_main_process=True,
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


@pytest.mark.parametrize(
    "fsdp_config,expected",
    [
        ({"state_dict_type": "FULL_STATE_DICT"}, "FULL_STATE_DICT"),
        ({"state_dict_type": "SHARDED_STATE_DICT"}, "SHARDED_STATE_DICT"),
        (
            {
                "state_dict_type": "SHARDED_STATE_DICT",
                "final_state_dict_type": "FULL_STATE_DICT",
            },
            "FULL_STATE_DICT",
        ),
    ],
)
def test_fsdp_config_state_dict_type(tmp_path, monkeypatch, fsdp_config, expected):
    last_checkpoint = MagicMock(return_value=None)
    monkeypatch.setattr(train, "determine_last_checkpoint", last_checkpoint)
    trainer = _fsdp_trainer(tmp_path)
    cfg = DictDefault({"output_dir": str(tmp_path), "fsdp_config": fsdp_config})

    save_trained_model(cfg, trainer, torch.nn.Linear(1, 1))

    trainer.accelerator.state.fsdp_plugin.set_state_dict_type.assert_called_once_with(
        expected
    )
    trainer.save_model.assert_called_once_with(str(tmp_path))
    if expected == "SHARDED_STATE_DICT":
        last_checkpoint.assert_called_once_with(cfg, update=False)
    else:
        last_checkpoint.assert_not_called()
