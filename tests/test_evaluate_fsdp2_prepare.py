"""Tests for sharding the model under FSDP2 before a standalone evaluation."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from axolotl.evaluate import prepare_fsdp2_model_for_eval


def _make_trainer(is_fsdp_enabled=True, fsdp_version=2, prepared_models=()):
    trainer = MagicMock()
    trainer.is_fsdp_enabled = is_fsdp_enabled
    trainer.model = object()
    trainer.model_wrapped = trainer.model

    accelerator = trainer.accelerator
    accelerator._models = list(prepared_models)
    plugin = SimpleNamespace(fsdp_version=fsdp_version) if fsdp_version else None
    accelerator.state = SimpleNamespace(fsdp_plugin=plugin)
    accelerator.prepare.return_value = object()
    return trainer


def test_fsdp2_prepares_the_model_alone():
    trainer = _make_trainer()
    original_model = trainer.model

    prepare_fsdp2_model_for_eval(trainer)

    trainer.accelerator.prepare.assert_called_once_with(original_model)
    trainer.create_optimizer.assert_not_called()
    trainer._set_signature_columns_if_needed.assert_called_once_with()
    assert trainer.model is trainer.accelerator.prepare.return_value
    assert trainer.model_wrapped is trainer.model


@pytest.mark.parametrize(
    "trainer_kwargs",
    [
        {"prepared_models": (object(),)},
        {"fsdp_version": 1},
        {"is_fsdp_enabled": False, "fsdp_version": None},
    ],
    ids=["already_prepared", "fsdp1", "no_fsdp"],
)
def test_leaves_the_model_to_the_eval_loop(trainer_kwargs):
    trainer = _make_trainer(**trainer_kwargs)
    original_model = trainer.model

    prepare_fsdp2_model_for_eval(trainer)

    trainer.accelerator.prepare.assert_not_called()
    trainer._set_signature_columns_if_needed.assert_not_called()
    assert trainer.model is original_model


def test_signature_columns_come_from_the_unprepared_model():
    """accelerate returns a compiled module under torch_compile; its forward(*args,
    **kwargs) would make the dataloaders drop input_ids."""
    from transformers import Trainer

    class Model:
        def forward(self, input_ids=None, attention_mask=None, labels=None):
            pass

    class Compiled:
        def forward(self, *args, **kwargs):
            pass

    trainer = _make_trainer()
    trainer.model = Model()
    trainer._signature_columns = None
    trainer.label_names = []
    trainer._set_signature_columns_if_needed = lambda: (
        Trainer._set_signature_columns_if_needed(trainer)
    )
    trainer.accelerator.prepare.return_value = Compiled()

    prepare_fsdp2_model_for_eval(trainer)

    assert {"input_ids", "attention_mask", "labels"} <= set(trainer._signature_columns)
