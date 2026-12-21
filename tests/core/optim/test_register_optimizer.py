"""Optimizers added with register_optimizer or through axolotl.optimizers entry points."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

import axolotl.core.optim.registry as registry
from axolotl.core.builders import HFCausalTrainerBuilder
from axolotl.core.optim import (
    OPTIMIZER_ENTRY_POINT_GROUP,
    OPTIMIZERS,
    register_optimizer,
)
from axolotl.utils.dict import DictDefault


def _sgd(hparams, ctx, kwargs, adam_kwargs):
    return torch.optim.SGD


@pytest.fixture
def installed(monkeypatch):
    """Entry points the registry sees; registrations made by a test are dropped after it."""
    monkeypatch.setattr(OPTIMIZERS, "_entries", dict(OPTIMIZERS._entries))
    monkeypatch.setattr(OPTIMIZERS, "_entry_points_checked", set())
    points: list = []
    scans: list[str] = []

    def entry_points(*, group):
        scans.append(group)
        return list(points)

    monkeypatch.setattr(registry, "entry_points", entry_points)
    return SimpleNamespace(points=points, scans=scans)


def _entry_point(name, load):
    return SimpleNamespace(
        name=name, value=f"my_package.optim:{name}", load=MagicMock(side_effect=load)
    )


def test_builder_resolves_registered_optimizer(installed):
    @register_optimizer("my_sgd")
    def _my_sgd(hparams, ctx, kwargs, adam_kwargs):
        kwargs["momentum"] = ctx.get("my_sgd_momentum")
        return torch.optim.SGD

    cfg = DictDefault(
        {
            "optimizer": "my_sgd",
            "my_sgd_momentum": 0.9,
            "optim_args": {"nesterov": True},
        }
    )
    builder = HFCausalTrainerBuilder(cfg, nn.Linear(2, 2), MagicMock())
    training_args_kwargs = {"learning_rate": 1e-3, "weight_decay": 0.01}
    trainer_kwargs: dict = {}

    builder._configure_optimizer(training_args_kwargs, trainer_kwargs)

    assert trainer_kwargs["optimizer_cls_and_kwargs"] == (
        torch.optim.SGD,
        {"lr": 1e-3, "weight_decay": 0.01, "momentum": 0.9, "nesterov": True},
    )
    assert "optim" not in training_args_kwargs


def test_entry_point_loads_on_first_lookup_of_its_name(installed):
    point = _entry_point("ep_sgd", lambda: register_optimizer("ep_sgd")(_sgd))
    installed.points.append(point)

    assert OPTIMIZERS.is_custom("muon")
    assert installed.scans == []
    for _ in range(2):
        assert OPTIMIZERS.is_custom("ep_sgd")
        assert not OPTIMIZERS.is_custom("adamw_torch")

    point.load.assert_called_once_with()
    assert installed.scans == [OPTIMIZER_ENTRY_POINT_GROUP] * 2
    assert OPTIMIZERS.get("adamw_torch").name == "adamw_torch"


def test_failed_entry_point_import_registers_nothing(installed):
    def load():
        register_optimizer("ep_sgd")(_sgd)
        raise ImportError("missing dependency")

    installed.points.append(_entry_point("ep_sgd", load))
    for _ in range(2):
        with pytest.raises(ImportError, match="missing dependency"):
            OPTIMIZERS.is_custom("ep_sgd")
    assert "ep_sgd" not in OPTIMIZERS.names()


@pytest.mark.parametrize(
    "points,match",
    [
        ([("ep_sgd", lambda: None)], "did not register optimizer 'ep_sgd'"),
        (
            [("ep_sgd", lambda: None), ("ep_sgd", lambda: None)],
            "several axolotl.optimizers entry points are named 'ep_sgd'",
        ),
    ],
    ids=["unregistered", "duplicate"],
)
def test_bad_entry_points_raise(installed, points, match):
    installed.points.extend(_entry_point(name, load) for name, load in points)
    with pytest.raises(ValueError, match=match):
        OPTIMIZERS.is_custom("ep_sgd")


@pytest.mark.parametrize(
    "name,match",
    [
        ("sinkgd", "'sinkgd' is already registered"),
        ("adamw_torch", "'adamw_torch' is a transformers optimizer"),
    ],
)
def test_taken_names_need_replace(installed, name, match):
    with pytest.raises(ValueError, match=match):
        register_optimizer(name)(_sgd)

    register_optimizer(name, replace=True)(_sgd)

    optimizer_cls, _ = OPTIMIZERS.get(name).resolve(
        {"learning_rate": 1e-3, "weight_decay": 0.0}, registry.OptimContext(cfg={})
    )
    assert optimizer_cls is torch.optim.SGD
