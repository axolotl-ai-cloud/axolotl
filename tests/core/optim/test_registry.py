"""The built-in optimizer registry entries and the builder's use of them."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any
from unittest.mock import ANY, MagicMock

import pytest
import torch
from torch import nn

import axolotl.core.builders.base as builder_base
from axolotl.core.builders import HFCausalTrainerBuilder
from axolotl.core.optim import (
    OPTIMIZERS,
    OptimContext,
    parse_legacy_optim_args,
    resolve_optimizer_cls_and_kwargs,
)
from axolotl.utils.dict import DictDefault
from axolotl.utils.schemas.enums import CustomSupportedOptimizers

HPARAMS = {
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "adam_beta1": 0.85,
    "adam_beta2": 0.97,
    "adam_beta3": 0.999,
    "adam_epsilon": 1e-7,
    "adam_epsilon2": 1e-15,
    "dion_learning_rate": 0.01,
    "dion_momentum": 0.95,
}
BASE = {"lr": 2e-5, "weight_decay": 0.01}
ADAM = {"betas": (0.85, 0.97), "eps": 1e-7}
FACTORY = "param_groups_factory"

# name -> (module, class, kind, kwargs besides lr and weight_decay), resolved from HPARAMS
# without a mesh
EXPECTED: dict[str, tuple[str, str, str, dict[str, Any]]] = {
    "muon": ("axolotl.contribs.mit.muon", "MuonOptimizerFactory", FACTORY, ADAM),
    "muon_8bit": (
        "axolotl.utils.optimizers.muon_8bit",
        "Muon8bitOptimizerFactory",
        FACTORY,
        {"device_mesh": None, **ADAM},
    ),
    "dion": (
        "axolotl.contribs.mit.dion",
        "DionOptimizerFactory",
        FACTORY,
        {"dion_lr": 0.01, "dion_mu": 0.95, **ADAM},
    ),
    "sinkgd": (
        "axolotl.utils.optimizers.sinkgd",
        "SinkGDOptimizerFactory",
        FACTORY,
        ADAM,
    ),
    "polora": (
        "axolotl.utils.optimizers.polora",
        "PoloraOptimizerFactory",
        "opaque",
        {},
    ),
    "optimi_adamw": ("optimi", "AdamW", "class", {"foreach": False, **ADAM}),
    "ao_adamw_fp8": ("torchao.optim.adam", "AdamWFp8", "class", ADAM),
    "ao_adamw_4bit": ("torchao.optim.adam", "AdamW4bit", "class", ADAM),
    "ao_adamw_8bit": ("torchao.optim.adam", "AdamW8bit", "class", ADAM),
    "adopt_adamw": (
        "axolotl.utils.optimizers.adopt",
        "ADOPT",
        "class",
        {"decouple": True, **ADAM},
    ),
    "adamc": ("axolotl.utils.optimizers.adamc", "AdamC", "class", ADAM),
    "adam_mini": (
        "axolotl.utils.optimizers.adam_mini",
        "AdamMiniOptimizerFactory",
        "opaque",
        ADAM,
    ),
    "came_pytorch": (
        "came_pytorch",
        "CAME",
        "class",
        {"betas": (0.85, 0.97, 0.999), "eps": (1e-7, 1e-15)},
    ),
    "q_galore_adamw8bit": (
        "q_galore_torch",
        "QGaLoreAdamW8bit",
        "opaque",
        {"params": ANY, **ADAM},
    ),
    "flash_adamw": ("flashoptim", "FlashAdamW", "class", ADAM),
    "flash_adam": ("flashoptim", "FlashAdam", "class", ADAM),
    "flash_sgd": ("flashoptim", "FlashSGD", "class", {}),
    "flash_sgdw": ("flashoptim", "FlashSGDW", "class", {}),
    "flash_lion": ("flashoptim", "FlashLion", "class", {"betas": (0.85, 0.97)}),
    "scao": ("scao", "SCAO", "class", ADAM),
}
MESH_NAMES = {"muon", "muon_8bit", "dion", "sinkgd"}

# modules the entries import that may not be installed, with the classes they provide
OPTIONAL_MODULES = {
    "optimi": ("AdamW",),
    "came_pytorch": ("CAME",),
    "flashoptim": ("FlashAdamW", "FlashAdam", "FlashSGD", "FlashSGDW", "FlashLion"),
    "scao": ("SCAO",),
    "q_galore_torch": ("QGaLoreAdamW8bit",),
    "torchao.optim.adam": ("AdamWFp8", "AdamW4bit", "AdamW8bit"),
    "axolotl.contribs.mit.muon": ("MuonOptimizerFactory",),
    "axolotl.contribs.mit.muon.dist_muon": ("DistMuonOptimizerFactory",),
    "axolotl.contribs.mit.dion": ("DionOptimizerFactory",),
}


@pytest.fixture(autouse=True)
def optional_modules(monkeypatch):
    for module, classes in OPTIONAL_MODULES.items():
        try:
            importlib.import_module(module)
        except ImportError:
            stub = types.ModuleType(module)
            for cls_name in classes:
                setattr(stub, cls_name, type(cls_name, (), {}))
            monkeypatch.setitem(sys.modules, module, stub)

    import axolotl.utils.optimizers.qgalore as qgalore

    monkeypatch.setattr(qgalore, "patch_q_galore_for_modern_bnb", lambda: None)


class _MeshCalls:
    def __init__(self, mesh: Any):
        self.mesh = mesh
        self.calls = 0

    def __call__(self, cfg=None):
        self.calls += 1
        return (None, None) if self.mesh is None else (object(), self.mesh)


def _model() -> nn.Module:
    return nn.ModuleDict({"attn": nn.Linear(4, 4), "mlp": nn.Linear(4, 4)})


def _cls(module: str, name: str) -> Any:
    return getattr(importlib.import_module(module), name)


def _skip_sinkgd_without_torchao(name: str) -> None:
    # sinkgd subclasses torchao internals, so a stub module is not enough
    if name == "sinkgd":
        pytest.importorskip("torchao.optim.quant_utils")


def test_every_enum_member_has_an_entry():
    names = {member.value for member in CustomSupportedOptimizers}
    assert set(OPTIMIZERS.names()) == set(EXPECTED) == names


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_entry_resolves(name):
    _skip_sinkgd_without_torchao(name)
    module, cls_name, kind, extra = EXPECTED[name]
    mesh_calls = _MeshCalls(None)
    optimizer_cls, kwargs = resolve_optimizer_cls_and_kwargs(
        name,
        cfg={"optim_target_modules": ["attn", "mlp"], "qgalore_rank": 2},
        training_args_kwargs=HPARAMS,
        model=_model(),
        mesh_provider=mesh_calls,
    )
    assert optimizer_cls is _cls(module, cls_name)
    assert kwargs == {**BASE, **extra}
    assert OPTIMIZERS.get(name).kind == kind
    assert mesh_calls.calls == (name in MESH_NAMES)


@pytest.mark.parametrize(
    "name,cfg,module,cls_name,with_mesh",
    [
        (
            "muon",
            {},
            "axolotl.contribs.mit.muon.dist_muon",
            "DistMuonOptimizerFactory",
            True,
        ),
        (
            "muon_8bit",
            {},
            "axolotl.utils.optimizers.muon_8bit",
            "Muon8bitOptimizerFactory",
            True,
        ),
        ("dion", {}, "axolotl.contribs.mit.dion", "DionOptimizerFactory", True),
        (
            "sinkgd",
            {},
            "axolotl.utils.optimizers.sinkgd",
            "DistSinkGDOptimizerFactory",
            True,
        ),
        # FSDP shards into DTensors even without a mesh
        (
            "sinkgd",
            {"fsdp_config": {"fsdp_version": 2}},
            "axolotl.utils.optimizers.sinkgd",
            "DistSinkGDOptimizerFactory",
            False,
        ),
    ],
    ids=["muon", "muon_8bit", "dion", "sinkgd", "sinkgd_fsdp_no_mesh"],
)
def test_mesh_selects_distributed_variant(name, cfg, module, cls_name, with_mesh):
    _skip_sinkgd_without_torchao(name)
    mesh_calls = _MeshCalls(object() if with_mesh else None)
    optimizer_cls, kwargs = resolve_optimizer_cls_and_kwargs(
        name, cfg=cfg, training_args_kwargs=HPARAMS, mesh_provider=mesh_calls
    )
    assert optimizer_cls is _cls(module, cls_name)
    assert kwargs.get("device_mesh") is mesh_calls.mesh
    assert mesh_calls.calls == 1


@pytest.mark.parametrize(
    "optim_args,expected",
    [
        ({"lr": 0.5, "foo": 3}, {"lr": 0.5, "foo": 3}),
        ("lr=0.5, foo=3", {"lr": "0.5", "foo": "3"}),
    ],
    ids=["dict", "string"],
)
def test_optim_args_are_applied_last(optim_args, expected):
    _, kwargs = resolve_optimizer_cls_and_kwargs(
        "adamc", cfg={"optim_args": optim_args}, training_args_kwargs=HPARAMS
    )
    assert kwargs == {**BASE, **ADAM, **expected}


@pytest.mark.parametrize(
    "adam,expected",
    [
        ({}, {}),
        ({"adam_beta1": 0.0, "adam_beta2": 0.95}, {"betas": (0.0, 0.95)}),
        ({"adam_beta2": 0.95}, {"betas": (0.9, 0.95)}),
        ({"adam_beta1": 0.85}, {"betas": (0.85, 0.999)}),
        ({"adam_epsilon": 0.0}, {"eps": 0.0}),
    ],
    ids=["unset", "zero_beta1", "beta2_only", "beta1_only", "zero_eps"],
)
def test_adam_hparams_keep_zero_and_single_values(adam, expected):
    # the pre-registry chain dropped these (truthiness check, both betas required)
    _, kwargs = resolve_optimizer_cls_and_kwargs(
        "adopt_adamw",
        cfg={},
        training_args_kwargs={"learning_rate": 2e-5, "weight_decay": 0.0, **adam},
    )
    assert {key: kwargs[key] for key in ("betas", "eps") if key in kwargs} == expected


def test_flash_lion_without_betas():
    _, kwargs = resolve_optimizer_cls_and_kwargs(
        "flash_lion",
        cfg={},
        training_args_kwargs={"learning_rate": 2e-5, "weight_decay": 0.01},
    )
    assert kwargs == BASE


@pytest.mark.parametrize("missing", ["dion_learning_rate", "dion_momentum"])
def test_dion_without_lr_or_momentum_raises(missing):
    hparams = {key: value for key, value in HPARAMS.items() if key != missing}
    with pytest.raises(KeyError, match=missing):
        resolve_optimizer_cls_and_kwargs("dion", cfg={}, training_args_kwargs=hparams)


def test_unknown_name_raises():
    with pytest.raises(ValueError, match="Unhandled optimizer: nope"):
        resolve_optimizer_cls_and_kwargs("nope", cfg={}, training_args_kwargs=HPARAMS)


def _configure_optimizer(cfg: dict, training_args_kwargs: dict) -> dict:
    builder = HFCausalTrainerBuilder(DictDefault(cfg), _model(), MagicMock())
    trainer_kwargs: dict = {}
    builder._configure_optimizer(training_args_kwargs, trainer_kwargs)
    return trainer_kwargs


def test_builder_passes_custom_optimizers_to_the_trainer(monkeypatch):
    mesh_calls = _MeshCalls(object())
    monkeypatch.setattr(builder_base, "build_parallelism_config", mesh_calls)
    training_args_kwargs = dict(HPARAMS)

    trainer_kwargs = _configure_optimizer({"optimizer": "muon"}, training_args_kwargs)

    optimizer_cls, kwargs = trainer_kwargs["optimizer_cls_and_kwargs"]
    assert optimizer_cls is _cls(
        "axolotl.contribs.mit.muon.dist_muon", "DistMuonOptimizerFactory"
    )
    assert kwargs == {**BASE, "device_mesh": mesh_calls.mesh, **ADAM}
    assert mesh_calls.calls == 1
    assert training_args_kwargs == HPARAMS


@pytest.mark.parametrize(
    "optim_args,expected",
    [(None, None), ({"foo": 3, "flag": True}, "foo=3,flag=True"), ("foo=3", "foo=3")],
    ids=["unset", "dict", "string"],
)
def test_builder_hands_transformers_names_to_training_args(optim_args, expected):
    training_args_kwargs = dict(HPARAMS)

    trainer_kwargs = _configure_optimizer(
        {"optimizer": "adamw_torch_fused", "optim_args": optim_args},
        training_args_kwargs,
    )

    assert trainer_kwargs == {}
    assert training_args_kwargs.pop("optim") == "adamw_torch_fused"
    assert training_args_kwargs.pop("optim_args", None) == expected
    assert training_args_kwargs == HPARAMS


def test_builder_imports_torchdistx_for_anyprecision(monkeypatch, tmp_path):
    (tmp_path / "torchdistx.py").write_text("")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "torchdistx", raising=False)

    _configure_optimizer(
        {"optimizer": "adamw_anyprecision", "torchdistx_path": str(tmp_path)},
        dict(HPARAMS),
    )

    assert str(tmp_path) in sys.path
    assert sys.modules.pop("torchdistx").__file__ == str(tmp_path / "torchdistx.py")


@pytest.mark.parametrize(
    "value,expected",
    [
        ("a=1,b=two", {"a": "1", "b": "two"}),
        (" a = 1 , b=2 ", {"a": "1", "b": "2"}),
        ("a=1,a=2", {"a": "2"}),
        ("a=", {"a": ""}),
        ({"a": 1, "b": "x"}, {"a": 1, "b": "x"}),
    ],
)
def test_parse_legacy_optim_args(value, expected):
    assert parse_legacy_optim_args(value) == expected


@pytest.mark.parametrize("value", ["a=1,", "a=b=c", "a"])
def test_malformed_optim_args_raise(value):
    with pytest.raises(ValueError, match="values to unpack"):
        parse_legacy_optim_args(value)


@pytest.mark.parametrize(
    "name,module,cls_name",
    [
        ("adopt_adamw", "axolotl.utils.optimizers.adopt", "ADOPT"),
        ("adamc", "axolotl.utils.optimizers.adamc", "AdamC"),
    ],
)
def test_class_entry_builds_from_param_groups(name, module, cls_name):
    model = nn.Linear(4, 4)
    groups = [
        {"params": [model.weight], "weight_decay": 0.1},
        {"params": [model.bias], "weight_decay": 0.0, "lr": 1e-4},
    ]
    hparams = {"learning_rate": 1e-3, "weight_decay": 0.01, "optim_args": {"eps": 1e-6}}
    optimizer = OPTIMIZERS.get(name).build(groups, hparams, OptimContext(cfg={}))
    assert type(optimizer) is _cls(module, cls_name)
    assert [g["weight_decay"] for g in optimizer.param_groups] == [0.1, 0.0]
    assert [g["lr"] for g in optimizer.param_groups] == [1e-3, 1e-4]
    assert optimizer.param_groups[0]["eps"] == 1e-6
    assert optimizer.param_groups[0]["params"] == [model.weight]
    model(torch.ones(1, 4)).sum().backward()
    optimizer.step()


@pytest.mark.parametrize("name", ["muon", "muon_8bit", "dion", "sinkgd", "polora"])
def test_non_class_entries_do_not_build_yet(name):
    with pytest.raises(NotImplementedError, match=name):
        OPTIMIZERS.get(name).build([], {}, OptimContext(cfg={}))


@pytest.mark.parametrize("owned", ["params", "model", "optimizer_dict"])
def test_transformers_entry_with_its_own_params_does_not_build(monkeypatch, owned):
    from transformers import Trainer

    monkeypatch.setattr(
        Trainer,
        "get_optimizer_cls_and_kwargs",
        staticmethod(lambda args, model=None: (torch.optim.SGD, {owned: []})),
    )
    ctx = OptimContext(cfg={}, training_args=types.SimpleNamespace())
    with pytest.raises(NotImplementedError, match=f"'galore_adamw' sets {owned} "):
        OPTIMIZERS.get("galore_adamw").build([], {}, ctx)


def test_transformers_entry_resolves(tmp_path):
    from transformers import TrainingArguments

    args = TrainingArguments(
        output_dir=str(tmp_path),
        optim="adafactor",
        learning_rate=3e-4,
        adam_beta1=0.8,
        adam_beta2=0.9,
        adam_epsilon=1e-6,
        report_to=[],
    )
    ctx = OptimContext(cfg={}, training_args=args)
    assert not OPTIMIZERS.is_custom("adamw_torch")
    cls, kwargs = OPTIMIZERS.get("adamw_torch").resolve({}, ctx)
    assert cls is torch.optim.AdamW
    assert kwargs == {"lr": 3e-4, "betas": (0.8, 0.9), "eps": 1e-6}
    assert args.optim == "adafactor"

    cls, kwargs = OPTIMIZERS.get("adamw_torch_fused").resolve(
        {"optim_args": {"amsgrad": True}}, ctx
    )
    assert cls is torch.optim.AdamW
    assert kwargs["fused"] is True

    model = nn.Linear(2, 2)
    optimizer = OPTIMIZERS.get("adamw_torch").build(
        [{"params": list(model.parameters())}], {}, ctx
    )
    assert type(optimizer) is torch.optim.AdamW
    assert optimizer.param_groups[0]["betas"] == (0.8, 0.9)
