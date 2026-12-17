"""The optimizer registry reproduces the builder's pre-registry optimizer resolution exactly."""

from __future__ import annotations

import copy
import importlib
import itertools
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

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

from tests.core.strict_equal import same

CUSTOM = [opt.value for opt in CustomSupportedOptimizers]

# name -> modules the incumbent branch imports that may be absent
OPTIONAL_DEPS = {
    "optimi_adamw": ("optimi",),
    "ao_adamw_fp8": ("torchao.optim.adam",),
    "ao_adamw_4bit": ("torchao.optim.adam",),
    "ao_adamw_8bit": ("torchao.optim.adam",),
    "came_pytorch": ("came_pytorch",),
    "q_galore_adamw8bit": ("q_galore_torch",),
    "flash_adamw": ("flashoptim",),
    "flash_adam": ("flashoptim",),
    "flash_sgd": ("flashoptim",),
    "flash_sgdw": ("flashoptim",),
    "flash_lion": ("flashoptim",),
    "scao": ("scao",),
    "muon": ("axolotl.contribs.mit.muon", "axolotl.contribs.mit.muon.dist_muon"),
    "dion": ("axolotl.contribs.mit.dion",),
}
STUB_CLASSES = {
    "optimi": ("AdamW",),
    "came_pytorch": ("CAME",),
    "flashoptim": ("FlashAdamW", "FlashAdam", "FlashSGD", "FlashSGDW", "FlashLion"),
    "scao": ("SCAO",),
    "q_galore_torch": ("QGaLoreAdamW8bit",),
}

EXPECTED_KINDS = {
    "muon": "param_groups_factory",
    "muon_8bit": "param_groups_factory",
    "dion": "param_groups_factory",
    "sinkgd": "param_groups_factory",
    "q_galore_adamw8bit": "opaque",
    "polora": "opaque",
    "adam_mini": "opaque",
}


# the oracle resolves this at call time; tests replace it
build_parallelism_config: Any = None


class _IncumbentBuilder:
    """The builder's optimizer resolution before the registry, frozen as the parity oracle."""

    def __init__(self, cfg, model):
        self.cfg = cfg
        self.model = model

    def _configure_optimizer(self, training_args_kwargs: dict, trainer_kwargs: dict):
        def _configure_custom_optimizer(
            training_args_kwargs: dict, trainer_kwargs: dict
        ):
            # Common optimizer kwargs
            optimizer_kwargs = {
                "lr": training_args_kwargs["learning_rate"],
                "weight_decay": training_args_kwargs["weight_decay"],
            }

            # Adam-specific kwargs
            adam_kwargs: dict = {}
            if training_args_kwargs.get("adam_beta1") and training_args_kwargs.get(
                "adam_beta2"
            ):
                adam_kwargs["betas"] = (
                    training_args_kwargs.get("adam_beta1"),
                    training_args_kwargs.get("adam_beta2"),
                )
            if training_args_kwargs.get("adam_epsilon"):
                adam_kwargs["eps"] = training_args_kwargs.get("adam_epsilon")

            optimizer_cls: Any
            if self.cfg.optimizer in ("muon", "muon_8bit"):
                _, device_mesh = build_parallelism_config(self.cfg)

                if self.cfg.optimizer == "muon_8bit":
                    from axolotl.utils.optimizers.muon_8bit import (
                        Muon8bitOptimizerFactory,
                    )

                    optimizer_cls = Muon8bitOptimizerFactory
                    optimizer_kwargs["device_mesh"] = device_mesh
                elif device_mesh is not None:
                    from axolotl.contribs.mit.muon.dist_muon import (
                        DistMuonOptimizerFactory,
                    )

                    optimizer_cls = DistMuonOptimizerFactory
                    optimizer_kwargs["device_mesh"] = device_mesh
                else:
                    from axolotl.contribs.mit.muon import (
                        MuonOptimizerFactory,
                    )

                    optimizer_cls = MuonOptimizerFactory

                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "dion":
                from axolotl.contribs.mit.dion import (
                    DionOptimizerFactory,
                )

                optimizer_cls = DionOptimizerFactory
                optimizer_kwargs["dion_lr"] = training_args_kwargs["dion_learning_rate"]
                optimizer_kwargs["dion_mu"] = training_args_kwargs["dion_momentum"]
                optimizer_kwargs.update(adam_kwargs)
                _, device_mesh = build_parallelism_config(self.cfg)
                if device_mesh is not None:
                    optimizer_kwargs["device_mesh"] = device_mesh
            elif self.cfg.optimizer == "sinkgd":
                _, device_mesh = build_parallelism_config(self.cfg)

                # FSDP shards the weights into DTensors even when the parallelism config
                # yields no mesh (pure expert parallelism shards over the ep axis)
                if device_mesh is not None or self.cfg.fsdp_config:
                    from axolotl.utils.optimizers.sinkgd import (
                        DistSinkGDOptimizerFactory,
                    )

                    optimizer_cls = DistSinkGDOptimizerFactory
                    if device_mesh is not None:
                        optimizer_kwargs["device_mesh"] = device_mesh
                else:
                    from axolotl.utils.optimizers.sinkgd import SinkGDOptimizerFactory

                    optimizer_cls = SinkGDOptimizerFactory
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "polora":
                from axolotl.utils.optimizers.polora import PoloraOptimizerFactory

                optimizer_cls = PoloraOptimizerFactory
            elif self.cfg.optimizer == "optimi_adamw":
                from optimi import AdamW

                optimizer_kwargs["foreach"] = False
                optimizer_cls = AdamW
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "ao_adamw_fp8":
                from torchao.optim.adam import AdamWFp8

                optimizer_cls = AdamWFp8
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "ao_adamw_4bit":
                from torchao.optim.adam import AdamW4bit

                optimizer_cls = AdamW4bit
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "ao_adamw_8bit":
                from torchao.optim.adam import AdamW8bit

                optimizer_cls = AdamW8bit
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "adopt_adamw":
                from axolotl.utils.optimizers.adopt import ADOPT

                optimizer_cls = ADOPT
                adam_kwargs["decouple"] = True
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "adamc":
                from axolotl.utils.optimizers.adamc import AdamC

                optimizer_cls = AdamC
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "adam_mini":
                from axolotl.utils.optimizers.adam_mini import AdamMiniOptimizerFactory

                optimizer_cls = AdamMiniOptimizerFactory
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "came_pytorch":
                from came_pytorch import CAME

                optimizer_cls = CAME

                beta1 = training_args_kwargs.get("adam_beta1", 0.9)
                beta2 = training_args_kwargs.get("adam_beta2", 0.999)
                beta3 = training_args_kwargs.get("adam_beta3", 0.9999)
                eps1 = training_args_kwargs.get("adam_epsilon", 1e-30)
                eps2 = training_args_kwargs.get("adam_epsilon2", 1e-16)
                adam_kwargs["betas"] = (beta1, beta2, beta3)
                adam_kwargs["eps"] = (eps1, eps2)

                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "q_galore_adamw8bit":
                from axolotl.utils.optimizers.qgalore import (
                    build_qgalore_param_groups,
                    patch_q_galore_for_modern_bnb,
                )

                patch_q_galore_for_modern_bnb()
                from q_galore_torch import QGaLoreAdamW8bit

                optimizer_cls = QGaLoreAdamW8bit
                optimizer_kwargs["params"] = build_qgalore_param_groups(
                    self.model,
                    self.cfg.optim_target_modules,
                    rank=self.cfg.qgalore_rank,
                    update_proj_gap=self.cfg.qgalore_update_proj_gap,
                    scale=self.cfg.qgalore_scale,
                    proj_type=self.cfg.qgalore_proj_type,
                    proj_quant=self.cfg.qgalore_proj_quant,
                    proj_bits=self.cfg.qgalore_proj_bits,
                    proj_group_size=self.cfg.qgalore_proj_group_size,
                    cos_threshold=self.cfg.qgalore_cos_threshold,
                    gamma_proj=self.cfg.qgalore_gamma_proj,
                    queue_size=self.cfg.qgalore_queue_size,
                )

                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "flash_adamw":
                from flashoptim import FlashAdamW

                optimizer_cls = FlashAdamW
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "flash_adam":
                from flashoptim import FlashAdam

                optimizer_cls = FlashAdam
                optimizer_kwargs.update(adam_kwargs)
            elif self.cfg.optimizer == "flash_sgd":
                from flashoptim import FlashSGD

                optimizer_cls = FlashSGD
            elif self.cfg.optimizer == "flash_sgdw":
                from flashoptim import FlashSGDW

                optimizer_cls = FlashSGDW
            elif self.cfg.optimizer == "flash_lion":
                from flashoptim import FlashLion

                optimizer_cls = FlashLion
                if "betas" in adam_kwargs:
                    optimizer_kwargs["betas"] = adam_kwargs["betas"]
            elif self.cfg.optimizer == "scao":
                from scao import SCAO

                optimizer_cls = SCAO
                optimizer_kwargs.update(adam_kwargs)
            else:
                raise ValueError(
                    f"Unhandled optimizer: {self.cfg.optimizer}. Please raise an Issue."
                )

            # Parse any additional optimizer args from config
            if self.cfg.optim_args:
                if isinstance(self.cfg.optim_args, dict):
                    optimizer_kwargs.update(self.cfg.optim_args)
                else:
                    # Parse string format "key1=value1,key2=value2"
                    for mapping in self.cfg.optim_args.replace(" ", "").split(","):
                        key, value = mapping.split("=")
                        optimizer_kwargs[key] = value

            # Note: This is not used in training_args_kwargs, but in trainer_kwargs
            trainer_kwargs["optimizer_cls_and_kwargs"] = (
                optimizer_cls,
                optimizer_kwargs,
            )

        # Handle custom optimizer
        custom_supported_optimizers = [opt.value for opt in CustomSupportedOptimizers]
        if self.cfg.optimizer in custom_supported_optimizers:
            _configure_custom_optimizer(training_args_kwargs, trainer_kwargs)
        else:
            # Use transformers' optimizer
            training_args_kwargs["optim"] = self.cfg.optimizer

            # Parse any additional optimizer args from config
            if self.cfg.optim_args:
                if isinstance(self.cfg.optim_args, dict):
                    optim_args = ",".join(
                        [f"{key}={value}" for key, value in self.cfg.optim_args.items()]
                    )
                else:
                    optim_args = self.cfg.optim_args
                training_args_kwargs["optim_args"] = optim_args

            if (
                self.cfg.optimizer == "adamw_anyprecision"
                and Path(self.cfg.torchdistx_path).exists()
            ):
                sys.path.append(self.cfg.torchdistx_path)
                importlib.import_module("torchdistx")


class _MeshCalls:
    def __init__(self, mesh: Any):
        self.mesh = mesh
        self.calls = 0

    def __call__(self, cfg):
        self.calls += 1
        if self.mesh is None:
            return None, None
        return object(), self.mesh


def _model() -> nn.Module:
    return nn.ModuleDict({"attn": nn.Linear(4, 4), "mlp": nn.Linear(4, 4)})


def _training_args_kwargs(adam: bool, weight_decay: float) -> dict:
    kwargs: dict = {
        "learning_rate": 2e-5,
        "weight_decay": weight_decay,
        "dion_learning_rate": 0.01,
        "dion_momentum": 0.95,
    }
    if adam:
        kwargs.update(
            adam_beta1=0.85,
            adam_beta2=0.97,
            adam_beta3=0.999,
            adam_epsilon=1e-7,
            adam_epsilon2=1e-15,
        )
    return kwargs


OPTIM_ARGS = {
    "unset": None,
    "dict": {"foo": 3, "lr": 0.5, "flag": True},
    "string": "foo=3, lr=0.5,flag=True",
}


def _run_both(monkeypatch, cfg: dict, training_args_kwargs: dict, mesh: Any):
    old_calls, new_calls = _MeshCalls(mesh), _MeshCalls(mesh)
    model = _model()

    monkeypatch.setitem(globals(), "build_parallelism_config", old_calls)
    old_tak = copy.deepcopy(training_args_kwargs)
    old_trainer_kwargs: dict = {}
    _IncumbentBuilder(DictDefault(cfg), model)._configure_optimizer(
        old_tak, old_trainer_kwargs
    )

    monkeypatch.setattr(builder_base, "build_parallelism_config", new_calls)
    builder = HFCausalTrainerBuilder(DictDefault(cfg), model, MagicMock())
    new_tak = copy.deepcopy(training_args_kwargs)
    new_trainer_kwargs: dict = {}
    builder._configure_optimizer(new_tak, new_trainer_kwargs)

    assert new_calls.calls <= 1
    assert new_calls.calls == min(old_calls.calls, 1)
    assert same(new_tak, old_tak, tensor_identity=True)
    assert list(new_trainer_kwargs) == list(old_trainer_kwargs)
    if "optimizer_cls_and_kwargs" in old_trainer_kwargs:
        old_cls, old_kwargs = old_trainer_kwargs["optimizer_cls_and_kwargs"]
        new_cls, new_kwargs = new_trainer_kwargs["optimizer_cls_and_kwargs"]
        assert new_cls is old_cls
        assert same(new_kwargs, old_kwargs, tensor_identity=True), (
            new_kwargs,
            old_kwargs,
        )
    return old_calls.calls, new_calls.calls


def _require(name: str) -> None:
    for module in OPTIONAL_DEPS.get(name, ()):
        pytest.importorskip(module)


def _cases():
    for name, adam, optim_args, mesh in itertools.product(
        CUSTOM, (False, True), OPTIM_ARGS, ("none", "mesh")
    ):
        fsdp_values = (False, True) if name == "sinkgd" else (False,)
        for fsdp in fsdp_values:
            yield pytest.param(
                name,
                adam,
                optim_args,
                mesh,
                fsdp,
                id=f"{name}-adam{int(adam)}-args_{optim_args}-{mesh}-fsdp{int(fsdp)}",
            )


def _cfg(name: str, optim_args: str, fsdp: bool) -> dict:
    cfg: dict = {"optimizer": name, "optim_args": OPTIM_ARGS[optim_args]}
    if fsdp:
        cfg["fsdp_config"] = {"fsdp_version": 2}
    if name == "q_galore_adamw8bit":
        cfg.update(optim_target_modules=["attn", "mlp"], qgalore_rank=2)
    return cfg


@pytest.fixture
def no_qgalore_patch(monkeypatch):
    import axolotl.utils.optimizers.qgalore as qgalore

    monkeypatch.setattr(qgalore, "patch_q_galore_for_modern_bnb", lambda: None)


@pytest.mark.parametrize("name,adam,optim_args,mesh,fsdp", list(_cases()))
def test_custom_parity(
    monkeypatch, no_qgalore_patch, name, adam, optim_args, mesh, fsdp
):
    _require(name)
    for weight_decay in (0.0, 0.01):
        _run_both(
            monkeypatch,
            _cfg(name, optim_args, fsdp),
            _training_args_kwargs(adam, weight_decay),
            object() if mesh == "mesh" else None,
        )


def _stub_missing(monkeypatch) -> list[str]:
    stubbed = []
    for module, classes in STUB_CLASSES.items():
        try:
            importlib.import_module(module)
        except ImportError:
            stub = types.ModuleType(module)
            for cls_name in classes:
                setattr(stub, cls_name, type(cls_name, (), {}))
            monkeypatch.setitem(sys.modules, module, stub)
            stubbed.append(module)
    return stubbed


STUBBED_NAMES = [
    name
    for name, deps in OPTIONAL_DEPS.items()
    if any(dep in STUB_CLASSES for dep in deps)
]


@pytest.mark.parametrize("name", STUBBED_NAMES)
@pytest.mark.parametrize("optim_args", list(OPTIM_ARGS))
@pytest.mark.parametrize("adam", [False, True])
def test_custom_parity_with_stubbed_optional_deps(
    monkeypatch, no_qgalore_patch, name, adam, optim_args
):
    _stub_missing(monkeypatch)
    _run_both(
        monkeypatch,
        _cfg(name, optim_args, False),
        _training_args_kwargs(adam, 0.01),
        None,
    )


@pytest.mark.parametrize(
    "name", ["adamw_torch_fused", "adamw_bnb_8bit", "adafactor", "adamw_torch"]
)
@pytest.mark.parametrize("optim_args", list(OPTIM_ARGS))
def test_transformers_parity(monkeypatch, name, optim_args):
    old_calls, new_calls = _run_both(
        monkeypatch,
        {"optimizer": name, "optim_args": OPTIM_ARGS[optim_args]},
        _training_args_kwargs(True, 0.01),
        object(),
    )
    assert old_calls == new_calls == 0


def test_anyprecision_parity(monkeypatch, tmp_path):
    (tmp_path / "torchdistx.py").write_text("")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "torchdistx", raising=False)
    _run_both(
        monkeypatch,
        {"optimizer": "adamw_anyprecision", "torchdistx_path": str(tmp_path)},
        _training_args_kwargs(False, 0.0),
        None,
    )
    assert sys.path.count(str(tmp_path)) == 2
    sys.modules.pop("torchdistx", None)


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


def test_dion_without_lr_and_momentum_raises(monkeypatch):
    _require("dion")
    training_args_kwargs = {"learning_rate": 1e-3, "weight_decay": 0.0}
    monkeypatch.setattr(builder_base, "build_parallelism_config", _MeshCalls(None))
    monkeypatch.setitem(globals(), "build_parallelism_config", _MeshCalls(None))
    cfg = DictDefault({"optimizer": "dion"})
    builder = HFCausalTrainerBuilder(cfg, _model(), MagicMock())
    for tak in (
        training_args_kwargs,
        {**training_args_kwargs, "dion_learning_rate": 0.01},
    ):
        with pytest.raises(KeyError) as incumbent:
            _IncumbentBuilder(cfg, _model())._configure_optimizer(dict(tak), {})
        with pytest.raises(KeyError) as raised:
            builder._configure_optimizer(dict(tak), {})
        assert str(raised.value) == str(incumbent.value)


def test_unknown_name_raises():
    with pytest.raises(ValueError, match="Unhandled optimizer: nope"):
        resolve_optimizer_cls_and_kwargs(
            "nope", cfg={}, training_args_kwargs=_training_args_kwargs(False, 0.0)
        )


@pytest.mark.parametrize(
    "value",
    ["a=1", "a=1,b=two", " a = 1 , b=2 ", "a=1,a=2", "=1", "a=", {"a": 1, "b": "x"}],
)
def test_optim_args_parsing_matches_incumbent(value):
    if isinstance(value, dict):
        expected = dict(value)
    else:
        expected = {}
        for mapping in value.replace(" ", "").split(","):
            key, item = mapping.split("=")
            expected[key] = item
    assert same(parse_legacy_optim_args(value), expected)


@pytest.mark.parametrize("value", ["a=1,", "a=b=c", "a", "a=1,,b=2"])
def test_malformed_optim_args_raise_incumbent_error(value):
    with pytest.raises(ValueError) as incumbent:
        for mapping in value.replace(" ", "").split(","):
            key, item = mapping.split("=")
    with pytest.raises(ValueError) as raised:
        parse_legacy_optim_args(value)
    assert type(raised.value) is type(incumbent.value)
    assert str(raised.value) == str(incumbent.value)


def test_every_enum_member_has_an_entry():
    assert set(OPTIMIZERS.names()) == set(CUSTOM)
    for name in CustomSupportedOptimizers:
        assert OPTIMIZERS.is_custom(name)
        assert OPTIMIZERS.get(name).name == name.value


def test_entry_kinds():
    for name in CUSTOM:
        assert OPTIMIZERS.get(name).kind == EXPECTED_KINDS.get(name, "class"), name
    assert not OPTIMIZERS.is_custom("adamw_torch")
    assert OPTIMIZERS.get("adamw_torch").kind == "class"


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
    assert type(optimizer) is getattr(importlib.import_module(module), cls_name)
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
