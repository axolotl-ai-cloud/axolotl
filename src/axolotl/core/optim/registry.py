"""Optimizer names mapped to how their class (or factory) and constructor kwargs resolve."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from importlib.metadata import entry_points
from typing import Any, Literal

import torch

OPTIMIZER_ENTRY_POINT_GROUP = "axolotl.optimizers"

Kind = Literal["class", "param_groups_factory", "opaque"]
MeshProvider = Callable[[], tuple[Any, Any]]
Resolve = Callable[[Mapping[str, Any], "OptimContext"], tuple[Any, dict[str, Any]]]
Build = Callable[
    [list[dict[str, Any]], Mapping[str, Any], "OptimContext"], torch.optim.Optimizer
]


def _no_mesh() -> tuple[Any, Any]:
    return None, None


@dataclass(frozen=True, eq=False)
class OptimContext:
    """What an entry may read besides its hyperparameters.

    ``mesh_provider`` returns ``(parallelism_config, device_mesh)`` and is only called by
    entries that need a mesh. ``model`` is read only by opaque entries that group parameters
    themselves; ``training_args`` only by entries that delegate to transformers.
    """

    cfg: Mapping[str, Any]
    mesh_provider: MeshProvider = _no_mesh
    model: Any = None
    training_args: Any = None

    @property
    def mesh(self) -> Any:
        return self.mesh_provider()[1]

    def get(self, key: str) -> Any:
        if isinstance(self.cfg, Mapping):
            return self.cfg.get(key)
        return getattr(self.cfg, key, None)


@dataclass(frozen=True)
class OptimizerEntry:
    name: str
    kind: Kind
    resolve: Resolve
    build: Build


class OptimizerRegistry:
    def __init__(self, entry_point_group: str | None = None) -> None:
        self._entries: dict[str, OptimizerEntry] = {}
        self._entry_point_group = entry_point_group
        self._entry_points_checked: set[str] = set()

    def register(self, entry: OptimizerEntry, *, replace: bool = False) -> None:
        if entry.name in self._entries and not replace:
            raise ValueError(f"optimizer {entry.name!r} is already registered")
        self._entries[entry.name] = entry

    def get(self, name: str) -> OptimizerEntry:
        """The registered entry for ``name``, else one that resolves ``name`` through transformers."""
        key = _key(name)
        if self.is_custom(key):
            return self._entries[key]
        return _hf_entry(key)

    def names(self) -> tuple[str, ...]:
        return tuple(self._entries)

    def is_custom(self, name: object) -> bool:
        key = _key(name)
        if key not in self._entries:
            self._load_entry_point(key)
        return key in self._entries

    def _load_entry_point(self, name: Any) -> None:
        # only the requested name's package is imported, so a broken unrelated one can't fail a run
        if (
            self._entry_point_group is None
            or not isinstance(name, str)
            or name in self._entry_points_checked
        ):
            return
        matches = [
            point
            for point in entry_points(group=self._entry_point_group)
            if point.name == name
        ]
        if len(matches) > 1:
            targets = ", ".join(point.value for point in matches)
            raise ValueError(
                f"several {self._entry_point_group} entry points are named {name!r}: {targets}"
            )
        if matches:
            entries = dict(self._entries)
            try:
                matches[0].load()
            except Exception:
                # the target may have registered before failing; a retry must not find it
                self._entries = entries
                raise
            if name not in self._entries:
                raise ValueError(
                    f"entry point {matches[0].value!r} did not register optimizer {name!r}; "
                    f"decorate it with @register_optimizer({name!r})"
                )
        self._entry_points_checked.add(name)


def _key(name: object) -> Any:
    return name.value if isinstance(name, Enum) else name


def parse_legacy_optim_args(value: Any) -> dict[str, Any]:
    """``optim_args`` as a dict (values typed) or ``"k1=v1,k2=v2"`` (values strings)."""
    if isinstance(value, dict):
        return dict(value)
    parsed: dict[str, Any] = {}
    for mapping in value.replace(" ", "").split(","):
        key, item = mapping.split("=")
        parsed[key] = item
    return parsed


# TrainingArguments' defaults, for the beta a config leaves unset
_ADAM_BETAS = (0.9, 0.999)


def _adam_kwargs(hparams: Mapping[str, Any]) -> dict[str, Any]:
    adam_kwargs: dict[str, Any] = {}
    beta1, beta2 = hparams.get("adam_beta1"), hparams.get("adam_beta2")
    if beta1 is not None or beta2 is not None:
        adam_kwargs["betas"] = (
            _ADAM_BETAS[0] if beta1 is None else beta1,
            _ADAM_BETAS[1] if beta2 is None else beta2,
        )
    if hparams.get("adam_epsilon") is not None:
        adam_kwargs["eps"] = hparams["adam_epsilon"]
    return adam_kwargs


Branch = Callable[
    [Mapping[str, Any], OptimContext, dict[str, Any], dict[str, Any]], Any
]


def _custom_resolve(branch: Branch) -> Resolve:
    def resolve(
        hparams: Mapping[str, Any], ctx: OptimContext
    ) -> tuple[Any, dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "lr": hparams["learning_rate"],
            "weight_decay": hparams["weight_decay"],
        }
        optimizer_cls = branch(hparams, ctx, kwargs, _adam_kwargs(hparams))
        if optim_args := hparams.get("optim_args"):
            kwargs.update(parse_legacy_optim_args(optim_args))
        return optimizer_cls, kwargs

    return resolve


def _build_class(resolve: Resolve) -> Build:
    def build(
        param_groups: list[dict[str, Any]],
        hparams: Mapping[str, Any],
        ctx: OptimContext,
    ) -> torch.optim.Optimizer:
        optimizer_cls, kwargs = resolve(hparams, ctx)
        return optimizer_cls(param_groups, **kwargs)

    return build


def _build_unsupported(name: str, kind: Kind) -> Build:
    def build(
        param_groups: list[dict[str, Any]],
        hparams: Mapping[str, Any],
        ctx: OptimContext,
    ) -> torch.optim.Optimizer:
        raise NotImplementedError(
            f"optimizer {name!r} ({kind}) cannot be built from param groups yet; "
            "resolve it and call the returned factory with the model"
        )

    return build


OPTIMIZERS = OptimizerRegistry(OPTIMIZER_ENTRY_POINT_GROUP)


def _register(
    name: str, kind: Kind = "class", *, replace: bool = False
) -> Callable[[Branch], Branch]:
    def decorator(branch: Branch) -> Branch:
        resolve = _custom_resolve(branch)
        build = (
            _build_class(resolve) if kind == "class" else _build_unsupported(name, kind)
        )
        OPTIMIZERS.register(OptimizerEntry(name, kind, resolve, build), replace=replace)
        return branch

    return decorator


def register_optimizer(
    name: str, *, kind: Kind = "class", replace: bool = False
) -> Callable[[Branch], Branch]:
    """Make ``name`` available to the ``optimizer:`` config key.

    The decorated function is called as ``fn(hparams, ctx, kwargs, adam_kwargs)`` when the
    trainer is built. It returns the optimizer class, or with ``kind="opaque"`` a
    ``BaseOptimizerFactory`` subclass. ``kwargs`` starts with ``lr`` and ``weight_decay``;
    add constructor kwargs to it in place. ``adam_kwargs`` holds ``betas`` and ``eps`` when
    the config sets them. The config's ``optim_args`` are merged into ``kwargs`` afterwards.
    ``replace=True`` overrides a name that is already registered or a transformers optimizer.
    """
    if not replace:
        from transformers.training_args import OptimizerNames

        if name in {member.value for member in OptimizerNames}:
            raise ValueError(
                f"{name!r} is a transformers optimizer; pass replace=True to override it"
            )
    return _register(name, kind, replace=replace)


@_register("muon", "param_groups_factory")
def _muon(hparams, ctx, kwargs, adam_kwargs):
    device_mesh = ctx.mesh
    if device_mesh is not None:
        from axolotl.contribs.mit.muon.dist_muon import DistMuonOptimizerFactory

        optimizer_cls: Any = DistMuonOptimizerFactory
        kwargs["device_mesh"] = device_mesh
    else:
        from axolotl.contribs.mit.muon import MuonOptimizerFactory

        optimizer_cls = MuonOptimizerFactory
    kwargs.update(adam_kwargs)
    return optimizer_cls


@_register("muon_8bit", "param_groups_factory")
def _muon_8bit(hparams, ctx, kwargs, adam_kwargs):
    device_mesh = ctx.mesh
    from axolotl.utils.optimizers.muon_8bit import Muon8bitOptimizerFactory

    kwargs["device_mesh"] = device_mesh
    kwargs.update(adam_kwargs)
    return Muon8bitOptimizerFactory


@_register("dion", "param_groups_factory")
def _dion(hparams, ctx, kwargs, adam_kwargs):
    from axolotl.contribs.mit.dion import DionOptimizerFactory

    kwargs["dion_lr"] = hparams["dion_learning_rate"]
    kwargs["dion_mu"] = hparams["dion_momentum"]
    kwargs.update(adam_kwargs)
    device_mesh = ctx.mesh
    if device_mesh is not None:
        kwargs["device_mesh"] = device_mesh
    return DionOptimizerFactory


@_register("sinkgd", "param_groups_factory")
def _sinkgd(hparams, ctx, kwargs, adam_kwargs):
    device_mesh = ctx.mesh
    # FSDP shards the weights into DTensors even when the parallelism config
    # yields no mesh (pure expert parallelism shards over the ep axis)
    if device_mesh is not None or ctx.get("fsdp_config"):
        from axolotl.utils.optimizers.sinkgd import DistSinkGDOptimizerFactory

        optimizer_cls: Any = DistSinkGDOptimizerFactory
        if device_mesh is not None:
            kwargs["device_mesh"] = device_mesh
    else:
        from axolotl.utils.optimizers.sinkgd import SinkGDOptimizerFactory

        optimizer_cls = SinkGDOptimizerFactory
    kwargs.update(adam_kwargs)
    return optimizer_cls


@_register("polora", "opaque")
def _polora(hparams, ctx, kwargs, adam_kwargs):
    from axolotl.utils.optimizers.polora import PoloraOptimizerFactory

    return PoloraOptimizerFactory


@_register("optimi_adamw")
def _optimi_adamw(hparams, ctx, kwargs, adam_kwargs):
    from optimi import AdamW

    kwargs["foreach"] = False
    kwargs.update(adam_kwargs)
    return AdamW


@_register("ao_adamw_fp8")
def _ao_adamw_fp8(hparams, ctx, kwargs, adam_kwargs):
    from torchao.optim.adam import AdamWFp8

    kwargs.update(adam_kwargs)
    return AdamWFp8


@_register("ao_adamw_4bit")
def _ao_adamw_4bit(hparams, ctx, kwargs, adam_kwargs):
    from torchao.optim.adam import AdamW4bit

    kwargs.update(adam_kwargs)
    return AdamW4bit


@_register("ao_adamw_8bit")
def _ao_adamw_8bit(hparams, ctx, kwargs, adam_kwargs):
    from torchao.optim.adam import AdamW8bit

    kwargs.update(adam_kwargs)
    return AdamW8bit


@_register("adopt_adamw")
def _adopt_adamw(hparams, ctx, kwargs, adam_kwargs):
    from axolotl.utils.optimizers.adopt import ADOPT

    adam_kwargs["decouple"] = True
    kwargs.update(adam_kwargs)
    return ADOPT


@_register("adamc")
def _adamc(hparams, ctx, kwargs, adam_kwargs):
    from axolotl.utils.optimizers.adamc import AdamC

    kwargs.update(adam_kwargs)
    return AdamC


@_register("adam_mini", "opaque")
def _adam_mini(hparams, ctx, kwargs, adam_kwargs):
    from axolotl.utils.optimizers.adam_mini import AdamMiniOptimizerFactory

    kwargs.update(adam_kwargs)
    return AdamMiniOptimizerFactory


@_register("came_pytorch")
def _came_pytorch(hparams, ctx, kwargs, adam_kwargs):
    from came_pytorch import CAME

    adam_kwargs["betas"] = (
        hparams.get("adam_beta1", 0.9),
        hparams.get("adam_beta2", 0.999),
        hparams.get("adam_beta3", 0.9999),
    )
    adam_kwargs["eps"] = (
        hparams.get("adam_epsilon", 1e-30),
        hparams.get("adam_epsilon2", 1e-16),
    )
    kwargs.update(adam_kwargs)
    return CAME


@_register("q_galore_adamw8bit", "opaque")
def _q_galore_adamw8bit(hparams, ctx, kwargs, adam_kwargs):
    from axolotl.utils.optimizers.qgalore import (
        build_qgalore_param_groups,
        patch_q_galore_for_modern_bnb,
    )

    patch_q_galore_for_modern_bnb()
    from q_galore_torch import QGaLoreAdamW8bit

    kwargs["params"] = build_qgalore_param_groups(
        ctx.model,
        ctx.get("optim_target_modules"),
        rank=ctx.get("qgalore_rank"),
        update_proj_gap=ctx.get("qgalore_update_proj_gap"),
        scale=ctx.get("qgalore_scale"),
        proj_type=ctx.get("qgalore_proj_type"),
        proj_quant=ctx.get("qgalore_proj_quant"),
        proj_bits=ctx.get("qgalore_proj_bits"),
        proj_group_size=ctx.get("qgalore_proj_group_size"),
        cos_threshold=ctx.get("qgalore_cos_threshold"),
        gamma_proj=ctx.get("qgalore_gamma_proj"),
        queue_size=ctx.get("qgalore_queue_size"),
    )
    kwargs.update(adam_kwargs)
    return QGaLoreAdamW8bit


@_register("flash_adamw")
def _flash_adamw(hparams, ctx, kwargs, adam_kwargs):
    from flashoptim import FlashAdamW

    kwargs.update(adam_kwargs)
    return FlashAdamW


@_register("flash_adam")
def _flash_adam(hparams, ctx, kwargs, adam_kwargs):
    from flashoptim import FlashAdam

    kwargs.update(adam_kwargs)
    return FlashAdam


@_register("flash_sgd")
def _flash_sgd(hparams, ctx, kwargs, adam_kwargs):
    from flashoptim import FlashSGD

    return FlashSGD


@_register("flash_sgdw")
def _flash_sgdw(hparams, ctx, kwargs, adam_kwargs):
    from flashoptim import FlashSGDW

    return FlashSGDW


@_register("flash_lion")
def _flash_lion(hparams, ctx, kwargs, adam_kwargs):
    from flashoptim import FlashLion

    if "betas" in adam_kwargs:
        kwargs["betas"] = adam_kwargs["betas"]
    return FlashLion


@_register("scao")
def _scao(hparams, ctx, kwargs, adam_kwargs):
    from scao import SCAO

    kwargs.update(adam_kwargs)
    return SCAO


def _hf_optim_args(value: Any) -> Any:
    if isinstance(value, dict):
        return ",".join(f"{key}={item}" for key, item in value.items())
    return value


@lru_cache(maxsize=None)
def _hf_entry(name: str) -> OptimizerEntry:
    def resolve(
        hparams: Mapping[str, Any], ctx: OptimContext
    ) -> tuple[Any, dict[str, Any]]:
        from transformers import Trainer
        from transformers.training_args import OptimizerNames

        if ctx.training_args is None:
            raise ValueError(
                f"optimizer {name!r} resolves through transformers and needs training_args"
            )
        args = copy.copy(ctx.training_args)
        args.optim = OptimizerNames(name)
        if optim_args := hparams.get("optim_args"):
            args.optim_args = _hf_optim_args(optim_args)
        return Trainer.get_optimizer_cls_and_kwargs(args, ctx.model)

    def build(
        param_groups: list[dict[str, Any]],
        hparams: Mapping[str, Any],
        ctx: OptimContext,
    ) -> torch.optim.Optimizer:
        optimizer_cls, kwargs = resolve(hparams, ctx)
        if not (
            isinstance(optimizer_cls, type)
            and issubclass(optimizer_cls, torch.optim.Optimizer)
        ):
            raise NotImplementedError(
                f"optimizer {name!r} resolves to a factory and cannot be built from param groups yet"
            )
        # GaLore, APOLLO and LOMO pick their own parameters, which would override param_groups
        if owned := sorted({"params", "model", "optimizer_dict"} & kwargs.keys()):
            raise NotImplementedError(
                f"optimizer {name!r} sets {', '.join(owned)} itself and cannot be built from param groups"
            )
        return optimizer_cls(param_groups, **kwargs)

    return OptimizerEntry(name, "class", resolve, build)


def _once(mesh_provider: MeshProvider) -> MeshProvider:
    built: list[tuple[Any, Any]] = []

    def provide() -> tuple[Any, Any]:
        if not built:
            built.append(mesh_provider())
        return built[0]

    return provide


def resolve_optimizer_cls_and_kwargs(
    name: str,
    *,
    cfg: Mapping[str, Any],
    training_args_kwargs: Mapping[str, Any],
    model: Any = None,
    mesh_provider: MeshProvider = _no_mesh,
    registry: OptimizerRegistry = OPTIMIZERS,
) -> tuple[Any, dict[str, Any]]:
    """``(optimizer class or factory, kwargs)`` for a registered optimizer.

    ``training_args_kwargs`` supplies ``learning_rate``, ``weight_decay``, the ``adam_*`` keys
    and the ``dion_*`` keys; ``optim_args`` comes from ``cfg`` and is applied last.
    ``mesh_provider`` is called at most once.
    """
    if not registry.is_custom(name):
        raise ValueError(f"Unhandled optimizer: {name}. Please raise an Issue.")
    ctx = OptimContext(cfg=cfg, mesh_provider=_once(mesh_provider), model=model)
    hparams = {
        **training_args_kwargs,
        "optim_args": ctx.get("optim_args"),
    }
    return registry.get(name).resolve(hparams, ctx)
