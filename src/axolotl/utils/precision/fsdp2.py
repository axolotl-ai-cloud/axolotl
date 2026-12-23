"""Resolve `fsdp_config.mixed_precision_policy` mappings into FSDP2 per-unit policies."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from typing import Any

import torch
from torch import nn

from axolotl.utils.fp32_norms import _matches_norm_class
from axolotl.utils.lora_precision import lora_fsdp2_precision_policy

ROOT = "$root"
POLICY_DTYPES: dict[str, torch.dtype | None] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "native": None,
}
POLICY_FIELDS = ("param_dtype", "reduce_dtype", "output_dtype", "cast_forward_inputs")
_WRAPPER_SEGMENTS = ("_checkpoint_wrapped_module", "_orig_mod")
_CONTAINERS = (nn.ModuleList, nn.ModuleDict, nn.ParameterList, nn.ParameterDict)


@dataclass(frozen=True)
class PolicyOverride:
    modules: tuple[str, ...]
    classes: tuple[str, ...]
    policy: Any


def policy_mapping(fsdp_config: Mapping | None) -> Mapping | None:
    """The mapping form of `mixed_precision_policy`, or None for the string form or unset."""
    value = (fsdp_config or {}).get("mixed_precision_policy")
    return value if isinstance(value, Mapping) else None


def policy_fields(fields: Mapping) -> dict[str, Any]:
    """`MixedPrecisionPolicy` keyword arguments for the fields that are set."""
    kwargs: dict[str, Any] = {}
    for key in POLICY_FIELDS:
        value = fields.get(key)
        if value is None:
            continue
        if key == "cast_forward_inputs":
            kwargs[key] = bool(value)
        elif value in POLICY_DTYPES:
            kwargs[key] = POLICY_DTYPES[value]
        else:
            raise ValueError(
                f"mixed_precision_policy.{key}: unknown dtype {value!r}, expected one "
                f"of {sorted(POLICY_DTYPES)}"
            )
    return kwargs


def default_fields(mapping: Mapping) -> dict[str, Any]:
    """Top-level fields that apply to every unit; `output_dtype` applies to the root only."""
    fields = policy_fields(mapping)
    fields.pop("output_dtype", None)
    return fields


def resolve_policies(
    mapping: Mapping | None, base, lora_fp32_gradients: bool = False
) -> tuple[Any, tuple[PolicyOverride, ...], Any] | None:
    """Default policy, ordered overrides and root policy; None when no mapping is configured.

    `base` is the policy the run uses without a mapping. Unset fields inherit from it,
    and override fields inherit from the resolved default. A top-level `output_dtype` is
    the model output's dtype, so only the root takes it; a `$root` override's fields win
    over it.
    """
    if mapping is None:
        return None
    default = replace(base, **default_fields(mapping))
    if lora_fp32_gradients:
        default = lora_fsdp2_precision_policy(default)
    entries = tuple(mapping.get("overrides") or ())
    overrides = tuple(
        PolicyOverride(
            modules=tuple(entry.get("modules") or ()),
            classes=tuple(entry.get("classes") or ()),
            policy=replace(default, **policy_fields(entry)),
        )
        for entry in entries
    )
    root = default
    if "output_dtype" in (fields := policy_fields(mapping)):
        root = replace(default, output_dtype=fields["output_dtype"])
    entry = next((e for e in entries if ROOT in (e.get("modules") or ())), None)
    if entry is not None:
        root = replace(root, **policy_fields(entry))
    return default, overrides, root


def root_override(overrides: Sequence[PolicyOverride]) -> PolicyOverride | None:
    return next((o for o in overrides if ROOT in o.modules), None)


def root_param_dtype(mapping: Mapping) -> str | None:
    """Configured param dtype string of the root unit (which holds the LM head)."""
    for entry in mapping.get("overrides") or ():
        if ROOT in (entry.get("modules") or ()):
            if entry.get("param_dtype") is not None:
                return entry["param_dtype"]
            break
    return mapping.get("param_dtype")


def fsdp2_uses_half_params(fsdp_config: Mapping | None, *, autocast: bool) -> bool:
    """Whether FSDP2 casts the root parameters, including the LM head, to half precision."""
    if not fsdp_config:
        return False
    policy = fsdp_config.get("mixed_precision_policy") or fsdp_config.get(
        "fsdp_mixed_precision_policy"
    )
    if isinstance(policy, Mapping):
        dtype = root_param_dtype(policy)
        return autocast if dtype is None else dtype in ("float16", "bfloat16")
    return autocast if not policy else str(policy).lower() in ("bf16", "fp16")


def module_name(fqn: str) -> str:
    return ".".join(p for p in fqn.split(".") if p not in _WRAPPER_SEGMENTS)


def matches(override: PolicyOverride, name: str, module: nn.Module) -> bool:
    if any(p != ROOT and fnmatchcase(name, p) for p in override.modules):
        return True
    return bool(override.classes) and _matches_norm_class(module, override.classes)


def plan_override_units(
    model: nn.Module,
    overrides: Sequence[PolicyOverride],
    head: Collection[nn.Module] = (),
    direct_read: Collection[nn.Module] = (),
) -> dict[nn.Module, Any]:
    """Modules that get their own FSDP2 unit with an override policy (first match wins).

    Call after any pre-wrapped units exist and before the block wrap. Raises for an
    override that matches the output head, a module whose parameters are read without
    calling it, a module that already is or sits inside an FSDP2 unit, or nothing.
    """
    from torch.distributed.fsdp import FSDPModule

    units: dict[nn.Module, Any] = {}
    used: set[int] = set()
    root = root_override(overrides)
    if root is not None:
        used.add(overrides.index(root))
    wrapped: list[str] = []
    for fqn, module in model.named_modules():
        if not fqn:
            continue
        is_wrapped = isinstance(module, FSDPModule)
        inside_unit = any(fqn.startswith(w + ".") for w in wrapped)
        if is_wrapped:
            wrapped.append(fqn)
        name = module_name(fqn)
        if (
            not name
            or isinstance(module, _CONTAINERS)
            or hasattr(module, _WRAPPER_SEGMENTS[0])
        ):
            continue
        index = next(
            (i for i, o in enumerate(overrides) if matches(o, name, module)), None
        )
        if index is None:
            continue
        used.add(index)
        where = (
            f"fsdp_config.mixed_precision_policy.overrides[{index}] matches `{name}`"
        )
        if module in head:
            raise ValueError(
                f"{where}, which is or contains the output head. The head always stays "
                f"in the root unit because fused heads read its weight directly; use "
                f'modules: ["{ROOT}"] to set its policy.'
            )
        if module in direct_read:
            raise ValueError(
                f"{where}, whose parameters are read without calling the module (tied "
                f"or packed weights), so a unit of its own would never be gathered."
            )
        if is_wrapped or inside_unit:
            raise ValueError(
                f"{where}, which already is or sits inside its own FSDP2 unit "
                f"(fp32_norms, expert-parallel experts or keep-fp32 modules). Narrow the "
                f"override or drop the other setting."
            )
        units[module] = overrides[index].policy
    unused = [i for i in range(len(overrides)) if i not in used]
    if unused:
        raise ValueError(
            f"fsdp_config.mixed_precision_policy.overrides{unused} match no module "
            f"(module names exclude `_checkpoint_wrapped_module.`; check them with "
            f"model.named_modules())."
        )
    return units
