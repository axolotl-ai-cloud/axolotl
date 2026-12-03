"""Eager selective activation checkpointing (SAC): save chosen ops instead of recomputing.

Uses ``torch.utils.checkpoint.create_selective_checkpoint_contexts`` (no torch.compile).
Ops are matched at the dispatcher level, so custom kernels that are not registered as
torch ops are simply recomputed as usual — only ops we want to *save* need to be
dispatcher-visible.
"""

from __future__ import annotations

import fnmatch
import importlib
import inspect
import threading
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import torch
from torch.utils._python_dispatch import (
    TorchDispatchMode,
    _get_current_dispatch_mode_stack,
)
from torch.utils._pytree import tree_map
from torch.utils.checkpoint import (
    SAC_IGNORED_OPS,
    CheckpointPolicy,
    SelectiveCheckpointContext,
    _CachedTorchDispatchMode,
    _CachingTorchDispatchMode,
    checkpoint as _torch_checkpoint,
    create_selective_checkpoint_contexts,
)

from axolotl.utils.activation_checkpointing import checkpointing_enable_name
from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)

# FSDP2 opens extra profiler ranges when a nested unit is first entered during recompute
# (it becomes that pass's forward root), so these ops can never match the forward's count
SAC_IGNORED_OPS.update(
    {
        torch.ops.profiler._record_function_enter_new.default,
        torch.ops.profiler._record_function_exit.default,
        torch.ops.profiler._record_function_exit._RecordFunction,
    }
)

ATTENTION_GROUP = "attention"

# PyTorch releases before 2.14 reject this keyword.
_SUPPORTS_RESPECT_SAVED_TENSORS_HOOKS = (
    "respect_saved_tensors_hooks" in inspect.signature(_torch_checkpoint).parameters
)

_ATEN_ATTENTION_PACKETS = (
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_flash_attention_for_cpu",
    "_cudnn_attention_forward",
)

# regions to observe before warning that no op ever matched the save policy
_NO_MATCH_WARN_REGIONS = 64

# (arg index, dim) locating the contraction dim K of each matmul op the module
# and shape rules may save. aten::bmm is excluded on purpose: math-SDPA's attn@V
# has K = seq_len. aten::addmm_ (in-place) must never be saved.
_RULE_MATMUL_K: dict[str, tuple[int, int]] = {
    "aten::mm": (1, 0),
    "aten::addmm": (2, 0),
    "aten::linear": (1, -1),
    "aten::_grouped_mm": (1, -2),
    "bitsandbytes::gemm_4bit": (0, -1),
}
_RULE_MATMUL_OPS = frozenset(_RULE_MATMUL_K)


# custom attention ops whose forward is opaque to dispatch modes: SAC's policy
# sees the custom op itself, never the aten flash/cuDNN kernel it calls inside
# (torch.nn.attention.varlen.varlen_attn -> torch_attn::_varlen_attn)
_CUSTOM_ATTENTION_PACKETS = (
    ("torch.nn.attention.varlen", "torch_attn", "_varlen_attn"),
)


def _custom_attention_ops() -> set:
    ops = set()
    for module_name, namespace, packet_name in _CUSTOM_ATTENTION_PACKETS:
        try:
            importlib.import_module(module_name)  # registers the custom op
        except ImportError:
            continue
        packet = getattr(getattr(torch.ops, namespace), packet_name, None)
        if packet is not None:
            ops.add(packet.default)
    return ops


def _aten_attention_ops() -> set:
    ops = set()
    for packet_name in _ATEN_ATTENTION_PACKETS:
        packet = getattr(torch.ops.aten, packet_name, None)
        if packet is not None:
            ops.add(packet.default)
    return ops | _custom_attention_ops()


def _op_name(op: Any) -> str:
    try:
        return op.name()
    except (AttributeError, TypeError):
        return getattr(op, "__name__", str(op))


def _matmul_k(name: str, args: tuple) -> int | None:
    """Contraction dim K of a rule matmul op, or None if it cannot be read."""
    spec = _RULE_MATMUL_K.get(name)
    if spec is None:
        return None
    index, dim = spec
    try:
        if index >= len(args):
            return None
        tensor = args[index]
        if not torch.is_tensor(tensor) or tensor.dim() < 2:
            return None
        return int(tensor.shape[dim])
    except (IndexError, AttributeError, TypeError):
        return None


def _normalize_save(save: Iterable[str] | None) -> list[str]:
    """``None`` means the default attention group; an explicit empty list saves nothing
    beyond the registered saves."""
    return [ATTENTION_GROUP] if save is None else list(save)


@dataclass
class _SaveRegistry:
    ops: set[str] = field(default_factory=set)
    namespaces: set[str] = field(default_factory=set)
    cpu_copies: bool = False
    scoped: list[_ModuleScope] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.ops or self.namespaces or self.cpu_copies or self.scoped)

    def matches(self, op: Any, name: str, kwargs: dict) -> bool:
        if self.always_matches(op, name):
            return True
        if self.cpu_copies and _is_cpu_copy(name, kwargs):
            return True
        return any(
            scope.depth > 0 and scope.saves.matches(op, name, kwargs)
            for scope in self.scoped
        )

    def always_matches(self, op: Any, name: str) -> bool:
        """Matches regardless of the call's kwargs and of any module scope."""
        if name in self.ops or name.split(".", 1)[0] in self.ops:
            return True
        if self.namespaces:
            namespace = getattr(op, "namespace", None)
            if not isinstance(namespace, str):
                namespace = name.split("::", 1)[0] if "::" in name else None
            if namespace in self.namespaces:
                return True
        return False

    def may_match(self, op: Any, name: str) -> bool:
        """Whether some call of ``op`` can match (``matches`` is a superset-safe filter)."""
        if self.always_matches(op, name):
            return True
        if self.cpu_copies and name.split(".", 1)[0] == "aten::_to_copy":
            return True
        return any(scope.saves.may_match(op, name) for scope in self.scoped)

    def clear(self) -> None:
        self.ops.clear()
        self.namespaces.clear()
        self.cpu_copies = False
        for scope in self.scoped:
            scope.remove()
        self.scoped.clear()


class _ModuleScope:
    """Saves that only apply while one of the hooked modules is running its forward.

    Forward and recompute never overlap, and the hooks fire again when a checkpointed
    region re-runs the module, so one depth counter serves both passes.
    """

    def __init__(self, saves: _SaveRegistry, modules: Iterable[torch.nn.Module]):
        self.saves = saves
        self.depth = 0
        self.modules = list(modules)
        self.handles: list[Any] = []
        for module in self.modules:
            self.handles.append(module.register_forward_pre_hook(self._enter))
            self.handles.append(
                module.register_forward_hook(self._exit, always_call=True)
            )

    def _enter(self, _module, _args) -> None:
        self.depth += 1

    def _exit(self, _module, _args, _output) -> None:
        self.depth = max(self.depth - 1, 0)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.depth = 0


def _is_cpu_copy(name: str, kwargs: dict) -> bool:
    if name.split(".", 1)[0] != "aten::_to_copy":
        return False
    device = kwargs.get("device")
    if device is None:
        return False
    try:
        return torch.device(device).type == "cpu"
    except (RuntimeError, TypeError):
        return False


_MANDATORY_SAVES = _SaveRegistry()
_PREFERRED_SAVES = _SaveRegistry()

# per-op registered decision: a CheckpointPolicy, None, or _PER_CALL when it depends on
# the call (CPU-copy kwargs, module scopes). Cleared whenever a registry changes.
_PER_CALL = object()
_registered_decisions: dict[Any, Any] = {}
# the modules every registered save is confined to (see _confined_scope), cached the same way
_UNSET = object()
_confined: list[Any] = [_UNSET]


def _registries_changed() -> None:
    _registered_decisions.clear()
    _confined[0] = _UNSET


def register_mandatory_save(
    ops: Iterable[str] = (),
    namespaces: Iterable[str] = (),
    cpu_copies: bool = False,
    within: Iterable[torch.nn.Module] | None = None,
) -> None:
    """Force-save ops in every SAC policy, ahead of the user's ``save`` list.

    For correctness saves whose recompute would diverge from the forward, e.g. a
    ``topk`` routing decision that sizes collectives (recomputed near-ties would
    desync ranks), or device->host copies that would re-sync. ``ops`` are qualified
    names (``"aten::topk"``, overload optional), ``namespaces`` match every op in
    them, and ``cpu_copies`` matches ``aten::_to_copy`` onto a CPU device.
    Registrations are process-global and additive.

    With ``within``, the saves apply only while one of those modules is executing
    its forward, so the same op elsewhere in the layer is recomputed as usual. The
    modules must run inside the checkpointed regions (a module enclosing them is in
    scope for the forward but never for the recompute).
    """
    # invalidate after consuming the iterables, which may themselves consult the policy
    try:
        if within is not None:
            saves = _SaveRegistry(set(ops), set(namespaces), cpu_copies)
            _MANDATORY_SAVES.scoped.append(_ModuleScope(saves, within))
            return
        _MANDATORY_SAVES.ops.update(ops)
        _MANDATORY_SAVES.namespaces.update(namespaces)
        _MANDATORY_SAVES.cpu_copies |= cpu_copies
    finally:
        _registries_changed()


def register_preferred_save(
    ops: Iterable[str] = (), namespaces: Iterable[str] = ()
) -> None:
    """Save ops in every SAC policy to skip their recompute (a memory/speed trade,
    not a correctness requirement). Consulted after the mandatory saves."""
    try:
        _PREFERRED_SAVES.ops.update(ops)
        _PREFERRED_SAVES.namespaces.update(namespaces)
    finally:
        _registries_changed()


def clear_registered_saves() -> None:
    for registry in (_MANDATORY_SAVES, _PREFERRED_SAVES):
        registry.clear()
    _registries_changed()


def has_registered_saves() -> bool:
    return bool(_MANDATORY_SAVES or _PREFERRED_SAVES)


def _registered_policy_per_call(op: Any, kwargs: dict) -> CheckpointPolicy | None:
    name = _op_name(op)
    if _MANDATORY_SAVES.matches(op, name, kwargs):
        return CheckpointPolicy.MUST_SAVE
    if _PREFERRED_SAVES.matches(op, name, kwargs):
        return CheckpointPolicy.PREFER_SAVE
    return None


def _registered_policy_per_op(op: Any) -> Any:
    name = _op_name(op)
    if _MANDATORY_SAVES.always_matches(op, name):
        return CheckpointPolicy.MUST_SAVE
    if _MANDATORY_SAVES.may_match(op, name):
        return _PER_CALL
    if _PREFERRED_SAVES.always_matches(op, name):
        return CheckpointPolicy.PREFER_SAVE
    if _PREFERRED_SAVES.may_match(op, name):
        return _PER_CALL
    return None


def registered_save_policy(op: Any, kwargs: dict) -> CheckpointPolicy | None:
    """``MUST_SAVE`` / ``PREFER_SAVE`` for registered ops, ``None`` otherwise.

    Runs on every op of every checkpointed region, so the part that only depends on
    the op is decided once per op."""
    try:
        decision = _registered_decisions.get(op, _PER_CALL)
        if decision is _PER_CALL and op not in _registered_decisions:
            decision = _registered_decisions[op] = _registered_policy_per_op(op)
    except TypeError:  # unhashable op stand-in
        decision = _PER_CALL
    if decision is _PER_CALL:
        return _registered_policy_per_call(op, kwargs)
    return decision


_alias_cache: dict[Any, bool] = {}


def _returns_alias(op: Any) -> bool:
    cached = _alias_cache.get(op)
    if cached is not None:
        return cached
    schema = getattr(op, "_schema", None)
    if schema is None:
        result = True
    else:
        result = any(ret.alias_info is not None for ret in schema.returns)
    _alias_cache[op] = result
    return result


def _clone_tensor(t):
    return t.clone() if torch.is_tensor(t) else t


def _clones_mandatory_output(func, kwargs: dict) -> bool:
    return (
        func not in SAC_IGNORED_OPS
        and registered_save_policy(func, kwargs) is CheckpointPolicy.MUST_SAVE
        and not _returns_alias(func)
    )


class _MandatorySaveCloner(TorchDispatchMode):
    """Hands the program a copy of each mandatory-saved output, keeping the cached
    original pristine: routers normalise ``topk`` values in place, which would
    otherwise trip SAC's cache-mutation guard (or, with offload, replay the
    post-mutation values and skew the router gradient)."""

    # like torch's own SAC modes: HOPs pass through whole, dynamo keeps compiling
    supports_higher_order_operators = True

    @classmethod
    def ignore_compile_internals(cls):
        return True

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        out = func(*args, **kwargs)
        if not _clones_mandatory_output(func, kwargs):
            return out
        return tree_map(_clone_tensor, out)


class _CloningCachingMode(_CachingTorchDispatchMode):
    """torch's SAC forward mode with ``_MandatorySaveCloner`` folded in: one Python
    dispatch mode per op instead of two. The clone runs after the caching mode stored
    the original, as it did when the cloner sat above it."""

    supports_higher_order_operators = True

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        out = super().__torch_dispatch__(func, types, args, kwargs)
        if not _clones_mandatory_output(func, kwargs):
            return out
        return tree_map(_clone_tensor, out)


class _StackedContext:
    def __init__(self, *contexts) -> None:
        self._contexts = contexts
        self._stack: ExitStack | None = None

    def __enter__(self):
        with ExitStack() as stack:
            for ctx in self._contexts:
                stack.enter_context(ctx)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        stack, self._stack = self._stack, None
        return stack.__exit__(*exc) if stack is not None else False


class _RecomputeObserver(TorchDispatchMode):
    """Call the policy on every recomputed op for its bookkeeping side effects.

    torch >= 2.13's cached dispatch mode no longer consults the policy during
    recompute, which is where replay counts and the dead-save diagnostic come from.
    """

    supports_higher_order_operators = True

    @classmethod
    def ignore_compile_internals(cls):
        return True

    def __init__(self, policy_fn) -> None:
        super().__init__()
        self.policy_fn = policy_fn

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.policy_fn(
            SelectiveCheckpointContext(is_recompute=True), func, *args, **kwargs
        )
        return func(*args, **kwargs)


def wrap_sac_contexts(contexts: tuple[Any, Any], policy_fn=None) -> tuple[Any, Any]:
    """Add the mandatory-save clone to a SAC ``(forward, recompute)`` pair, and a
    recompute observer when the recompute mode does not call the policy itself and the
    policy still wants to see recomputed ops (``policy_fn.observes_recompute``)."""
    forward_ctx, recompute_ctx = contexts
    if _MANDATORY_SAVES:
        if type(forward_ctx) is _CachingTorchDispatchMode:
            forward_ctx.__class__ = _CloningCachingMode
        else:
            forward_ctx = _StackedContext(forward_ctx, _MandatorySaveCloner())
    observes = getattr(policy_fn, "observes_recompute", None)
    if (
        policy_fn is not None
        and (observes is None or observes())
        and not callable(getattr(recompute_ctx, "policy_fn", None))
    ):
        recompute_ctx = _StackedContext(recompute_ctx, _RecomputeObserver(policy_fn))
    return forward_ctx, recompute_ctx


def _is_flash_attention_forward(name: str) -> bool:
    lowered = name.lower()
    if "flash_attn" not in lowered and "flash_attention" not in lowered:
        return False
    if "backward" in lowered or "bwd" in lowered:
        return False
    return True


# a bounded LEFT context is what defines SWA; a bounded right side alone can
# just encode causality, so only window_size_left is inspected
_WINDOW_ARG_NAME = "window_size_left"
_window_arg_cache: dict[Any, int | None] = {}


def _window_arg_index(op: Any) -> int | None:
    """Schema position of the sliding-window arg, or None if the op has none."""
    if op in _window_arg_cache:
        return _window_arg_cache[op]
    index: int | None = None
    schema = getattr(op, "_schema", None)
    if schema is not None:
        for i, arg in enumerate(schema.arguments):
            if arg.name == _WINDOW_ARG_NAME:
                index = i
                break
    _window_arg_cache[op] = index
    return index


def _is_sliding_window_call(op: Any, args: tuple, kwargs: dict) -> bool:
    """True when a flash-attention call is bounded by a sliding window.

    flash-attn uses -1 for an unbounded side, so a non-negative window arg
    means SWA. SDPA carries the window only inside the attention mask, so
    hybrid models running through SDPA cannot be discriminated here.
    """
    val = kwargs.get(_WINDOW_ARG_NAME)
    if isinstance(val, int):
        return val >= 0
    index = _window_arg_index(op)
    if index is not None and index < len(args) and isinstance(args[index], int):
        return args[index] >= 0
    return False


DEFAULT_RECOMPUTE_LAYER_TYPES = ("sliding_attention", "chunked_attention")


class SacPolicyState:
    """Bookkeeping shared across checkpoint regions for logging/diagnostics."""

    def __init__(self) -> None:
        self.saved_op_names: set[str] = set()
        self.sliding_op_names: set[str] = set()
        self.regions_seen: int = 0
        self.warned_no_match: bool = False
        # published by decoder-layer hooks; read by the policy. Hooks fire again
        # during checkpoint recompute (on the autograd thread), so forward and
        # replay see the same value.
        self.current_layer_type: str | None = None
        self.registered_op_names: set[str] = set()
        # same threading assumption as current_layer_type: forward and backward
        # never overlap, so one depth counter per save_modules entry suffices
        self.module_depth: dict[str, int] = {}
        self.scope_stack: dict[str, list[bool]] = {}
        self.hook_fires: dict[str, int] = {}
        self.hook_fires_outside: dict[str, int] = {}
        self.module_targets: dict[str, int] = {}
        self.rule_saves: dict[str, int] = {}
        self.rule_replays: dict[str, int] = {}
        self.recompute_seen: bool = False
        self.warned_dead_saves: bool = False
        self.save_list: list[str] = []
        self.save_modules: list[str] = []
        self.save_matmul_min_k: int | None = None


def _layer_attention_type(module) -> str | None:
    for obj in (
        module,
        getattr(module, "self_attn", None),
        getattr(module, "attention", None),
    ):
        if obj is None:
            continue
        layer_type = getattr(obj, "layer_type", None)
        if isinstance(layer_type, str):
            return layer_type
        if getattr(obj, "is_sliding", None) is True:
            return "sliding_attention"
    return None


def install_layer_type_hooks(model, state: SacPolicyState) -> int:
    """Publish each checkpointed decoder layer's attention type while it runs.

    Lets the policy skip saving sliding/chunked-window attention in hybrid
    models even under SDPA, where the window lives in the mask and cannot be
    read off the op's arguments.
    """
    from transformers import GradientCheckpointingLayer

    hooked = 0
    if not hasattr(model, "modules"):
        return hooked
    for module in model.modules():
        if not isinstance(module, GradientCheckpointingLayer):
            continue
        layer_type = _layer_attention_type(module)
        if layer_type is None:
            continue

        def _set(mod, args, kwargs=None, _lt=layer_type):
            state.current_layer_type = _lt

        def _clear(mod, args, output):
            state.current_layer_type = None

        module.register_forward_pre_hook(_set)
        module.register_forward_hook(_clear, always_call=True)
        hooked += 1
    if hooked:
        LOG.info(
            f"activation_checkpointing.selective: layer-type hooks on {hooked} decoder layers "
            "(sliding/chunked-window attention will be recomputed)"
        )
    return hooked


def _in_sac_region() -> bool:
    """True while a SAC forward or recompute dispatch mode is active."""
    try:
        stack = _get_current_dispatch_mode_stack()
    except Exception:  # pylint: disable=broad-exception-caught
        return False
    # torch >= 2.13's recompute mode keeps no policy_fn
    return any(
        isinstance(mode, (_CachingTorchDispatchMode, _CachedTorchDispatchMode))
        or callable(getattr(mode, "policy_fn", None))
        for mode in stack
    )


def _checkpointed_layer_names(model) -> list[str]:
    try:
        from transformers import GradientCheckpointingLayer
    except ImportError:
        return []
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, GradientCheckpointingLayer)
    ]


def _encloses(outer: str, names: list[str]) -> str | None:
    for name in names:
        if name != outer and (outer == "" or name.startswith(outer + ".")):
            return name
    return None


def _module_name_matches(name: str, entry: str) -> bool:
    if any(ch in entry for ch in "*?["):
        return fnmatch.fnmatchcase(name, entry)
    return name == entry or name.endswith("." + entry)


def _leaf_name_hint(model, limit: int = 8) -> str:
    counts: Counter = Counter()
    for name, module in model.named_modules():
        if name and next(module.children(), None) is None:
            counts[name.rsplit(".", 1)[-1]] += 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(leaf for leaf, _ in ranked[:limit])


def install_module_scope_hooks(
    model, state: SacPolicyState, save_modules: list[str]
) -> dict[str, int]:
    """Bracket each matched module's forward with a per-entry scope depth counter.

    While any depth is positive the policy saves matmul ops, so the rule reaches
    a specific projection even though the dispatcher never sees module names. A
    PEFT-wrapped match resolves to its ``base_layer`` so LoRA A/B stay out of
    scope. Hooks fire again during recompute, so forward and replay agree.

    A scope only counts when it opens inside a checkpoint region. A module that
    encloses the checkpointed decoder layers (``model``, ``language_model``, a
    bare ``*``) would otherwise be in scope for every forward region but never
    during recompute, desyncing torch's saved-tensor cache; such matches are
    skipped with a warning.
    """
    if not hasattr(model, "named_modules"):
        for entry in save_modules:
            LOG.warning(
                f"activation_checkpointing.selective: save_modules entry {entry!r} matched no "
                f"module in {type(model).__name__}; the rule is inert."
            )
        return {}

    layer_names = _checkpointed_layer_names(model)
    hooked: dict[str, int] = {}
    for entry in save_modules:
        state.module_depth.setdefault(entry, 0)
        state.scope_stack.setdefault(entry, [])
        state.hook_fires.setdefault(entry, 0)
        state.hook_fires_outside.setdefault(entry, 0)
        targets: dict[int, torch.nn.Module] = {}
        enclosing: list[tuple[str, str]] = []
        outer: str | None = None
        # named_modules is pre-order, so a match's descendants follow it contiguously
        for name, module in model.named_modules():
            if outer is not None and (outer == "" or name.startswith(outer + ".")):
                continue
            if not _module_name_matches(
                name.removeprefix("base_model.model."), entry
            ) and not _module_name_matches(name, entry):
                continue
            layer = _encloses(name, layer_names)
            if layer is not None:
                enclosing.append((name, layer))
                continue
            outer = name
            base = getattr(module, "base_layer", None)
            target = base if isinstance(base, torch.nn.Module) else module
            targets.setdefault(id(target), target)

        def _pre(mod, args, _entry=entry):
            counted = _in_sac_region()
            state.scope_stack.setdefault(_entry, []).append(counted)
            if counted:
                state.module_depth[_entry] = state.module_depth.get(_entry, 0) + 1
                state.hook_fires[_entry] = state.hook_fires.get(_entry, 0) + 1
            else:
                state.hook_fires_outside[_entry] = (
                    state.hook_fires_outside.get(_entry, 0) + 1
                )

        def _post(mod, args, output, _entry=entry):
            stack = state.scope_stack.get(_entry)
            if stack and stack.pop():
                state.module_depth[_entry] = max(
                    state.module_depth.get(_entry, 0) - 1, 0
                )

        for target in targets.values():
            target.register_forward_pre_hook(_pre)
            target.register_forward_hook(_post, always_call=True)
        hooked[entry] = len(targets)
        state.module_targets[entry] = len(targets)
        if enclosing:
            name, layer = enclosing[0]
            LOG.warning(
                f"activation_checkpointing.selective: save_modules entry {entry!r} matches "
                f"{len(enclosing)} module(s) that enclose checkpointed decoder "
                f"layers (e.g. {name or '<root>'!r} contains {layer!r}); their "
                "forward runs outside the checkpoint regions, so they were not "
                "hooked. Name a module inside a decoder layer instead."
            )
        if targets:
            LOG.info(
                f"activation_checkpointing.selective: module-scope hooks on {len(targets)} "
                f"modules for save_modules entry {entry!r}"
            )
        elif not enclosing:
            LOG.warning(
                f"activation_checkpointing.selective: save_modules entry {entry!r} matched no "
                f"module in {type(model).__name__}; the rule is inert. Leaf module "
                f"names in this model include: {_leaf_name_hint(model)}"
            )
    return hooked


def build_sac_policy(
    save: list[str] | None = None,
    state: SacPolicyState | None = None,
    save_sliding_window: bool = False,
    recompute_layer_types: list[str] | None = None,
    *,
    save_modules: list[str] | None = None,
    save_matmul_min_k: int | None = None,
) -> Callable:
    """Build an eager SAC policy_fn: MUST_SAVE for matching ops, PREFER_RECOMPUTE otherwise.

    ``save`` entries are either the ``"attention"`` group or substrings matched
    against the qualified op name (e.g. ``"aten::mm"``); ``None`` means
    ``["attention"]`` and ``[]`` saves nothing through the list. Unless
    ``save_sliding_window`` is set, hybrid-model attention calls bounded by a
    sliding window keep being recomputed — SWA is cheap and not worth the saved
    memory; only full-attention calls are saved. Ops registered through
    ``register_mandatory_save`` / ``register_preferred_save`` are decided first,
    regardless of ``save``, the rules and the layer type.

    Two matmul rules follow the save list. ``save_modules``: a matmul dispatched
    while a module-scope hook (``install_module_scope_hooks``) is active is saved.
    ``save_matmul_min_k``: a matmul whose contraction dim K is at least this value
    is saved. Neither rule consults layer types or sliding windows.
    """
    save = _normalize_save(save)
    state = state or SacPolicyState()
    state.save_list = list(save)
    state.save_modules = list(save_modules or [])
    state.save_matmul_min_k = save_matmul_min_k
    state.rule_saves.setdefault("save", 0)
    for entry in state.save_modules:
        state.rule_saves.setdefault(f"module:{entry}", 0)
        state.module_depth.setdefault(entry, 0)
        state.scope_stack.setdefault(entry, [])
        state.hook_fires.setdefault(entry, 0)
        state.hook_fires_outside.setdefault(entry, 0)
    if save_matmul_min_k:
        state.rule_saves.setdefault("shape", 0)
    has_rules = bool(state.save_modules or save_matmul_min_k)
    skip_layer_types = (
        set()
        if save_sliding_window
        else set(
            DEFAULT_RECOMPUTE_LAYER_TYPES
            if recompute_layer_types is None
            else recompute_layer_types
        )
    )

    exact_ops: set = set()
    substrings: list[str] = []
    # (save list matches, is a rule matmul) per op: both depend on the op alone
    per_op: dict[Any, tuple[bool, bool]] = {}
    match_flash_attention = False
    for spec in save:
        if spec == ATTENTION_GROUP:
            exact_ops |= _aten_attention_ops()
            match_flash_attention = True
        else:
            substrings.append(spec)

    def _matches(op: Any) -> bool:
        if op in exact_ops:
            return True
        name = _op_name(op)
        if match_flash_attention and _is_flash_attention_forward(name):
            return True
        return any(sub in name for sub in substrings)

    def _per_op(op: Any) -> tuple[bool, bool]:
        try:
            decision = per_op.get(op)
        except TypeError:  # unhashable op stand-in
            return _matches(op), _op_name(op) in _RULE_MATMUL_OPS
        if decision is None:
            decision = per_op[op] = (
                _matches(op),
                _op_name(op) in _RULE_MATMUL_OPS,
            )
        return decision

    def policy_fn(ctx, op, *args, **kwargs):  # pylint: disable=unused-argument
        registered = registered_save_policy(op, kwargs)
        if registered is not None:
            name = _op_name(op)
            if name not in state.registered_op_names:
                state.registered_op_names.add(name)
                kind = (
                    "required"
                    if registered is CheckpointPolicy.MUST_SAVE
                    else "registered"
                )
                LOG.info(
                    f"activation_checkpointing.selective: saving `{name}` ({kind}; backward "
                    "will not recompute it)"
                )
            return registered
        matched, rule_op = _per_op(op)
        if not matched:
            if not has_rules:
                return CheckpointPolicy.PREFER_RECOMPUTE
            if not rule_op:
                if getattr(ctx, "is_recompute", False):
                    state.recompute_seen = True
                return CheckpointPolicy.PREFER_RECOMPUTE
            return _rule_policy(ctx, op, args)
        name = _op_name(op)
        if state.current_layer_type in skip_layer_types:
            if name not in state.sliding_op_names:
                state.sliding_op_names.add(name)
                LOG.info(
                    f"activation_checkpointing.selective: recomputing `{name}` in "
                    f"{state.current_layer_type} layers"
                )
            if has_rules:
                return _rule_policy(ctx, op, args)
            return CheckpointPolicy.PREFER_RECOMPUTE
        if not save_sliding_window and _is_sliding_window_call(op, args, kwargs):
            if name not in state.sliding_op_names:
                state.sliding_op_names.add(name)
                LOG.info(
                    f"activation_checkpointing.selective: recomputing sliding-window "
                    f"calls of `{name}` (save_sliding_window: false)"
                )
            if has_rules:
                return _rule_policy(ctx, op, args)
            return CheckpointPolicy.PREFER_RECOMPUTE
        if name not in state.saved_op_names:
            state.saved_op_names.add(name)
            LOG.info(
                f"activation_checkpointing.selective: saving `{name}` "
                "(backward will not recompute it)"
            )
        if not getattr(ctx, "is_recompute", False):
            state.rule_saves["save"] += 1
        if has_rules:
            # credit a rule whose op the save list already took, so its
            # diagnostics do not report it inert
            _rule_policy(ctx, op, args)
        return CheckpointPolicy.MUST_SAVE

    def _count(key: str, is_recompute: bool) -> None:
        counts = state.rule_replays if is_recompute else state.rule_saves
        counts[key] = counts.get(key, 0) + 1

    def _rule_policy(ctx, op, args):
        is_recompute = getattr(ctx, "is_recompute", False)
        if is_recompute:
            state.recompute_seen = True
        name = _op_name(op)
        if name not in _RULE_MATMUL_OPS:
            return CheckpointPolicy.PREFER_RECOMPUTE
        active = [e for e, depth in state.module_depth.items() if depth > 0]
        if active:
            for entry in active:
                _count(f"module:{entry}", is_recompute)
                logged = f"module:{entry}:{name}"
                if logged not in state.saved_op_names:
                    state.saved_op_names.add(logged)
                    LOG.info(
                        f"activation_checkpointing.selective: saving `{name}` inside "
                        f"save_modules entry {entry!r} (backward will not "
                        "recompute it)"
                    )
            return CheckpointPolicy.MUST_SAVE
        min_k = state.save_matmul_min_k
        if min_k:
            k = _matmul_k(name, args)
            if k is not None and k >= min_k:
                _count("shape", is_recompute)
                logged = f"shape:{name}"
                if logged not in state.saved_op_names:
                    state.saved_op_names.add(logged)
                    LOG.info(
                        f"activation_checkpointing.selective: saving `{name}` with K={k} >= "
                        f"{min_k} (backward will not recompute it)"
                    )
                return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def observes_recompute() -> bool:
        # only the rule diagnostics read recomputed ops, and they settle after the first
        # _NO_MATCH_WARN_REGIONS regions; torch >= 2.13 no longer asks the policy itself
        return has_rules and not state.warned_dead_saves

    policy_fn.observes_recompute = observes_recompute  # type: ignore[attr-defined]
    return policy_fn


def _warn_unmatched_rules(state: SacPolicyState) -> None:
    """Warn once, per rule, about save rules that never saved a tensor."""
    if state.warned_no_match or state.regions_seen < _NO_MATCH_WARN_REGIONS:
        return
    state.warned_no_match = True
    n = state.regions_seen
    rule_keys = [key for key in state.rule_saves if key != "save"]
    rules_saved = any(state.rule_saves[key] > 0 for key in rule_keys)
    save_list_saved = state.rule_saves.get("save", 0) > 0 or any(
        not name.startswith(("module:", "shape:")) for name in state.saved_op_names
    )
    if state.save_list and not save_list_saved:
        message = (
            f"activation_checkpointing.selective: no op matched the save policy after "
            f"{n} checkpoint regions. Your attention "
            "implementation may not be dispatcher-visible (e.g. a custom "
            "kernel not registered via torch.library)"
        )
        if rules_saved:
            message += ". Module/shape rules did save tensors."
        else:
            message += (
                "; everything is being recomputed as with plain gradient checkpointing."
            )
        LOG.warning(message)
    for entry in state.save_modules:
        if state.rule_saves.get(f"module:{entry}", 0):
            continue
        if state.module_targets.get(entry) == 0:
            continue  # install already warned
        if state.hook_fires.get(entry, 0) == 0 and state.hook_fires_outside.get(
            entry, 0
        ):
            LOG.warning(
                f"activation_checkpointing.selective: save_modules entry {entry!r} never saved "
                f"a tensor after {n} checkpoint regions: its module only runs "
                "outside the checkpoint regions (e.g. lm_head, embed_tokens, a "
                "final norm), so the policy never sees its matmuls. The rule is "
                "inert."
            )
        elif state.hook_fires.get(entry, 0) == 0:
            LOG.warning(
                f"activation_checkpointing.selective: save_modules entry {entry!r} never saved "
                f"a tensor after {n} checkpoint regions: its module hooks never "
                "fired, so the module forward is bypassed (fused kernel such as "
                "lora_mlp_kernel, or a replaced forward). The rule is inert."
            )
        else:
            LOG.warning(
                f"activation_checkpointing.selective: save_modules entry {entry!r} never saved "
                f"a tensor after {n} checkpoint regions: its hooks fired but the "
                "module forward does not dispatch a visible matmul (fused/custom "
                "kernel?). The rule is inert."
            )
    k = state.save_matmul_min_k
    if k and not state.rule_saves.get("shape", 0):
        LOG.warning(
            f"activation_checkpointing.selective: save_matmul_min_k={k} never matched after "
            f"{n} checkpoint regions: no visible matmul with K >= {k} was "
            "dispatched inside a checkpoint region. Lower the threshold (K is a "
            "linear's in_features) or check that the projections are not fused."
        )


def _rule_label(state: SacPolicyState, key: str) -> str:
    if key == "shape":
        return f"save_matmul_min_k={state.save_matmul_min_k}"
    return f"save_modules entry {key.split(':', 1)[1]!r}"


def _warn_dead_rule_saves(state: SacPolicyState) -> None:
    """Warn once about rules whose saved tensors backward's recompute never read."""
    if (
        state.warned_dead_saves
        or not state.recompute_seen
        or state.regions_seen < _NO_MATCH_WARN_REGIONS
    ):
        return
    state.warned_dead_saves = True
    for key, saves in state.rule_saves.items():
        if key == "save" or not saves or state.rule_replays.get(key, 0):
            continue
        LOG.warning(
            f"activation_checkpointing.selective: {_rule_label(state, key)} saved {saves} "
            "tensors in forward but backward's recompute never read one. Torch's "
            "checkpoint early stop ends the replay at the last tensor backward "
            "needs, and this op runs after it (e.g. a layer's final projection "
            "whose output only feeds a residual add), so the rule costs memory "
            "and saves no compute. Target an earlier projection (o_proj, "
            "gate_proj, up_proj) instead."
        )


def run_rule_diagnostics(state: SacPolicyState) -> None:
    """Per-region hook for both context_fns: one-shot rule warnings."""
    _warn_unmatched_rules(state)
    if state.save_modules or state.save_matmul_min_k:
        _warn_dead_rule_saves(state)


def _confined_scope() -> list[torch.nn.Module] | None:
    """The modules every registered save is confined to (``within=``), or None when a
    registered save can match anywhere in a region."""
    if _confined[0] is _UNSET:
        if (
            _MANDATORY_SAVES.ops
            or _MANDATORY_SAVES.namespaces
            or _MANDATORY_SAVES.cpu_copies
            or _PREFERRED_SAVES
        ):
            _confined[0] = None
        else:
            modules: dict[int, torch.nn.Module] = {}
            for scope in _MANDATORY_SAVES.scoped:
                for module in scope.modules:
                    modules.setdefault(id(module), module)
            _confined[0] = list(modules.values())
    return _confined[0]


# checkpoint regions whose SAC mode runs only inside the scope modules, per thread like
# torch's dispatch-mode stack (the recompute runs on the autograd thread)
_SCOPED_REGIONS = threading.local()


def _scoped_regions() -> list[_ScopedRegion]:
    try:
        return _SCOPED_REGIONS.stack
    except AttributeError:
        _SCOPED_REGIONS.stack = []
        return _SCOPED_REGIONS.stack


class _ScopedRegion:
    """One pass of a checkpoint region whose SAC dispatch mode is entered only while a
    scope module runs.

    With an empty save list and every registered save confined to modules, the policy
    recomputes every op outside them, so running those ops without the mode saves the
    same tensors without its per-op Python cost. Module hooks fire in the forward and
    again in the recompute, so both passes enter the mode around the same ops."""

    def __init__(self, mode) -> None:
        self.mode = mode
        self.depth = 0
        self.entered = False

    def __enter__(self):
        self.entered = False
        _scoped_regions().append(self)
        return self

    def enter_mode(self) -> None:
        if self.entered:
            # torch's recompute mode resets its per-op counters on __enter__; a second
            # scope module in the same pass must continue them
            TorchDispatchMode.__enter__(self.mode)
        else:
            self.entered = True
            self.mode.__enter__()

    def __exit__(self, *exc):
        if self.depth:
            self.depth = 0
            self.mode.__exit__(None, None, None)
        _scoped_regions().remove(self)
        return False


def _enter_scoped_mode(_module, _args) -> None:
    regions = _scoped_regions()
    if regions:
        region = regions[-1]
        region.depth += 1
        if region.depth == 1:
            region.enter_mode()


def _exit_scoped_mode(_module, _args, _output) -> None:
    regions = _scoped_regions()
    if regions:
        region = regions[-1]
        if region.depth:
            region.depth -= 1
            if region.depth == 0:
                region.mode.__exit__(None, None, None)


def _hook_scope_modules(modules: list[torch.nn.Module]) -> None:
    for module in modules:
        if getattr(module, "_axolotl_sac_scope_hooked", False):
            continue
        module._axolotl_sac_scope_hooked = True
        module.register_forward_pre_hook(_enter_scoped_mode)
        module.register_forward_hook(_exit_scoped_mode, always_call=True)


def _scoped_contexts(contexts: tuple[Any, Any]) -> tuple[Any, Any] | None:
    """``contexts`` entered only inside the confined scope modules, or None."""
    forward_ctx, recompute_ctx = contexts
    scope = _confined_scope()
    if (
        scope is None
        or torch.compiler.is_compiling()
        or not isinstance(forward_ctx, _CachingTorchDispatchMode)
        or not isinstance(recompute_ctx, _CachedTorchDispatchMode)
    ):
        return None
    _hook_scope_modules(scope)
    # torch's checkpoint sets this on a caching mode it is handed directly
    forward_ctx.respect_saved_tensors_hooks = False
    return _ScopedRegion(forward_ctx), _ScopedRegion(recompute_ctx)


def build_sac_context_fn(
    save: list[str] | None = None,
    save_sliding_window: bool = False,
    state: SacPolicyState | None = None,
    recompute_layer_types: list[str] | None = None,
    *,
    save_modules: list[str] | None = None,
    save_matmul_min_k: int | None = None,
) -> Callable:
    """Return a ``context_fn`` for ``torch.utils.checkpoint.checkpoint``."""
    save = _normalize_save(save)
    state = state or SacPolicyState()
    policy_fn = build_sac_policy(
        save,
        state,
        save_sliding_window,
        recompute_layer_types,
        save_modules=save_modules,
        save_matmul_min_k=save_matmul_min_k,
    )

    # with nothing saved through the list or the rules, only registered saves remain
    confinable = not save and not save_modules and not save_matmul_min_k

    def context_fn():
        state.regions_seen += 1
        run_rule_diagnostics(state)
        contexts = wrap_sac_contexts(
            create_selective_checkpoint_contexts(policy_fn), policy_fn
        )
        if confinable:
            return _scoped_contexts(contexts) or contexts
        return contexts

    return context_fn


def build_selective_checkpointing(
    model,
    save: list[str] | None = None,
    save_sliding_window: bool = False,
    recompute_layer_types: list[str] | None = None,
    offload: bool = False,
    *,
    save_modules: list[str] | None = None,
    save_matmul_min_k: int | None = None,
) -> Callable:
    """Install the SAC hooks on ``model`` and return the ``context_fn`` for its policy.

    ``save=[]`` with no rules builds a policy that saves only the registered
    (mandatory/preferred) ops.
    """
    save = _normalize_save(save)
    state = SacPolicyState()
    skip_layer_types = (
        set()
        if save_sliding_window
        else set(
            DEFAULT_RECOMPUTE_LAYER_TYPES
            if recompute_layer_types is None
            else recompute_layer_types
        )
    )
    if skip_layer_types and save:
        install_layer_type_hooks(model, state)
    if save_modules:
        install_module_scope_hooks(model, state, save_modules)
    if offload:
        from axolotl.monkeypatch.selective_checkpointing_offload import (
            build_sac_offload_context_fn,
        )

        context_fn = build_sac_offload_context_fn(
            save,
            save_sliding_window,
            state,
            recompute_layer_types=recompute_layer_types,
            save_modules=save_modules,
            save_matmul_min_k=save_matmul_min_k,
        )
    else:
        context_fn = build_sac_context_fn(
            save,
            save_sliding_window,
            state,
            recompute_layer_types,
            save_modules=save_modules,
            save_matmul_min_k=save_matmul_min_k,
        )
    rules = (
        f", save_modules={save_modules}, save_matmul_min_k={save_matmul_min_k}"
        if save_modules or save_matmul_min_k
        else ""
    )
    LOG.info(
        f"activation_checkpointing.selective enabled: save={save}{rules} "
        "(eager SAC, non-reentrant)"
    )
    return context_fn


def sac_checkpoint_kwargs(context_fn: Callable) -> dict:
    """``torch.utils.checkpoint`` kwargs that apply a SAC ``context_fn``."""
    kwargs: dict = {"context_fn": context_fn}
    if _SUPPORTS_RESPECT_SAVED_TENSORS_HOOKS:
        kwargs["respect_saved_tensors_hooks"] = False
    return kwargs


def apply_selective_checkpointing(
    model,
    save: list[str] | None = None,
    save_sliding_window: bool = False,
    recompute_layer_types: list[str] | None = None,
    offload: bool = False,
    *,
    save_modules: list[str] | None = None,
    save_matmul_min_k: int | None = None,
) -> None:
    """Wrap the model's checkpointing enable method to inject the SAC ``context_fn``.

    Wrapping the instance method covers every enable call site (axolotl's model
    loader, HF Trainer at train() time, PEFT's kbit prep) without placing a
    non-serializable callable into ``TrainingArguments``. ``save=[]`` with no
    rules installs a policy that saves only the registered (mandatory/preferred) ops.
    """
    enable_name = checkpointing_enable_name(model)
    orig_enable = getattr(model, enable_name)
    if getattr(orig_enable, "_axolotl_sac", False):
        return

    context_fn = build_selective_checkpointing(
        model,
        save,
        save_sliding_window,
        recompute_layer_types,
        offload,
        save_modules=save_modules,
        save_matmul_min_k=save_matmul_min_k,
    )

    def with_sac(checkpointing_kwargs):
        gc_kwargs = dict(checkpointing_kwargs or {})
        gc_kwargs["use_reentrant"] = False
        gc_kwargs["context_fn"] = context_fn
        if _SUPPORTS_RESPECT_SAVED_TENSORS_HOOKS:
            gc_kwargs.setdefault("respect_saved_tensors_hooks", False)
        else:
            gc_kwargs.pop("respect_saved_tensors_hooks", None)
        return gc_kwargs

    # PEFT's kbit prep inspects the signature for the kwargs parameter by name
    if enable_name == "activation_checkpointing_enable":

        def enable_with_sac(activation_checkpointing_kwargs=None, **kwargs):
            return orig_enable(
                activation_checkpointing_kwargs=with_sac(
                    activation_checkpointing_kwargs
                ),
                **kwargs,
            )

    else:

        def enable_with_sac(gradient_checkpointing_kwargs=None, **kwargs):
            return orig_enable(
                gradient_checkpointing_kwargs=with_sac(gradient_checkpointing_kwargs),
                **kwargs,
            )

    enable_with_sac._axolotl_sac = True
    setattr(model, enable_name, enable_with_sac)
