"""Process-local runtime patches for running Axolotl on an Ascend NPU.

``install_patches()`` is idempotent and is only invoked on active NPU hosts.
Most wrappers check :func:`axolotl_npu.device.is_npu_active` at call time and
delegate to the original implementation when the host is not in the active NPU
mode. The LoRA embedding backward patch is installed only on active NPU hosts
and dispatches on the tensor device type (``npu``) to the original
implementation otherwise, so CUDA and CPU behavior stays untouched.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import sys
import threading
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from . import config as npu_config, device as npu_device, merge as npu_merge
from ._util import cfg_enabled, cfg_get

LOG = logging.getLogger(__name__)

_PATCH_LOCK = threading.RLock()
_MISSING = object()

_INSTALLED = False
# key -> (owner, attribute_name, original_value, installed_value)
_ORIGINALS: dict[str, tuple[Any, str, Any, Any]] = {}
# Optional patch steps skipped (missing key or install failure); cleared on
# uninstall so a fresh install always reports its own skips.
_SKIPPED_PATCHES: list[str] = []
# step name -> reason for optional patch steps that are unavailable/skipped.
_UNAVAILABLE_PATCHES: dict[str, str] = {}
# keys that failed to restore during the last uninstall attempt.
_UNINSTALL_FAILURES: list[str] = []

# Last active flag observed by the distributed layout cache wrapper; a state
# flip clears the keyed cache to avoid cross-state MeshSpec reuse.
_DISTRIBUTED_LAST_ACTIVE: bool | None = None

# Sentinel distinguishing "caller omitted inference" from an explicit
# ``inference=False`` (e.g. DPO reference/config_only loads).
_UNSET = object()


def is_npu_active() -> bool:
    """Delegating wrapper so tests can patch either this module or device."""
    return npu_device.is_npu_active()


def npu_capabilities():
    """Delegating wrapper so tests can patch either this module or device."""
    return npu_device.npu_capabilities()


def _mark_wrapped(fn: Any, original: Any) -> Any:
    try:
        fn.__axolotl_npu_wrapped__ = True
        fn.__axolotl_npu_original__ = original
    except Exception:  # pragma: no cover - some builtins reject attrs
        pass
    return fn


def _replace_attr(
    owner: Any,
    name: str,
    value: Any,
    key: str,
    *,
    class_attr: bool = False,
) -> None:
    with _PATCH_LOCK:
        if key not in _ORIGINALS:
            if class_attr and isinstance(owner, type):
                original = owner.__dict__.get(name)
                if original is None:
                    original = getattr(owner, name)
            else:
                original = getattr(owner, name)
            _ORIGINALS[key] = (owner, name, original, value)
        else:
            existing = _ORIGINALS[key]
            _, _, original0 = existing[:3]
            owner0, name0 = existing[0], existing[1]
            _ORIGINALS[key] = (owner0, name0, original0, value)
        setattr(owner, name, value)


def _current_attr(owner: Any, name: str) -> Any:
    if isinstance(owner, type):
        return owner.__dict__.get(name, _MISSING)
    return getattr(owner, name, _MISSING)


def _underlying_func(fn: Any) -> Any:
    return getattr(fn, "__func__", fn)


def _is_our_wrapper(fn: Any) -> bool:
    return bool(getattr(_underlying_func(fn), "__axolotl_npu_wrapped__", False))


# ---------------------------------------------------------------------------
# Capability probing
# ---------------------------------------------------------------------------


def _install_capabilities_patch() -> None:
    try:
        import axolotl.cli.config as cli_config
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import axolotl.cli.config: %s", exc)
        return

    original_gpu = cli_config.gpu_capabilities
    original_fp8 = cli_config.compute_supports_fp8

    def gpu_capabilities():
        if is_npu_active():
            return npu_capabilities()
        return original_gpu()

    _mark_wrapped(gpu_capabilities, original_gpu)
    _replace_attr(
        cli_config,
        "gpu_capabilities",
        gpu_capabilities,
        "cli_config.gpu_capabilities",
    )

    def compute_supports_fp8():
        if is_npu_active():
            return False
        return original_fp8()

    _mark_wrapped(compute_supports_fp8, original_fp8)
    _replace_attr(
        cli_config,
        "compute_supports_fp8",
        compute_supports_fp8,
        "cli_config.compute_supports_fp8",
    )


# ---------------------------------------------------------------------------
# ModelLoader / PatchManager
# ---------------------------------------------------------------------------


def _fix_npu_device_map(loader: Any) -> None:
    """Point the single-device ``npu:N`` map at this rank after original setup."""
    model_kwargs = getattr(loader, "model_kwargs", None)
    if not isinstance(model_kwargs, dict):
        return
    device_map = model_kwargs.get("device_map")
    if isinstance(device_map, str) and device_map.startswith("npu:"):
        try:
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
        except (TypeError, ValueError):
            local_rank = 0
        model_kwargs["device_map"] = f"npu:{local_rank}"


def _validate_npu_attention(cfg: Any) -> None:
    """Enforce the canonical NPU attention gate without silent fallback."""
    npu_config.validate_attention_config(cfg)


def _install_model_loader_patches() -> None:
    try:
        import axolotl.loaders.model as model_mod
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import axolotl.loaders.model: %s", exc)
        return

    model_loader = model_mod.ModelLoader

    original_set_device_map = (
        model_loader.__dict__.get("_set_device_map_config")
        or model_loader._set_device_map_config
    )

    def _set_device_map_config(self, *args, **kwargs):
        result = original_set_device_map(self, *args, **kwargs)
        if is_npu_active():
            _fix_npu_device_map(self)
        return result

    _mark_wrapped(_set_device_map_config, original_set_device_map)
    _replace_attr(
        model_loader,
        "_set_device_map_config",
        _set_device_map_config,
        "ModelLoader._set_device_map_config",
        class_attr=True,
    )

    original_set_attention = (
        model_loader.__dict__.get("_set_attention_config")
        or model_loader._set_attention_config
    )

    def _set_attention_config(self, *args, **kwargs):
        if is_npu_active():
            _validate_npu_attention(getattr(self, "cfg", None))
        return original_set_attention(self, *args, **kwargs)

    _mark_wrapped(_set_attention_config, original_set_attention)
    _replace_attr(
        model_loader,
        "_set_attention_config",
        _set_attention_config,
        "ModelLoader._set_attention_config",
        class_attr=True,
    )


def _cfg_inference_flag(cfg: Any) -> bool:
    """Read ``cfg.inference`` safely from config objects/mappings."""
    return cfg_enabled(cfg_get(cfg, "inference"))


def _cfg_set_inference(cfg: Any, value: bool) -> None:
    """Normalize ``cfg.inference`` to ``value``, failing closed on mismatch."""
    target = bool(value)
    if cfg is None:
        raise RuntimeError(f"Cannot normalize cfg.inference={target}: config is None")
    write_errors: list[str] = []
    if isinstance(cfg, MutableMapping):
        try:
            cfg["inference"] = target
        except Exception as exc:
            write_errors.append(f"mapping assignment failed: {exc}")
        else:
            if _cfg_inference_flag(cfg) == target:
                return
    else:
        try:
            cfg.inference = target
        except Exception as exc:
            write_errors.append(f"attribute assignment failed: {exc}")
        else:
            if _cfg_inference_flag(cfg) == target:
                return
        try:
            cfg["inference"] = target
        except Exception as exc:
            write_errors.append(f"item assignment failed: {exc}")
        else:
            if _cfg_inference_flag(cfg) == target:
                return
    actual = _cfg_inference_flag(cfg)
    detail = "; ".join(write_errors) if write_errors else "read-back mismatch"
    raise RuntimeError(
        f"Cannot normalize cfg.inference={target} on NPU "
        f"(read back {actual!r}): {detail}"
    )


def _freeze_inference_adapter_result(result: Any) -> Any:
    model_obj = result
    if isinstance(result, tuple):
        model_obj = result[0] if result else None
    requires_grad_ = getattr(model_obj, "requires_grad_", None)
    if callable(requires_grad_):
        try:
            requires_grad_(False)
        except Exception as exc:
            raise RuntimeError(
                "Could not freeze NPU inference adapter parameters: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    return result


def _install_model_adapter_patch() -> None:
    """Forward ``cfg.inference`` into adapter loading when the caller omitted it.

    Upstream ``axolotl.loaders.model`` imports ``load_adapter`` by value and
    calls it without ``inference`` for inference runs, so a LoRA adapter is
    built with ``is_trainable=True``. Wrap the module-global binding at the
    single call site: when ``inference`` is not passed explicitly, supply
    ``bool(cfg.inference)``; explicit arguments (including the DPO
    reference/config_only path's ``inference=False, config_only=True``) are
    forwarded unchanged.
    """
    try:
        import axolotl.loaders.model as model_mod
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import axolotl.loaders.model: %s", exc)
        return

    current = model_mod.load_adapter
    original = getattr(current, "__axolotl_npu_original__", current)
    if _is_our_wrapper(current):
        _ORIGINALS.setdefault(
            "model.load_adapter", (model_mod, "load_adapter", original, current)
        )
    else:

        def load_adapter(
            model,
            cfg,
            adapter,
            inference=_UNSET,
            config_only: bool = False,
            *args,
            **kwargs,
        ):
            if not is_npu_active():
                if inference is _UNSET:
                    return original(
                        model,
                        cfg,
                        adapter,
                        *args,
                        config_only=config_only,
                        **kwargs,
                    )
                return original(
                    model,
                    cfg,
                    adapter,
                    *args,
                    inference=inference,
                    config_only=config_only,
                    **kwargs,
                )
            if inference is _UNSET:
                inference = _cfg_inference_flag(cfg)
            result = original(
                model,
                cfg,
                adapter,
                *args,
                inference=inference,
                config_only=config_only,
                **kwargs,
            )
            if inference and not config_only:
                result = _freeze_inference_adapter_result(result)
            return result

        _mark_wrapped(load_adapter, original)
        _replace_attr(
            model_mod,
            "load_adapter",
            load_adapter,
            "model.load_adapter",
        )

    # ModelLoader's explicit ``inference`` argument is the authoritative
    # effective mode. Sync it onto cfg before the loader builds adapters or
    # patch manager state: ``inference=True`` keeps strict inference working
    # without an adapter, while ``inference=False`` overrides any YAML
    # ``inference: true``/``strict: true`` and enforces the adapter scope.
    model_loader = model_mod.ModelLoader
    current_init = model_loader.__dict__.get("__init__") or model_loader.__init__
    original_init = getattr(current_init, "__axolotl_npu_original__", current_init)
    if _is_our_wrapper(current_init):
        _ORIGINALS.setdefault(
            "ModelLoader.__init__",
            (model_loader, "__init__", original_init, current_init),
        )
        return

    def __init__(self, *args, **kwargs):
        cfg = args[0] if args else kwargs.get("cfg")
        if is_npu_active():
            inference = cfg_enabled(kwargs.get("inference", False))
            if inference:
                _cfg_set_inference(cfg, True)
            else:
                # Training/reference/merge loads (``inference=False``) are
                # authoritative even when the YAML sets ``inference: true`` or
                # ``strict: true``: normalize cfg.inference to False so a later
                # adapter load does not freeze the adapter, and always enforce
                # the LoRA-adapter-only training scope.
                _cfg_set_inference(cfg, False)
                flag = _cfg_inference_flag(cfg)
                if flag is not False:
                    raise RuntimeError(
                        "Cannot normalize cfg.inference=False for NPU "
                        f"ModelLoader (read back {flag!r}); refusing to load "
                        "training model with adapter freeze risk"
                    )
                npu_config.validate_adapter_scope(cfg)
        return original_init(self, *args, **kwargs)

    _mark_wrapped(__init__, original_init)
    _replace_attr(
        model_loader,
        "__init__",
        __init__,
        "ModelLoader.__init__",
        class_attr=True,
    )


def _install_patch_manager_patch() -> None:
    try:
        import axolotl.loaders.patch_manager as patch_manager_mod
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import axolotl.loaders.patch_manager: %s", exc)
        return

    patch_manager = patch_manager_mod.PatchManager
    original_patch_attention = (
        patch_manager.__dict__.get("_patch_attention") or patch_manager._patch_attention
    )

    def _patch_attention(self, *args, **kwargs):
        if is_npu_active():
            # Attention hijacks replace attention with flash-attn/xformers CUDA
            # implementations; NPU is served by eager/SDPA instead.
            return None
        return original_patch_attention(self, *args, **kwargs)

    _mark_wrapped(_patch_attention, original_patch_attention)
    _replace_attr(
        patch_manager,
        "_patch_attention",
        _patch_attention,
        "PatchManager._patch_attention",
        class_attr=True,
    )

    original_apply_lora_kernels = (
        patch_manager.__dict__.get("_apply_lora_kernel_patch")
        or patch_manager._apply_lora_kernel_patch
    )

    def _apply_lora_kernel_patch(self, model):
        cfg = getattr(self, "cfg", None)
        if (
            is_npu_active()
            and getattr(cfg, "lora_embedding_kernel", False)
            and not (
                getattr(cfg, "lora_mlp_kernel", False)
                or getattr(cfg, "lora_qkv_kernel", False)
                or getattr(cfg, "lora_o_kernel", False)
            )
        ):
            from peft import PeftModel

            if not isinstance(model, PeftModel):
                if patch_manager_mod.rl_trainer_builds_adapter(cfg):
                    LOG.info(
                        "Deferring the fused LoRA embedding kernel patch to the "
                        "RL trainer build"
                    )
                else:
                    # Upstream's embedding-only path is a no-op for non-PEFT
                    # models; apply_lora_kernel_patches requires a PeftModel.
                    LOG.debug(
                        "Skipping fused LoRA embedding kernel patch for "
                        "non-PEFT model %r",
                        type(model).__name__,
                    )
                return None
            from axolotl.monkeypatch.lora_kernels import apply_lora_kernel_patches

            return apply_lora_kernel_patches(model=model, cfg=cfg)
        return original_apply_lora_kernels(self, model)

    _mark_wrapped(_apply_lora_kernel_patch, original_apply_lora_kernels)
    _replace_attr(
        patch_manager,
        "_apply_lora_kernel_patch",
        _apply_lora_kernel_patch,
        "PatchManager._apply_lora_kernel_patch",
        class_attr=True,
    )


def _install_rl_builder_patch() -> None:
    """Apply the NPU embedding-only LoRA kernel after RL trainers build adapters.

    DPO/IPO/KTO build the PEFT adapter inside the trainer, so the normal
    PatchManager hook defers kernel setup. Upstream the RL builder only
    re-applies kernels when mlp/qkv/o kernels are enabled, which NPU rejects;
    extend that hook for the supported embedding-only NPU path.
    """
    try:
        import axolotl.core.builders.rl as rl_mod
        import axolotl.loaders.patch_manager as patch_manager_mod
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import RL trainer builder: %s", exc)
        return

    builder = rl_mod.HFRLTrainerBuilder
    current_hook = (
        builder.__dict__.get("hook_post_create_trainer")
        or builder.hook_post_create_trainer
    )
    original_hook = getattr(current_hook, "__axolotl_npu_original__", current_hook)
    if _is_our_wrapper(current_hook):
        _ORIGINALS.setdefault(
            "rl_builder.hook_post_create_trainer",
            (builder, "hook_post_create_trainer", original_hook, current_hook),
        )
        return

    def hook_post_create_trainer(self, trainer):
        result = original_hook(self, trainer)
        if not is_npu_active():
            return result
        cfg = getattr(self, "cfg", None)
        if not cfg_get(cfg, "lora_embedding_kernel", False):
            return result
        if (
            cfg_get(cfg, "lora_mlp_kernel", False)
            or cfg_get(cfg, "lora_qkv_kernel", False)
            or cfg_get(cfg, "lora_o_kernel", False)
        ):
            return result
        if not patch_manager_mod.rl_trainer_builds_adapter(cfg):
            return result
        model = getattr(trainer, "model", None)
        try:
            from peft import PeftModel
        except Exception:  # pragma: no cover - defensive
            return result
        if not isinstance(model, PeftModel):
            return result
        if getattr(model, "_axolotl_npu_embedding_kernel_patched", False):
            return result
        from axolotl.monkeypatch.lora_kernels import apply_lora_kernel_patches

        apply_lora_kernel_patches(model=model, cfg=cfg)
        try:
            model._axolotl_npu_embedding_kernel_patched = True
        except Exception:
            pass
        return result

    _mark_wrapped(hook_post_create_trainer, original_hook)
    _replace_attr(
        builder,
        "hook_post_create_trainer",
        hook_post_create_trainer,
        "rl_builder.hook_post_create_trainer",
        class_attr=True,
    )


# ---------------------------------------------------------------------------
# Peer-to-peer probing
# ---------------------------------------------------------------------------


def _is_npu_context_error(exc: BaseException) -> bool:
    """Return True for Ascend's 107002 empty-context probe error."""
    code = getattr(exc, "code", None)
    if code is not None and str(code) == "107002":
        return True
    text = str(exc).lower()
    return "107002" in text or "context is empty" in text


def _npu_device_count(npu: Any) -> int:
    device_count_fn = getattr(npu, "device_count", None)
    if not callable(device_count_fn):
        raise RuntimeError(
            "axolotl-npu cannot validate LOCAL_RANK for the NPU P2P probe: "
            "torch.npu.device_count() is unavailable. Set HCCL_P2P_DISABLE=1 "
            "consistently on all ranks or check the NPU runtime before retrying."
        )
    try:
        return int(device_count_fn())
    except Exception as exc:
        raise RuntimeError(
            "axolotl-npu could not query torch.npu.device_count() for the NPU "
            f"P2P probe: {type(exc).__name__}: {exc}. Set HCCL_P2P_DISABLE=1 "
            "consistently on all ranks or check the NPU devices before retrying."
        ) from exc


def _run_npu_peer_probe(
    npu: Any,
    local_rank: int,
    peer: int,
    probe: Callable[[int, int], Any],
) -> Any:
    """Activate the local NPU context, then run ``probe(local_rank, peer)``."""
    set_device = getattr(npu, "set_device", None)
    if callable(set_device):
        set_device(local_rank)
        return probe(local_rank, peer)

    device_factory = getattr(npu, "device", None)
    if callable(device_factory):
        context = device_factory(local_rank)
        enter = getattr(context, "__enter__", None)
        exit_ = getattr(context, "__exit__", None)
        if callable(enter) and callable(exit_):
            with context:
                return probe(local_rank, peer)

    raise RuntimeError(
        f"torch.npu exposes neither set_device() nor a device() context manager; "
        f"cannot initialize the NPU context for LOCAL_RANK={local_rank} before "
        "probing P2P. Set HCCL_P2P_DISABLE=1 consistently on all ranks or check "
        "the NPU runtime before retrying."
    )


def _p2p_failure_context(
    local_rank: int,
    peer: int,
    device_count: int,
    world_size: int,
) -> str:
    return (
        f"between local devices {local_rank} and {peer} "
        f"(LOCAL_RANK={local_rank}, device_count={device_count}, "
        f"WORLD_SIZE={world_size})"
    )


def check_npu_p2p_support() -> bool:
    """Probe HCCS peer access on Ascend before the process group exists.

    ``prepare_optim_env`` calls this before ``torch.distributed`` is initialized,
    so no collective is available. The local NPU context is initialized first
    (``torch.npu.set_device(local_rank)`` or ``with torch.npu.device(local_rank)``)
    because ``can_device_access_peer`` raises Ascend 107002 ("context is empty")
    without one. A transient context error is retried once; any remaining
    initialization or probe error raises a clear ``RuntimeError`` instead of
    silently assuming P2P support.

    Only an explicit "unsupported" probe result sets
    ``HCCL_P2P_DISABLE=1`` (via ``setdefault``, so all ranks agree and a
    user-provided value wins) and returns True so upstream
    ``prepare_optim_env`` never sets ``NCCL_P2P_DISABLE``. ``NCCL_P2P_DISABLE``
    is never read or modified.
    """
    raw_world_size = os.environ.get("WORLD_SIZE", "1")
    try:
        world_size = int(raw_world_size)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"axolotl-npu invalid WORLD_SIZE={raw_world_size!r} while checking "
            "NPU P2P support. Set HCCL_P2P_DISABLE=1 consistently on all ranks "
            "or fix the launcher environment before retrying."
        ) from exc
    if world_size <= 1:
        return True

    raw_local_rank = os.environ.get("LOCAL_RANK", "0")
    try:
        local_rank = int(raw_local_rank)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"axolotl-npu invalid LOCAL_RANK={raw_local_rank!r} for "
            f"WORLD_SIZE={world_size} while checking NPU P2P support."
        ) from exc
    if local_rank < 0:
        raise RuntimeError(
            f"axolotl-npu invalid LOCAL_RANK={local_rank} for "
            f"WORLD_SIZE={world_size} while checking NPU P2P support. Check "
            "LOCAL_RANK/ASCEND_RT_VISIBLE_DEVICES or set HCCL_P2P_DISABLE=1 "
            "consistently on all ranks."
        )

    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "axolotl-npu could not import torch while checking NPU P2P support: "
            f"{type(exc).__name__}: {exc}. Set HCCL_P2P_DISABLE=1 consistently "
            "on all ranks or check the Python environment."
        ) from exc
    npu = getattr(torch, "npu", None)
    if npu is None:
        raise RuntimeError(
            "axolotl-npu could not find torch.npu while checking NPU P2P "
            "support. Set HCCL_P2P_DISABLE=1 consistently on all ranks or check "
            "the torch_npu installation."
        )

    probe = getattr(npu, "can_device_access_peer", None)
    if not callable(probe):
        raise RuntimeError(
            "axolotl-npu cannot probe NPU P2P support: "
            "torch.npu.can_device_access_peer is unavailable. Set "
            "HCCL_P2P_DISABLE=1 consistently on all ranks or check the torch_npu "
            "installation before retrying."
        )

    device_count = _npu_device_count(npu)
    if local_rank >= device_count:
        raise RuntimeError(
            f"axolotl-npu cannot probe NPU P2P: LOCAL_RANK={local_rank} is "
            f"outside the {device_count} visible NPU device(s) "
            f"(WORLD_SIZE={world_size}). Check LOCAL_RANK/"
            "ASCEND_RT_VISIBLE_DEVICES or set HCCL_P2P_DISABLE=1 consistently "
            "on all ranks."
        )
    if device_count < 2:
        raise RuntimeError(
            f"axolotl-npu cannot probe NPU P2P with {device_count} visible NPU "
            f"device(s) and WORLD_SIZE={world_size}. Check NPU device visibility "
            "or set HCCL_P2P_DISABLE=1 consistently on all ranks."
        )

    peer = local_rank + 1 if local_rank + 1 < device_count else local_rank - 1

    supported: bool | None = None
    last_exc: BaseException | None = None
    for attempt in range(2):
        try:
            supported = bool(_run_npu_peer_probe(npu, local_rank, peer, probe))
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt == 0 and _is_npu_context_error(exc):
                LOG.warning(
                    "NPU P2P probe hit an empty/uninitialized NPU context on "
                    "device %d (%s); re-initializing the device context and "
                    "retrying once",
                    local_rank,
                    exc,
                )
                continue
            raise RuntimeError(
                "axolotl-npu failed to initialize the NPU context or probe P2P "
                f"peer access {_p2p_failure_context(local_rank, peer, device_count, world_size)}: "
                f"{type(exc).__name__}: {exc}. Set HCCL_P2P_DISABLE=1 "
                "consistently on all ranks or check NPU device visibility/"
                "LOCAL_RANK before retrying; refusing to assume P2P support."
            ) from exc

    if supported is None:  # pragma: no cover - defensive; loop breaks or raises
        raise RuntimeError(
            "axolotl-npu did not obtain an NPU P2P probe result "
            f"{_p2p_failure_context(local_rank, peer, device_count, world_size)} "
            f"({last_exc!r}). Set HCCL_P2P_DISABLE=1 consistently on all ranks "
            "or check NPU device visibility/LOCAL_RANK before retrying."
        )

    if not supported:
        os.environ.setdefault("HCCL_P2P_DISABLE", "1")
        LOG.warning(
            "NPU peer access %s reported unsupported; setting "
            "HCCL_P2P_DISABLE=1 (setdefault) and keeping NCCL_P2P_DISABLE untouched",
            _p2p_failure_context(local_rank, peer, device_count, world_size),
        )
    return True


def _install_p2p_patches() -> None:
    try:
        import axolotl.utils.environment as env_mod

        original_env = env_mod.check_cuda_p2p_ib_support

        def check_cuda_p2p_ib_support_env(*args, **kwargs):
            if is_npu_active():
                return check_npu_p2p_support()
            return original_env(*args, **kwargs)

        _mark_wrapped(check_cuda_p2p_ib_support_env, original_env)
        _replace_attr(
            env_mod,
            "check_cuda_p2p_ib_support",
            check_cuda_p2p_ib_support_env,
            "env.check_cuda_p2p_ib_support",
        )
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not patch axolotl.utils.environment: %s", exc)

    try:
        import axolotl.utils.trainer as trainer_mod

        original_trainer = trainer_mod.check_cuda_p2p_ib_support

        def check_cuda_p2p_ib_support_trainer(*args, **kwargs):
            if is_npu_active():
                return check_npu_p2p_support()
            return original_trainer(*args, **kwargs)

        _mark_wrapped(check_cuda_p2p_ib_support_trainer, original_trainer)
        _replace_attr(
            trainer_mod,
            "check_cuda_p2p_ib_support",
            check_cuda_p2p_ib_support_trainer,
            "trainer.check_cuda_p2p_ib_support",
        )
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not patch axolotl.utils.trainer: %s", exc)


# ---------------------------------------------------------------------------
# Gradient clipping
# ---------------------------------------------------------------------------


def _device_backends(group=None) -> dict[str, str]:
    """``{device type: backend name}`` registered on ``group`` (default: WORLD).

    ``dist.get_backend()`` alone is insufficient: a default group created by
    ``init_device_mesh`` without an explicit backend reports ``"undefined"``
    while still registering ``npu:hccl``. Prefer the parsed backend config and
    fall back to the per-device backend accessor.
    """
    try:
        import torch
        import torch.distributed as dist
    except Exception:
        return {}

    config = ""
    try:
        config = str(dist.get_backend_config(group))
    except Exception:
        config = ""
    backends: dict[str, str] = {}
    for item in config.split(","):
        item = item.strip()
        if ":" not in item:
            continue
        device, backend_name = item.split(":", 1)
        device = device.strip()
        backend_name = backend_name.strip().lower()
        if device:
            backends[device] = backend_name
    if backends:
        return backends

    for device_type in ("cuda", "npu", "cpu"):
        try:
            pg = group or dist.distributed_c10d._get_default_group()
            backend = pg._get_backend(torch.device(device_type))
        except Exception:
            backend = None
        if backend is not None:
            backends[device_type] = (
                type(backend).__name__.removeprefix("ProcessGroup").lower()
            )
    return backends


def _collective_device(group=None):
    """Device to stage CPU tensors on for collectives over ``group``."""
    try:
        import torch
        import torch.distributed as dist
    except Exception:
        return None

    try:
        backends = _device_backends(group)
    except Exception:
        backends = {}
    if not backends:
        try:
            name = str(dist.get_backend(group))
        except Exception:
            name = ""
        lower = name.lower()
        if "nccl" in lower:
            backends = {"cuda": "nccl"}
        elif "hccl" in lower:
            backends = {"npu": "hccl"}
        else:
            backends = {"cpu": name or "gloo"}

    for device_type in ("cuda", "npu"):
        backend = backends.get(device_type)
        if backend is None:
            continue
        # gloo registers for cuda too, but over CPU tensors it skips the device round trip
        if backend == "gloo" and "cpu" in backends:
            continue
        module = getattr(torch, device_type, None)
        if module is None:
            continue
        is_available = getattr(module, "is_available", None)
        if not callable(is_available):
            continue
        try:
            if not is_available():
                continue
            current = module.current_device()
        except Exception:  # nosec B112  # probe continues to next backend
            continue
        try:
            return torch.device(device_type, current)
        except Exception:  # nosec B112  # probe continues to next backend
            continue
    return torch.device("cpu")


def _is_hccl_collective(dist, group=None) -> bool:
    backends = _device_backends(group)
    if backends.get("npu") == "hccl":
        return True
    try:
        return "hccl" in str(dist.get_backend(group)).lower()
    except Exception:
        return False


def _install_gradient_clipping_patch() -> None:
    try:
        import axolotl.utils.gradient_clipping as gc_mod
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import axolotl.utils.gradient_clipping: %s", exc)
        return

    original_all_reduce = gc_mod._all_reduce_scalar

    def _all_reduce_scalar(value, op, group=None):
        if not is_npu_active():
            return original_all_reduce(value, op, group)
        try:
            import torch  # noqa: F401
            import torch.distributed as dist
        except Exception:
            return original_all_reduce(value, op, group)

        try:
            if not (dist.is_available() and dist.is_initialized()):
                return original_all_reduce(value, op, group)
        except Exception:
            return original_all_reduce(value, op, group)

        value_device = getattr(value, "device", None)
        if getattr(value_device, "type", None) != "cpu":
            return original_all_reduce(value, op, group)
        if not _is_hccl_collective(dist, group):
            return original_all_reduce(value, op, group)

        staged_device = _collective_device(group)
        if getattr(staged_device, "type", None) != "npu":
            # Could not determine an npu device: keep the original semantics.
            return original_all_reduce(value, op, group)

        staged = value.to(staged_device)
        dist.all_reduce(staged, op=op, group=group)
        return staged.to(value.device)

    _mark_wrapped(_all_reduce_scalar, original_all_reduce)
    _replace_attr(
        gc_mod,
        "_all_reduce_scalar",
        _all_reduce_scalar,
        "gradient_clipping._all_reduce_scalar",
    )

    # Sync any module that imported the symbol by value (none in upstream today,
    # but keep the invariant if a caller starts doing so).
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod is gc_mod:
            continue
        mod_dict = getattr(mod, "__dict__", {})
        if mod_dict.get("_all_reduce_scalar") is original_all_reduce:
            _replace_attr(
                mod,
                "_all_reduce_scalar",
                _all_reduce_scalar,
                f"{mod_name}._all_reduce_scalar",
            )


# ---------------------------------------------------------------------------
# Distributed mesh
# ---------------------------------------------------------------------------


def _npu_device_kind() -> str:
    """Device kind used for NPU active parallelism configs."""
    try:
        import axolotl.utils.distributed as ax_dist

        device_type = ax_dist.get_device_type()
        kind = getattr(device_type, "type", None) or str(device_type)
        kind = str(kind).split(":", 1)[0]
        if kind and kind not in ("cuda", "cpu"):
            return kind
    except Exception:
        pass
    return "npu"


def _install_distributed_patches() -> None:
    global _DISTRIBUTED_LAST_ACTIVE
    try:
        import axolotl.utils.distributed as ax_dist
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import axolotl.utils.distributed: %s", exc)
        return

    # Clear any pre-install cache entries before swapping in the keyed resolver.
    _clear_distributed_cache()

    original_resolve_mesh = ax_dist.resolve_mesh

    def resolve_mesh(
        config,
        *,
        world_size: int,
        world_size_source: str = "env",
        device_kind: str | None = None,
    ):
        if device_kind is None:
            device_kind = "npu" if is_npu_active() else "cuda"
        kwargs: dict[str, Any] = {
            "world_size": world_size,
            "device_kind": device_kind,
        }
        if world_size_source != "env":
            kwargs["world_size_source"] = world_size_source
        return original_resolve_mesh(config, **kwargs)

    _mark_wrapped(resolve_mesh, original_resolve_mesh)
    _replace_attr(
        ax_dist,
        "resolve_mesh",
        resolve_mesh,
        "distributed.resolve_mesh",
    )

    original_resolve_layout = ax_dist._resolve_layout

    @lru_cache(maxsize=32)
    def _cached_resolve_layout(layout: tuple, world_size: int, device_kind: str):
        config = dict(layout)
        partial_reads = getattr(ax_dist, "MESH_READS_PARTIAL", None)
        if world_size == 1 and partial_reads is not None:
            # single-process commands (preprocess, inference, merge) run without the layout
            config = {key: config[key] for key in partial_reads}
        return resolve_mesh(config, world_size=world_size, device_kind=device_kind)

    def _resolve_layout(layout, world_size):
        global _DISTRIBUTED_LAST_ACTIVE
        active = is_npu_active()
        if _DISTRIBUTED_LAST_ACTIVE is not None and active != _DISTRIBUTED_LAST_ACTIVE:
            _cached_resolve_layout.cache_clear()
        _DISTRIBUTED_LAST_ACTIVE = active
        return _cached_resolve_layout(layout, world_size, "npu" if active else "cuda")

    _mark_wrapped(_resolve_layout, original_resolve_layout)
    for attr_name in ("cache_clear", "cache_info", "cache_parameters"):
        attr = getattr(_cached_resolve_layout, attr_name, None)
        if attr is not None:
            try:
                setattr(_resolve_layout, attr_name, attr)
            except Exception:  # pragma: no cover - defensive
                pass
    _replace_attr(
        ax_dist,
        "_resolve_layout",
        _resolve_layout,
        "distributed._resolve_layout",
    )

    parallelism_config_cls = getattr(ax_dist, "ParallelismConfig", None)
    if not isinstance(parallelism_config_cls, type):
        raise RuntimeError(
            "axolotl-npu cannot patch distributed mesh: "
            "axolotl.utils.distributed.ParallelismConfig is missing or not a class"
        )
    original_build_device_mesh = getattr(
        parallelism_config_cls, "build_device_mesh", None
    )
    if not callable(original_build_device_mesh):
        raise RuntimeError(
            "axolotl-npu cannot patch distributed mesh: "
            "ParallelismConfig.build_device_mesh is missing or not callable"
        )
    try:
        build_device_mesh_signature = inspect.signature(original_build_device_mesh)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "axolotl-npu cannot patch distributed mesh: "
            "ParallelismConfig.build_device_mesh signature could not be "
            f"inspected ({type(exc).__name__}: {exc})"
        ) from exc
    missing_build_mesh_params = [
        name
        for name in ("self", "device_type")
        if name not in build_device_mesh_signature.parameters
    ]
    if missing_build_mesh_params:
        raise RuntimeError(
            "axolotl-npu cannot patch distributed mesh: "
            "ParallelismConfig.build_device_mesh signature is incompatible; "
            f"missing required parameter(s): {', '.join(missing_build_mesh_params)}"
        )

    def build_device_mesh(self, device_type):
        if is_npu_active():
            requested_kind = getattr(device_type, "type", None) or str(device_type)
            if str(requested_kind).split(":", 1)[0] == "cuda":
                device_type = _npu_device_kind()
        return original_build_device_mesh(self, device_type)

    _mark_wrapped(build_device_mesh, original_build_device_mesh)
    _replace_attr(
        parallelism_config_cls,
        "build_device_mesh",
        build_device_mesh,
        "ParallelismConfig.build_device_mesh",
        class_attr=True,
    )


# ---------------------------------------------------------------------------
# Chunked cross-entropy
# ---------------------------------------------------------------------------


def _install_chunked_loss_patch() -> None:
    try:
        import axolotl.monkeypatch.loss.chunked as chunked_mod
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import axolotl.monkeypatch.loss.chunked: %s", exc)
        return

    original_build = chunked_mod._build_chunked_ce_loss_fn

    def _build_chunked_ce_loss_fn(num_output_chunks: int = 8, ignore_index: int = -100):
        if is_npu_active():
            # torch.compile's inductor backend has no validated Ascend path yet;
            # run the chunk loop eagerly (same math).
            return chunked_mod.CEWithChunkedOutputLoss(num_output_chunks, ignore_index)
        return original_build(num_output_chunks, ignore_index)

    _mark_wrapped(_build_chunked_ce_loss_fn, original_build)
    _replace_attr(
        chunked_mod,
        "_build_chunked_ce_loss_fn",
        _build_chunked_ce_loss_fn,
        "chunked._build_chunked_ce_loss_fn",
    )


# ---------------------------------------------------------------------------
# LoRA kernel auto-enable
# ---------------------------------------------------------------------------


def _install_lora_kernel_auto_enable_patch() -> None:
    try:
        import axolotl.utils.schemas.validation as validation_mod
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import axolotl validation module: %s", exc)
        return

    original = validation_mod.lora_kernels_auto_enable

    def lora_kernels_auto_enable(get):
        if is_npu_active():
            # The LoRA Triton kernels are CUDA-only; never auto-enable them on NPU.
            return False
        return original(get)

    _mark_wrapped(lora_kernels_auto_enable, original)
    _replace_attr(
        validation_mod,
        "lora_kernels_auto_enable",
        lora_kernels_auto_enable,
        "validation.lora_kernels_auto_enable",
    )

    # Sync modules that imported the symbol by value (notably schemas.config,
    # whose `check_auto_enable_lora_kernels` validator uses the module binding).
    try:
        import axolotl.utils.schemas.config as schema_config
    except Exception:  # pragma: no cover - optional
        schema_config = None  # type: ignore[assignment]
    if schema_config is not None and (
        getattr(schema_config, "lora_kernels_auto_enable", None) is original
    ):
        _replace_attr(
            schema_config,
            "lora_kernels_auto_enable",
            lora_kernels_auto_enable,
            "schemas.config.lora_kernels_auto_enable",
        )


# ---------------------------------------------------------------------------
# LoRA embedding backward
# ---------------------------------------------------------------------------


def _lora_embedding_backward_npu(ctx, grad_output):
    """NPU-safe backward for ``axolotl.kernels.lora.LoRA_Embedding``.

    Ported from the validated NPU adaptation: every flatten uses ``reshape``
    (NPU/autograd tensors are not guaranteed contiguous) and the ``d_A`` scatter
    destination is a contiguous ``[vocab, rank]`` allocation. This function is
    only called when ``grad_output.device.type == "npu"``.
    """
    import torch  # noqa: PLC0415

    def _flat(tensor, *shape):
        return tensor.reshape(*shape)

    s = ctx.s
    has_dora = ctx.has_dora
    has_lora = ctx.has_lora

    d_A = d_B = d_mag = None

    if not has_lora:
        (x,) = ctx.saved_tensors
    elif has_dora:
        x, A, B, after_A, magnitude, mag_scale, combined = ctx.saved_tensors
        combined_flat = _flat(combined, -1, combined.shape[-1])
        grad_flat = _flat(grad_output, -1, grad_output.shape[-1])
        d_mag = (grad_flat * combined_flat).sum(dim=0) * mag_scale / magnitude
        grad_output = grad_output * mag_scale.unsqueeze(0).unsqueeze(0)
    else:
        x, A, B, after_A = ctx.saved_tensors

    if has_lora:
        compute_dtype = torch.float32

        after_A_flat = _flat(after_A, -1, after_A.shape[-1]).to(compute_dtype)
        grad_flat = _flat(grad_output, -1, grad_output.shape[-1]).to(compute_dtype)
        B_f = B.to(compute_dtype)

        B_T = B_f.t()
        d_B_T = torch.empty_like(B_T)
        d_B_T.addmm_(after_A_flat.t(), grad_flat, alpha=s, beta=0)
        d_B = d_B_T.t()

        with torch.autocast(device_type=grad_flat.device.type, enabled=False):
            d_after_A = s * grad_flat @ B_f

        x_flat = _flat(x, -1)

        if ctx.padding_idx is not None:
            pad_mask = x_flat != ctx.padding_idx
            d_after_A = d_after_A * pad_mask.unsqueeze(1).to(d_after_A.dtype)

        if ctx.scale_grad_by_freq:
            counts = torch.bincount(x_flat, minlength=A.shape[1]).clamp(min=1)
            freq_scale = 1.0 / counts[x_flat].unsqueeze(1).to(d_after_A.dtype)
            d_after_A = d_after_A * freq_scale

        # Contiguous [vocab, rank] scatter destination: Ascend's index_add_ is a
        # native in-place kernel (no transposed-stride fast path on NPU).
        d_A_T = torch.zeros(
            (A.shape[1], A.shape[0]), device=A.device, dtype=compute_dtype
        )
        d_A_T.index_add_(0, x_flat, d_after_A)
        d_A = d_A_T.t()

    # x, W, A, B, s, magnitude, padding_idx, max_norm, norm_type,
    # scale_grad_by_freq, sparse
    return (
        None,
        None,
        d_A,
        d_B,
        None,
        d_mag,
        None,
        None,
        None,
        None,
        None,
    )


def _install_merge_patches() -> None:
    import axolotl.cli.merge_lora as merge_lora_mod
    import axolotl.cli.utils.lora_merge as lora_merge

    merge_tensor_key = "lora_merge._merge_tensor_with_lora"
    if merge_tensor_key not in _ORIGINALS:
        original_merge_tensor = lora_merge._merge_tensor_with_lora
        if not _is_our_wrapper(original_merge_tensor):
            wrapper = npu_merge.wrap_merge_tensor_with_lora(
                original_merge_tensor, is_npu_active
            )
            _mark_wrapped(wrapper, original_merge_tensor)
            _replace_attr(
                lora_merge,
                "_merge_tensor_with_lora",
                wrapper,
                merge_tensor_key,
            )

    merge_efficient_key = "lora_merge.merge_lora_sharded_efficient"
    merge_cli_key = "merge_lora.merge_lora_sharded_efficient"
    if merge_efficient_key not in _ORIGINALS and merge_cli_key not in _ORIGINALS:
        original_efficient = lora_merge.merge_lora_sharded_efficient
        cli_efficient = getattr(merge_lora_mod, "merge_lora_sharded_efficient", None)
        if not _is_our_wrapper(original_efficient):
            wrapper = npu_merge.wrap_merge_lora_sharded_efficient(
                original_efficient, is_npu_active
            )
            _mark_wrapped(wrapper, original_efficient)
            _replace_attr(
                lora_merge,
                "merge_lora_sharded_efficient",
                wrapper,
                merge_efficient_key,
            )
            if cli_efficient is original_efficient:
                _replace_attr(
                    merge_lora_mod,
                    "merge_lora_sharded_efficient",
                    wrapper,
                    merge_cli_key,
                )
            elif _is_our_wrapper(cli_efficient):
                _replace_attr(
                    merge_lora_mod,
                    "merge_lora_sharded_efficient",
                    cli_efficient,
                    merge_cli_key,
                )
            else:
                raise RuntimeError(
                    "axolotl.cli.merge_lora.merge_lora_sharded_efficient no longer "
                    "references the upstream merge_lora_sharded_efficient"
                )
        elif _is_our_wrapper(cli_efficient):
            _replace_attr(
                merge_lora_mod,
                "merge_lora_sharded_efficient",
                cli_efficient,
                merge_cli_key,
            )


def _install_lora_embedding_patch() -> None:
    try:
        import axolotl.kernels.lora as lora_mod
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning("Could not import axolotl.kernels.lora: %s", exc)
        return

    if "lora.LoRA_Embedding.backward" in _ORIGINALS:
        return
    lora_embedding = lora_mod.LoRA_Embedding
    original_backward = lora_embedding.backward
    original_raw = getattr(original_backward, "__wrapped__", original_backward)

    def _npu_lora_embedding_backward(ctx, grad_output):
        if getattr(getattr(grad_output, "device", None), "type", None) == "npu":
            return _lora_embedding_backward_npu(ctx, grad_output)
        return original_raw(ctx, grad_output)

    amp_custom_bwd = getattr(lora_mod, "torch_amp_custom_bwd", None)
    if amp_custom_bwd is None:
        from axolotl.kernels.utils import torch_amp_custom_bwd  # noqa: PLC0415

        amp_custom_bwd = torch_amp_custom_bwd

    decorated = amp_custom_bwd(_npu_lora_embedding_backward)
    _mark_wrapped(decorated, original_backward)
    _replace_attr(
        lora_embedding,
        "backward",
        staticmethod(decorated),
        "lora.LoRA_Embedding.backward",
        class_attr=True,
    )


# ---------------------------------------------------------------------------
# Public install / uninstall
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _InstallStep:
    name: str
    keys: tuple[str, ...]
    required: bool


# ``required`` steps protect correctness/safety; a missing key or failure aborts
# startup and rolls back the transaction. Only genuinely pure enhancements are
# ``required=False``: they log a warning, record the skip, roll back their own
# partial keys and let startup continue.
_INSTALL_STEPS: tuple[_InstallStep, ...] = (
    _InstallStep(
        "_install_capabilities_patch",
        ("cli_config.gpu_capabilities", "cli_config.compute_supports_fp8"),
        required=True,
    ),
    _InstallStep(
        "_install_model_loader_patches",
        (
            "ModelLoader._set_device_map_config",
            "ModelLoader._set_attention_config",
        ),
        required=True,
    ),
    _InstallStep(
        "_install_model_adapter_patch",
        ("model.load_adapter", "ModelLoader.__init__"),
        required=True,
    ),
    _InstallStep(
        "_install_patch_manager_patch",
        (
            "PatchManager._patch_attention",
            "PatchManager._apply_lora_kernel_patch",
        ),
        required=True,
    ),
    _InstallStep(
        "_install_rl_builder_patch",
        ("rl_builder.hook_post_create_trainer",),
        required=False,
    ),
    _InstallStep(
        "_install_p2p_patches",
        ("env.check_cuda_p2p_ib_support", "trainer.check_cuda_p2p_ib_support"),
        required=True,
    ),
    _InstallStep(
        "_install_gradient_clipping_patch",
        ("gradient_clipping._all_reduce_scalar",),
        required=True,
    ),
    _InstallStep(
        "_install_distributed_patches",
        (
            "distributed.resolve_mesh",
            "distributed._resolve_layout",
            "ParallelismConfig.build_device_mesh",
        ),
        required=True,
    ),
    _InstallStep(
        "_install_chunked_loss_patch",
        ("chunked._build_chunked_ce_loss_fn",),
        required=False,
    ),
    _InstallStep(
        "_install_lora_kernel_auto_enable_patch",
        ("validation.lora_kernels_auto_enable",),
        required=True,
    ),
    _InstallStep(
        "_install_lora_embedding_patch",
        ("lora.LoRA_Embedding.backward",),
        required=True,
    ),
    _InstallStep(
        "_install_merge_patches",
        (
            "lora_merge._merge_tensor_with_lora",
            "lora_merge.merge_lora_sharded_efficient",
            "merge_lora.merge_lora_sharded_efficient",
        ),
        required=True,
    ),
)

# Explicit precheck table for upstream modules/classes/functions/descriptors
# that each patch step binds to. Missing required symbols abort before any
# wrapper is installed with a clear diagnostic instead of only failing later
# inside a step or producing a vague "missing key" error.
_PATCH_PRECHECK_SYMBOLS: dict[str, tuple[tuple[str, str], ...]] = {
    "_install_capabilities_patch": (
        ("axolotl.cli.config", "gpu_capabilities"),
        ("axolotl.cli.config", "compute_supports_fp8"),
    ),
    "_install_model_loader_patches": (
        ("axolotl.loaders.model", "ModelLoader"),
        ("axolotl.loaders.model", "ModelLoader._set_device_map_config"),
        ("axolotl.loaders.model", "ModelLoader._set_attention_config"),
    ),
    "_install_model_adapter_patch": (
        ("axolotl.loaders.model", "load_adapter"),
        ("axolotl.loaders.model", "ModelLoader.__init__"),
    ),
    "_install_patch_manager_patch": (
        ("axolotl.loaders.patch_manager", "PatchManager"),
        ("axolotl.loaders.patch_manager", "PatchManager._patch_attention"),
        ("axolotl.loaders.patch_manager", "PatchManager._apply_lora_kernel_patch"),
        ("axolotl.loaders.patch_manager", "rl_trainer_builds_adapter"),
        ("axolotl.monkeypatch.lora_kernels", "apply_lora_kernel_patches"),
    ),
    "_install_rl_builder_patch": (
        ("axolotl.core.builders.rl", "HFRLTrainerBuilder"),
        (
            "axolotl.core.builders.rl",
            "HFRLTrainerBuilder.hook_post_create_trainer",
        ),
        ("axolotl.loaders.patch_manager", "rl_trainer_builds_adapter"),
        ("axolotl.monkeypatch.lora_kernels", "apply_lora_kernel_patches"),
    ),
    "_install_p2p_patches": (
        ("axolotl.utils.environment", "check_cuda_p2p_ib_support"),
        ("axolotl.utils.trainer", "check_cuda_p2p_ib_support"),
    ),
    "_install_gradient_clipping_patch": (
        ("axolotl.utils.gradient_clipping", "_all_reduce_scalar"),
    ),
    "_install_distributed_patches": (
        ("axolotl.utils.distributed", "resolve_mesh"),
        ("axolotl.utils.distributed", "_resolve_layout"),
        ("axolotl.utils.distributed", "MESH_READS_PARTIAL"),
        ("axolotl.utils.distributed", "get_device_type"),
        ("axolotl.utils.distributed", "ParallelismConfig"),
        ("axolotl.utils.distributed", "ParallelismConfig.build_device_mesh"),
    ),
    "_install_chunked_loss_patch": (
        ("axolotl.monkeypatch.loss.chunked", "_build_chunked_ce_loss_fn"),
        ("axolotl.monkeypatch.loss.chunked", "CEWithChunkedOutputLoss"),
    ),
    "_install_lora_kernel_auto_enable_patch": (
        ("axolotl.utils.schemas.validation", "lora_kernels_auto_enable"),
        ("axolotl.utils.schemas.config", "lora_kernels_auto_enable"),
    ),
    "_install_lora_embedding_patch": (
        ("axolotl.kernels.lora", "LoRA_Embedding"),
        ("axolotl.kernels.lora", "LoRA_Embedding.backward"),
        ("axolotl.kernels.utils", "torch_amp_custom_bwd"),
    ),
    "_install_merge_patches": (
        ("axolotl.cli.utils.lora_merge", "_merge_tensor_with_lora"),
        ("axolotl.cli.utils.lora_merge", "merge_lora_sharded_efficient"),
        ("axolotl.cli.utils.lora_merge", "_renamed_key_candidates"),
        ("axolotl.cli.utils.lora_merge", "_get_conversion_info"),
        ("axolotl.cli.utils.lora_merge", "_resolve_lora_alpha_for_key"),
        ("axolotl.cli.merge_lora", "merge_lora_sharded_efficient"),
    ),
}

# Required parameter names of the upstream symbols each patch step binds to or
# relies on. Signatures are validated with ``inspect.signature`` during the
# precheck so an upstream signature change fails closed with a clear diagnostic
# instead of silently breaking a wrapper at runtime.
_PATCH_SIGNATURE_CHECKS: dict[tuple[str, str], tuple[str, ...]] = {
    ("axolotl.loaders.model", "load_adapter"): (
        "model",
        "cfg",
        "adapter",
        "inference",
        "config_only",
    ),
    ("axolotl.loaders.model", "ModelLoader.__init__"): ("self", "cfg", "tokenizer"),
    ("axolotl.cli.utils.lora_merge", "_merge_tensor_with_lora"): (
        "tensor",
        "key",
        "lora_state",
        "scale",
        "lora_config_dict",
        "device",
    ),
    ("axolotl.cli.utils.lora_merge", "merge_lora_sharded_efficient"): (
        "base_model_path",
        "lora_adapter_path",
        "output_path",
    ),
    ("axolotl.cli.utils.lora_merge", "_renamed_key_candidates"): (
        "clean_key",
        "weight_renamings",
    ),
    ("axolotl.cli.utils.lora_merge", "_get_conversion_info"): ("base_model_path",),
    ("axolotl.cli.utils.lora_merge", "_resolve_lora_alpha_for_key"): (
        "weight_key",
        "lora_config_dict",
        "weight_renamings",
    ),
    ("axolotl.utils.distributed", "resolve_mesh"): ("config", "world_size"),
    ("axolotl.utils.distributed", "_resolve_layout"): ("layout", "world_size"),
    ("axolotl.utils.distributed", "ParallelismConfig.build_device_mesh"): (
        "self",
        "device_type",
    ),
}


def _cfg_enabled(value: Any) -> bool:
    """Truthiness helper matching config gate semantics for plugin flags."""
    return cfg_enabled(value)


def _optional_patch_required_reason(step_name: str, cfg: Any) -> str | None:
    """Return why an optional patch step is required by ``cfg`` (or None)."""
    if cfg is None:
        return None
    if step_name == "_install_chunked_loss_patch":
        if _cfg_enabled(cfg_get(cfg, "chunked_cross_entropy")):
            return "chunked_cross_entropy is enabled"
        return None
    if step_name == "_install_rl_builder_patch":
        if not _cfg_enabled(cfg_get(cfg, "lora_embedding_kernel")):
            return None
        if not _cfg_enabled(cfg_get(cfg, "adapter")):
            return None
        rl_value = cfg_get(cfg, "rl")
        rl_value = getattr(rl_value, "value", rl_value)
        if isinstance(rl_value, str):
            rl_value = rl_value.strip().lower()
        if rl_value in ("dpo", "ipo", "kto"):
            return "lora_embedding_kernel is enabled for DPO/IPO/KTO adapter training"
        return None
    return None


def _resolve_upstream_symbol(
    module_name: str, path: str
) -> tuple[Any | None, str | None]:
    try:
        obj: Any = importlib.import_module(module_name)
    except Exception as exc:
        return (
            None,
            f"{module_name} could not be imported ({type(exc).__name__}: {exc})",
        )
    traversed = module_name
    for part in path.split("."):
        traversed = f"{traversed}.{part}"
        if obj is None or not hasattr(obj, part):
            return None, f"{traversed} is missing"
        if isinstance(obj, type) and part not in obj.__dict__:
            # Only accept inherited methods that are actually defined on an
            # upstream base class; object.__init__/__repr__ must not satisfy a
            # precheck for a class hook that disappeared from the class.
            owners = [base for base in obj.__mro__ if part in base.__dict__]
            if not owners or all(base is object for base in owners):
                return None, f"{traversed} is missing"
        try:
            obj = getattr(obj, part)
        except Exception as exc:
            return (
                None,
                f"{traversed} could not be read ({type(exc).__name__}: {exc})",
            )
    if obj is None:
        return None, f"{module_name}.{path} is None"
    return obj, None


def _check_upstream_signature(
    module_name: str,
    symbol_path: str,
    obj: Any,
    required_parameters: tuple[str, ...],
) -> list[str]:
    """Validate that ``obj`` exposes every required parameter name."""
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError) as exc:
        return [
            f"{module_name}.{symbol_path} signature could not be inspected "
            f"({type(exc).__name__}: {exc})"
        ]
    missing = [name for name in required_parameters if name not in signature.parameters]
    if not missing:
        return []
    found = ", ".join(signature.parameters) or "<none>"
    return [
        f"{module_name}.{symbol_path} signature is missing required "
        f"parameter(s) {', '.join(missing)} (found: {found})"
    ]


def _precheck_steps(cfg: Any) -> dict[str, str]:
    """Validate upstream symbols before installing any patch.

    Returns optional steps that were unavailable and should be skipped. Raises
    RuntimeError for missing required symbols, signature mismatches, or missing
    optional symbols that the current config actually requires (fail closed).
    """
    skipped: dict[str, str] = {}
    for step in _INSTALL_STEPS:
        issues: list[str] = []
        if not callable(globals().get(step.name)):
            issues.append(f"patch step function {step.name!r} is missing")
        for module_name, symbol_path in _PATCH_PRECHECK_SYMBOLS.get(step.name, ()):
            _obj, error = _resolve_upstream_symbol(module_name, symbol_path)
            if error:
                issues.append(error)
                continue
            required_parameters = _PATCH_SIGNATURE_CHECKS.get(
                (module_name, symbol_path)
            )
            if required_parameters:
                issues.extend(
                    _check_upstream_signature(
                        module_name, symbol_path, _obj, required_parameters
                    )
                )
        if not issues:
            continue
        reason = _optional_patch_required_reason(step.name, cfg)
        if step.required or reason:
            requirement = (
                f"required by config: {reason}"
                if reason and not step.required
                else "required"
            )
            raise RuntimeError(
                f"axolotl-npu cannot install patch step {step.name!r} "
                f"({requirement}): upstream symbol precheck failed: "
                + "; ".join(issues)
            )
        message = "; ".join(issues)
        LOG.warning(
            "axolotl-npu optional patch step %r is unavailable; skipping: %s",
            step.name,
            message,
        )
        skipped[step.name] = message
    return skipped


def _clear_distributed_cache() -> None:
    global _DISTRIBUTED_LAST_ACTIVE
    _DISTRIBUTED_LAST_ACTIVE = None
    try:
        import axolotl.utils.distributed as ax_dist
    except Exception:
        return
    resolve_layout = getattr(ax_dist, "_resolve_layout", None)
    cache_clear = getattr(resolve_layout, "cache_clear", None)
    if callable(cache_clear):
        try:
            cache_clear()
        except Exception:  # pragma: no cover - best effort
            pass


def _installed_keys() -> list[str]:
    """Keys currently installed (attribute replacements)."""
    return list(_ORIGINALS)


def _installed_key_set() -> set[str]:
    return set(_ORIGINALS)


def _split_original_entry(entry: tuple[Any, ...]) -> tuple[Any, str, Any, Any]:
    if len(entry) >= 4:
        owner, name, original, installed = entry[:4]
        return owner, name, original, installed
    owner, name, original = entry[:3]
    return owner, name, original, _MISSING


def _restore_original_keys(keys: list[str]) -> list[str]:
    """Restore owned attributes and return keys that failed to restore.

    An attribute is restored only when its current value is still the exact
    wrapper this plugin installed. If another plugin/user replaced it after
    installation, the foreign value is left untouched and our ownership record
    is released. Restore failures log a warning and keep the record so
    ``uninstall_patches`` can report and retry the failure.
    """
    failures: list[str] = []
    for key in reversed(keys):
        entry = _ORIGINALS.get(key)
        if entry is not None:
            owner, name, original, installed = _split_original_entry(entry)
            current = _current_attr(owner, name)
            if installed is _MISSING:
                owned = _is_our_wrapper(current)
            else:
                owned = current is installed
            if not owned:
                # Another plugin/user replaced our wrapper; never clobber it.
                _ORIGINALS.pop(key, None)
                continue
            try:
                setattr(owner, name, original)
            except Exception as exc:
                LOG.warning(
                    "axolotl-npu could not restore %s on %r: %s", name, owner, exc
                )
                failures.append(key)
                continue
            _ORIGINALS.pop(key, None)
            continue
    return failures


def get_skipped_patches() -> list[str]:
    """Optional patch steps skipped during the current install (empty if none)."""
    with _PATCH_LOCK:
        return list(_SKIPPED_PATCHES)


def get_unavailable_patches() -> dict[str, str]:
    """Optional patch steps currently unavailable, mapped to the reason."""
    with _PATCH_LOCK:
        return dict(_UNAVAILABLE_PATCHES)


def get_uninstall_failures() -> list[str]:
    """Patch keys that failed to restore during the last uninstall attempt."""
    with _PATCH_LOCK:
        return list(_UNINSTALL_FAILURES)


def has_installed_patches() -> bool:
    """Return True when this plugin currently owns any live patch state."""
    with _PATCH_LOCK:
        return bool(_ORIGINALS or _INSTALLED)


def _rollback_new_keys(before_keys: set[str]) -> list[str]:
    new_keys = [key for key in _installed_keys() if key not in before_keys]
    return _restore_original_keys(new_keys)


def _mark_optional_unavailable(step_name: str, reason: str) -> None:
    _SKIPPED_PATCHES.append(step_name)
    _UNAVAILABLE_PATCHES[step_name] = reason


def _optional_failure_message(
    step: _InstallStep,
    cfg: Any,
    module_symbols: str,
    detail: str,
) -> str:
    reason = _optional_patch_required_reason(step.name, cfg)
    return (
        f"axolotl-npu patch step {step.name!r} is required by config "
        f"({reason}) but {detail} for patch keys [{module_symbols}]"
    )


def install_patches(cfg: Any = None) -> None:
    """Install all NPU compatibility patches once per process (transactionally).

    ``cfg`` is optional for backward compatibility. When supplied, optional
    patch steps that the configuration actually needs (for example
    ``chunked_cross_entropy`` or DPO/IPO/KTO ``lora_embedding_kernel``) fail
    closed with a clear RuntimeError instead of being silently skipped.
    """
    global _INSTALLED, _SKIPPED_PATCHES, _UNAVAILABLE_PATCHES, _UNINSTALL_FAILURES
    with _PATCH_LOCK:
        if _UNINSTALL_FAILURES:
            raise RuntimeError(
                "axolotl-npu patches are in a partially installed/uninstalled "
                f"state (failed keys: {', '.join(_UNINSTALL_FAILURES)}); call "
                "uninstall_patches() to retry and clear state before reinstalling"
            )
        if _INSTALLED:
            if cfg is not None:
                for step in _INSTALL_STEPS:
                    if step.required:
                        continue
                    reason = _optional_patch_required_reason(step.name, cfg)
                    if reason and step.name in _UNAVAILABLE_PATCHES:
                        raise RuntimeError(
                            f"axolotl-npu patch step {step.name!r} is required by "
                            f"config ({reason}) but is unavailable: "
                            f"{_UNAVAILABLE_PATCHES[step.name]}"
                        )
            return
        if _ORIGINALS:
            residual_keys = _installed_keys()
            raise RuntimeError(
                "axolotl-npu patch state is inconsistent (residual keys: "
                f"{', '.join(residual_keys)}); call uninstall_patches() to "
                "restore and clear state before reinstalling"
            )
        if not is_npu_active():
            return
        if not npu_device.validate_device_family():
            return

        pre_existing_keys = _installed_key_set()
        _SKIPPED_PATCHES = []
        _UNAVAILABLE_PATCHES = {}
        _UNINSTALL_FAILURES = []
        try:
            unavailable = _precheck_steps(cfg)
            for step_name, reason in unavailable.items():
                _mark_optional_unavailable(step_name, reason)

            for step in _INSTALL_STEPS:
                if step.name in _UNAVAILABLE_PATCHES:
                    continue
                module_symbols = ", ".join(step.keys)
                required_reason = _optional_patch_required_reason(step.name, cfg)
                step_fn = globals().get(step.name)
                if not callable(step_fn):
                    issue = (
                        f"axolotl-npu required patch step {step.name!r} is missing "
                        f"for patch keys: {module_symbols}"
                    )
                    if step.required:
                        raise RuntimeError(issue)
                    if required_reason:
                        raise RuntimeError(
                            f"{issue} (required by config: {required_reason})"
                        )
                    LOG.warning(
                        "axolotl-npu optional patch step %r is missing for keys "
                        "%s; skipping",
                        step.name,
                        module_symbols,
                    )
                    _mark_optional_unavailable(
                        step.name,
                        f"patch step function {step.name!r} is missing",
                    )
                    continue

                before_keys = _installed_key_set()
                try:
                    step_fn()
                except BaseException as exc:
                    rollback_failures = _rollback_new_keys(before_keys)
                    if rollback_failures:
                        LOG.error(
                            "axolotl-npu patch step %r failed and partial rollback "
                            "could not restore keys: %s",
                            step.name,
                            ", ".join(rollback_failures),
                        )
                        raise RuntimeError(
                            f"axolotl-npu patch step {step.name!r} failed and "
                            "rollback of partially installed keys failed "
                            f"({', '.join(rollback_failures)}): "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        raise
                    if step.required:
                        raise RuntimeError(
                            f"axolotl-npu required patch step {step.name!r} failed "
                            f"for patch keys [{module_symbols}]: "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    if required_reason:
                        raise RuntimeError(
                            _optional_failure_message(
                                step,
                                cfg,
                                module_symbols,
                                f"failed ({type(exc).__name__}: {exc})",
                            )
                        ) from exc
                    LOG.warning(
                        "axolotl-npu optional patch step %r failed for keys %s "
                        "(%s: %s); rolling back this step and skipping",
                        step.name,
                        module_symbols,
                        type(exc).__name__,
                        exc,
                    )
                    _mark_optional_unavailable(
                        step.name, f"{type(exc).__name__}: {exc}"
                    )
                    continue

                missing = [key for key in step.keys if key not in _installed_key_set()]
                if missing:
                    rollback_failures = _rollback_new_keys(before_keys)
                    if rollback_failures:
                        LOG.error(
                            "axolotl-npu patch step %r did not install all keys "
                            "and rollback failed: %s",
                            step.name,
                            ", ".join(rollback_failures),
                        )
                        raise RuntimeError(
                            f"axolotl-npu patch step {step.name!r} did not install "
                            f"required keys {', '.join(missing)} and rollback failed "
                            f"({', '.join(rollback_failures)})"
                        )
                    if step.required:
                        raise RuntimeError(
                            f"axolotl-npu required patch step {step.name!r} did not "
                            f"install required patch keys: {', '.join(missing)}"
                        )
                    if required_reason:
                        raise RuntimeError(
                            _optional_failure_message(
                                step,
                                cfg,
                                module_symbols,
                                f"did not install required keys ({', '.join(missing)})",
                            )
                        )
                    LOG.warning(
                        "axolotl-npu optional patch step %r did not install keys %s; "
                        "rolling back this step and skipping",
                        step.name,
                        ", ".join(missing),
                    )
                    _mark_optional_unavailable(
                        step.name,
                        f"did not install keys: {', '.join(missing)}",
                    )
                    continue
        except BaseException as exc:
            rollback_failures = _rollback_new_keys(pre_existing_keys)
            _SKIPPED_PATCHES = []
            _UNAVAILABLE_PATCHES = {}
            _clear_distributed_cache()
            if rollback_failures:
                _UNINSTALL_FAILURES = list(dict.fromkeys(rollback_failures))
                # Keep the failed/installed state so install_patches() refuses
                # to double-wrap residual wrappers until uninstall succeeds.
                _INSTALLED = True
                LOG.error(
                    "axolotl-npu patch installation failed and rollback could not "
                    "restore keys: %s",
                    ", ".join(_UNINSTALL_FAILURES),
                )
                raise RuntimeError(
                    "axolotl-npu patch installation failed and rollback could not "
                    f"restore keys: {', '.join(_UNINSTALL_FAILURES)}; original "
                    f"error: {type(exc).__name__}: {exc}"
                ) from exc
            _INSTALLED = False
            _UNINSTALL_FAILURES = []
            raise
        _INSTALLED = True


def uninstall_patches() -> bool:
    """Restore plugin-owned patched attributes (primarily for test isolation).

    Returns True when everything owned by this plugin was restored (or had
    already been replaced by a foreign owner and was left untouched). Returns
    False and keeps the failed records/installed state when any restore fails,
    so callers can diagnose or retry instead of observing a half-uninstalled
    plugin reported as success.
    """
    global _INSTALLED, _SKIPPED_PATCHES, _UNAVAILABLE_PATCHES, _UNINSTALL_FAILURES
    with _PATCH_LOCK:
        if not _ORIGINALS and not _INSTALLED:
            _UNINSTALL_FAILURES = []
            return True
        # Clear the installed cache wrapper before restoring upstream functions,
        # then clear the restored upstream cache as well.
        _clear_distributed_cache()
        keys = _installed_keys()
        failures = _restore_original_keys(keys)
        if failures:
            _UNINSTALL_FAILURES = list(dict.fromkeys(failures))
            _INSTALLED = True
            LOG.warning(
                "axolotl-npu failed to restore patch entries [%s]; keeping "
                "installed state for diagnostics/retry",
                ", ".join(_UNINSTALL_FAILURES),
            )
            return False
        _SKIPPED_PATCHES = []
        _UNAVAILABLE_PATCHES = {}
        _INSTALLED = False
        _UNINSTALL_FAILURES = []
        _clear_distributed_cache()
        return True
