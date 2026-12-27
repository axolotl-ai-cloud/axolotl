"""Ascend NPU device probing helpers.

Every torch/torch_npu import in this module is lazy and exception-safe so the
plugin can be imported (and its entry point inspected) on hosts without an NPU
or without torch installed.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from pathlib import Path

LOG = logging.getLogger(__name__)


class NpuEnvironmentError(RuntimeError):
    """Raised when torch_npu/torch.npu is present but the environment is broken."""


# Exact validated Ascend device names for this training path. Only the A2 /
# Ascend 910B3 profile has been validated; sibling profiles (B1/B2), A3
# (Ascend910_93), A5 (Ascend950) and unknown devices are unvalidated and the
# plugin stays inactive on them by default (opt in via
# ``AXOLOTL_NPU_ENABLE_UNVALIDATED`` to attempt an unvalidated device).
VALIDATED_DEVICE_NAMES: tuple[str, ...] = ("Ascend910B3",)

DISABLE_ENV_VAR = "AXOLOTL_NPU_DISABLE"
UNVALIDATED_DEVICE_OPT_IN_ENV_VAR = "AXOLOTL_NPU_ENABLE_UNVALIDATED"
_DISABLE_TRUTHY: frozenset[str] = frozenset({"1", "true", "yes", "on"})

# In-process cache for the active-NPU probe result, keyed by the activation
# environment variables so runtime env changes are honored. ``None`` means
# "not yet probed"; probe exceptions are never cached. Use
# reset_device_probe_cache() to force a fresh probe.
_ACTIVE_CACHE: tuple[tuple[str | None, str | None, str | None], bool] | None = None


def reset_device_probe_cache() -> None:
    """Clear the in-process ``is_npu_active()`` probe cache."""
    global _ACTIVE_CACHE
    _ACTIVE_CACHE = None


def _active_cache_key() -> tuple[str | None, str | None, str | None]:
    return (
        os.environ.get(DISABLE_ENV_VAR),
        os.environ.get(UNVALIDATED_DEVICE_OPT_IN_ENV_VAR),
        os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    )


def _env_truthy(name: str) -> bool:
    value = os.environ.get(name)
    return value is not None and value.strip().lower() in _DISABLE_TRUTHY


def _npu_disabled() -> bool:
    """Return True when the explicit NPU opt-out environment variable is set."""
    return _env_truthy(DISABLE_ENV_VAR)


def _unvalidated_device_opt_in() -> bool:
    """Return True when the user explicitly opts into unvalidated devices."""
    return _env_truthy(UNVALIDATED_DEVICE_OPT_IN_ENV_VAR)


def _npu_hardware_present() -> bool:
    """Return True when this host looks like it has an Ascend NPU.

    Detection is intentionally import-free (filesystem / environment only) so
    importing this module never requires torch or torch_npu. A visible
    ``/dev/davinci*`` node, ``/dev/davinci_manager``, or a non-empty explicit
    ``ASCEND_RT_VISIBLE_DEVICES`` is treated as NPU hardware being present.
    Presence makes torch_npu/CANN/torch.npu probe failures hard errors instead
    of silently falling back to an inactive CPU/CUDA host.
    """
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible is not None and visible.strip() != "":
        return True
    try:
        if Path("/dev/davinci_manager").exists():
            return True
        return any(Path("/dev").glob("davinci*"))
    except Exception:
        return False


def _torch_module():
    try:
        import torch  # noqa: PLC0415
    except Exception as exc:
        torch_npu_present = _torch_npu_installed()
        hardware_present = _npu_hardware_present()
        if hardware_present:
            detail = (
                " while torch_npu is installed/present"
                if torch_npu_present
                else " on a host with NPU hardware present"
            )
            raise _npu_env_error(
                f"axolotl-npu could not import torch{detail}: "
                f"{type(exc).__name__}: {exc}. Importing torch may auto-load a "
                "broken torch_npu/CANN stack; check the Ascend "
                "driver/CANN/torch_npu installation before retrying.",
                exc,
            ) from exc
        if torch_npu_present:
            LOG.warning(
                "axolotl-npu detected torch_npu is installed/present but could "
                "not import torch (%s: %s); no NPU hardware detected, treating "
                "host as non-NPU",
                type(exc).__name__,
                exc,
            )
        else:
            LOG.debug(
                "torch is not importable (%s: %s); treating host as non-NPU",
                type(exc).__name__,
                exc,
            )
        return None
    return torch


def _torch_npu_installed() -> bool:
    """Best-effort check whether the ``torch_npu`` distribution is present.

    A missing distribution is a normal CPU/CUDA host. A present-but-unimportable
    or present-but-broken distribution is a corrupted NPU environment and must
    not be silently treated as "no NPU".
    """
    if "torch_npu" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("torch_npu") is not None
    except Exception:
        # If locating the module itself fails unexpectedly, assume it may be a
        # broken installation so the import attempt can produce diagnostics.
        return True


def _npu_env_error(
    message: str, exc: BaseException | None = None
) -> NpuEnvironmentError:
    LOG.error("%s", message)
    error = NpuEnvironmentError(message)
    if exc is not None:
        error.__cause__ = exc
    return error


def npu_available() -> bool:
    """Return True when torch_npu reports an available Ascend NPU.

    Probe failures are only fatal when NPU hardware is present on the host
    (:func:`_npu_hardware_present`): a broken ``torch_npu``/CANN installation
    or missing ``torch.npu`` on an NPU host raises
    :class:`NpuEnvironmentError` with the underlying cause instead of silently
    pretending the host has no NPU. On a host without NPU hardware, missing or
    broken torch_npu (or an unavailable ``torch.npu`` probe) logs a
    warning/debug message and returns False.
    """
    if _npu_disabled():
        LOG.debug("axolotl-npu is disabled via %s", DISABLE_ENV_VAR)
        return False

    torch = _torch_module()
    if torch is None:
        return False

    hardware_present = _npu_hardware_present()
    torch_npu_present = _torch_npu_installed()
    try:
        import torch_npu  # noqa: F401, PLC0415
    except ModuleNotFoundError as exc:
        if hardware_present:
            raise _npu_env_error(
                "axolotl-npu detected NPU hardware present but torch_npu is "
                "missing or importing it failed: "
                f"{type(exc).__name__}: {exc}. Check the torch_npu/CANN "
                "installation and reinstall a matching torch_npu build.",
                exc,
            ) from exc
        if torch_npu_present or exc.name not in (None, "torch_npu"):
            LOG.warning(
                "axolotl-npu detected torch_npu is installed/present but importing "
                "it failed (%s: %s); no NPU hardware detected, treating host as "
                "non-NPU",
                type(exc).__name__,
                exc,
            )
        else:
            LOG.debug(
                "torch_npu is not installed; treating host as non-NPU (%s)",
                exc,
            )
        return False
    except Exception as exc:
        if hardware_present:
            raise _npu_env_error(
                "axolotl-npu detected NPU hardware present and torch_npu is "
                "installed/present but importing it failed: "
                f"{type(exc).__name__}: {exc}. Check the torch_npu/CANN "
                "installation before retrying.",
                exc,
            ) from exc
        LOG.warning(
            "axolotl-npu detected torch_npu is installed/present but importing "
            "it failed (%s: %s); no NPU hardware detected, treating host as "
            "non-NPU",
            type(exc).__name__,
            exc,
        )
        return False

    npu = getattr(torch, "npu", None)
    if npu is None:
        message = (
            "axolotl-npu detected torch_npu is installed/present but "
            "torch.npu is unavailable after import. Check the torch_npu/CANN "
            "installation before retrying."
        )
        if hardware_present:
            raise _npu_env_error(message)
        LOG.warning(
            "%s No NPU hardware detected; treating host as non-NPU.",
            message,
        )
        return False
    is_available = getattr(npu, "is_available", None)
    if not callable(is_available):
        message = (
            "axolotl-npu detected torch_npu/torch.npu is present but "
            "torch.npu.is_available() is unavailable. Check the torch_npu/CANN "
            "installation before retrying."
        )
        if hardware_present:
            raise _npu_env_error(message)
        LOG.warning(
            "%s No NPU hardware detected; treating host as non-NPU.",
            message,
        )
        return False
    try:
        available = bool(is_available())
    except Exception as exc:
        if hardware_present:
            raise _npu_env_error(
                "axolotl-npu detected NPU hardware present and "
                "torch_npu/torch.npu is present but torch.npu.is_available() "
                f"raised {type(exc).__name__}: {exc}. Check the Ascend "
                "driver/CANN/torch_npu installation before retrying.",
                exc,
            ) from exc
        LOG.warning(
            "axolotl-npu detected torch_npu/torch.npu is present but "
            "torch.npu.is_available() raised %s: %s; no NPU hardware detected, "
            "treating host as non-NPU",
            type(exc).__name__,
            exc,
        )
        return False
    if not available and hardware_present:
        raise _npu_env_error(
            "axolotl-npu detected NPU hardware present but "
            "torch.npu.is_available() returned False. Check the Ascend "
            "driver/CANN/torch_npu installation before retrying."
        )
    return available


def is_npu_active() -> bool:
    """Return True when this host should use the NPU plugin.

    The probe result is cached in-process (see ``_ACTIVE_CACHE``) so repeated
    call-site checks do not re-import torch_npu or re-query the driver. The
    cache key includes the activation environment variables, and probe
    exceptions are not cached; call :func:`reset_device_probe_cache` to force a
    fresh probe.
    """
    global _ACTIVE_CACHE
    key = _active_cache_key()
    if _ACTIVE_CACHE is not None and _ACTIVE_CACHE[0] == key:
        return _ACTIVE_CACHE[1]
    result = bool(_probe_npu_active())
    _ACTIVE_CACHE = (key, result)
    return result


def _probe_npu_active() -> bool:
    """Probe whether this host should use the NPU plugin (uncached).

    CUDA keeps priority on coexistence hosts: probe CUDA first and return
    False immediately when CUDA is available, without importing or probing
    torch_npu (a broken torch_npu install must not break CUDA hosts). On a
    normal CPU-only host CUDA reports unavailable and the NPU probe decides:
    NPU probe failures raise only when NPU hardware is present, otherwise the
    host is quietly inactive.
    """
    if _npu_disabled():
        LOG.debug("axolotl-npu is disabled via %s", DISABLE_ENV_VAR)
        return False
    torch = _torch_module()
    if torch is None:
        return False
    try:
        cuda = getattr(torch, "cuda", None)
        cuda_is_available = getattr(cuda, "is_available", None)
    except Exception as exc:
        LOG.warning(
            "axolotl-npu could not inspect torch.cuda (%s: %s); treating host "
            "as non-NPU",
            type(exc).__name__,
            exc,
        )
        return False
    if callable(cuda_is_available):
        try:
            cuda_available = bool(cuda_is_available())
        except Exception as exc:
            LOG.warning(
                "axolotl-npu could not determine CUDA availability via "
                "torch.cuda.is_available() (%s: %s); treating host as non-NPU",
                type(exc).__name__,
                exc,
            )
            return False
        if cuda_available:
            return False
    if not npu_available():
        return False
    names = _visible_device_names() or [_device_name()]
    unvalidated = [
        name for name in names if str(name).strip() not in VALIDATED_DEVICE_NAMES
    ]
    if unvalidated:
        if _unvalidated_device_opt_in():
            LOG.warning(
                "axolotl-npu: device(s) %s are not in the validated set %s; "
                "continuing because %s is set. Behavior on unvalidated devices "
                "is not covered by validation.",
                ", ".join(repr(name) for name in unvalidated),
                ", ".join(VALIDATED_DEVICE_NAMES),
                UNVALIDATED_DEVICE_OPT_IN_ENV_VAR,
            )
            return True
        LOG.warning(
            "axolotl-npu: device(s) %s are not in the validated set %s; the "
            "plugin remains inactive so the original execution path is "
            "preserved. Set %s=1 to try an unvalidated device anyway.",
            ", ".join(repr(name) for name in unvalidated),
            ", ".join(VALIDATED_DEVICE_NAMES),
            UNVALIDATED_DEVICE_OPT_IN_ENV_VAR,
        )
        return False
    return True


def _device_name() -> str:
    torch = _torch_module()
    if torch is None:
        return "unknown"
    npu = getattr(torch, "npu", None)
    if npu is None:
        return "unknown"
    get_device_name = getattr(npu, "get_device_name", None)
    if not callable(get_device_name):
        return "unknown"

    current = 0
    current_device = getattr(npu, "current_device", None)
    if callable(current_device):
        try:
            current = int(current_device())
        except Exception:
            current = 0
    try:
        return str(get_device_name(current))
    except Exception:
        if current != 0:
            try:
                return str(get_device_name(0))
            except Exception:
                pass
        return "unknown"


def _visible_device_names() -> list[str]:
    """Return names for every visible Ascend NPU device.

    Uses ``torch.npu.device_count()`` when available; otherwise falls back to
    ``ASCEND_RT_VISIBLE_DEVICES`` to determine the visible device count, and
    finally to the current device.
    """
    torch = _torch_module()
    if torch is None:
        return []
    npu = getattr(torch, "npu", None)
    if npu is None:
        return []
    get_device_name = getattr(npu, "get_device_name", None)
    if not callable(get_device_name):
        return []

    indices: list[int] | None = None
    device_count = getattr(npu, "device_count", None)
    if callable(device_count):
        try:
            count = int(device_count())
        except Exception:
            count = 0
        if count > 0:
            indices = list(range(count))

    if indices is None:
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        if visible:
            entries = [
                part.strip() for part in visible.split(",") if part.strip() != ""
            ]
            if entries:
                indices = list(range(len(entries)))

    if indices is None:
        current = 0
        current_device = getattr(npu, "current_device", None)
        if callable(current_device):
            try:
                current = int(current_device())
            except Exception:
                current = 0
        indices = [current]

    names: list[str] = []
    for idx in indices:
        try:
            names.append(str(get_device_name(idx)))
        except Exception:
            names.append("unknown")
    return names


def validate_device_family() -> str | None:
    """Return the current validated device name, or ``None`` when inactive.

    Unvalidated devices (A3/A5/B1/B2, unknown names, probe failures) do not
    raise: :func:`is_npu_active` logs a warning and keeps the plugin inactive
    unless ``AXOLOTL_NPU_ENABLE_UNVALIDATED`` is explicitly set.
    """
    if not is_npu_active():
        return None
    return _device_name().strip()


def _bf16_supported() -> bool:
    try:
        torch = _torch_module()
        if torch is None:
            LOG.warning(
                "NPU bf16 capability unavailable: torch is not importable; "
                "treating bf16 as unsupported"
            )
            return False
        npu = getattr(torch, "npu", None)
        if npu is None:
            LOG.warning(
                "NPU bf16 capability unavailable: torch.npu is not available; "
                "treating bf16 as unsupported"
            )
            return False
        probe = getattr(npu, "is_bf16_supported", None)
        if not callable(probe):
            LOG.warning(
                "NPU bf16 capability probe torch.npu.is_bf16_supported() is "
                "unavailable; treating bf16 as unsupported"
            )
            return False
        return bool(probe())
    except Exception as exc:
        LOG.warning(
            "NPU bf16 capability probe failed (%s: %s); treating bf16 as unsupported",
            type(exc).__name__,
            exc,
        )
    # Conservative fallback when the probe is unavailable or raises.
    return False


def npu_capabilities() -> tuple[dict, dict]:
    """Return ``(capabilities, env_capabilities)`` for an Ascend NPU host.

    Mirrors the shape expected by ``axolotl.utils.config.validate_config``:
    bf16 comes from ``torch.npu.is_bf16_supported()`` (conservative False on
    probe failure), FP8/TF32 are disabled, and there is no CUDA compute
    capability.
    """
    try:
        n_gpu = int(os.environ.get("WORLD_SIZE", "1"))
    except (TypeError, ValueError):
        n_gpu = 1

    capabilities = {
        "bf16": _bf16_supported(),
        "fp8": False,
        "tf32": False,
        "n_gpu": n_gpu,
        "compute_capability": None,
    }

    torch_version = ""
    try:
        torch = _torch_module()
        if torch is not None:
            torch_version = str(torch.__version__).split("+", maxsplit=1)[0]
    except Exception:
        pass

    env_capabilities = {"torch_version": torch_version}
    return capabilities, env_capabilities
