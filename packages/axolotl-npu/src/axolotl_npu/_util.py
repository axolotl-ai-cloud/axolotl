"""Shared configuration access helpers for the axolotl-npu plugin."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_FALSEY_STRINGS = frozenset({"", "false", "none", "null", "0", "no", "off"})


def cfg_enabled(value: Any) -> bool:
    """Return whether a config value should be treated as enabled.

    This is the single truthiness rule shared by the plugin config gate and
    runtime patches: ``None``/``False`` and the strings ``""``/``false``/
    ``none``/``null``/``0``/``no``/``off`` (case-insensitive, stripped) are
    disabled; other truthy values (including ``"true"``/``"1"``/``"yes"``) are
    enabled. Conversion errors are treated as disabled.
    """
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in _FALSEY_STRINGS
    try:
        return bool(value)
    except Exception:
        return False


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping or config object with uniform semantics.

    Lookup precedence:

    * ``None`` config -> ``default``.
    * ``Mapping`` -> ``cfg.get(key, default)``.
    * object with a callable ``get`` -> ``cfg.get(key, default)``, retrying
      ``cfg.get(key)`` for getters that only accept a single key.
    * otherwise -> ``getattr(cfg, key, default)``.

    Lookup/probe failures yield ``default`` instead of escaping. A present key
    whose value is ``None`` returns ``None`` (it is not treated as missing).
    """
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        try:
            return cfg.get(key, default)
        except Exception:
            return default
    try:
        getter = getattr(cfg, "get", None)
    except Exception:
        getter = None
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            try:
                return getter(key)
            except Exception:
                return default
        except Exception:
            return default
    try:
        return getattr(cfg, key, default)
    except Exception:
        return default
