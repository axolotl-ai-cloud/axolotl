"""Serialize sigstore trust-root refreshes across the processes of one machine.

kernels >= 0.19 verifies Hub kernel signatures with sigstore whenever ``sigstore`` is
installed. Each verification builds a TUF updater that replaces ``root.json`` with a
remove followed by a symlink, so ranks verifying at the same time can fail with
``FileExistsError`` surfacing as ``sigstore.errors.TUFError: Failed to refresh TUF
metadata``. A file lock next to sigstore's trust data makes the refreshes take turns.
"""

import functools
from pathlib import Path

from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)

_LOCK_NAME = "axolotl-tuf.lock"


def _lock_path() -> Path:
    import platformdirs

    # the directory sigstore keeps its TUF metadata under, so processes sharing the
    # metadata share the lock
    data_dir = Path(platformdirs.user_data_dir("sigstore-python", "sigstore"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / _LOCK_NAME


def patch_sigstore_trust_lock() -> bool:
    """Wrap ``Verifier.production`` in a cross-process lock. Returns whether sigstore
    is installed (and so patched)."""
    try:
        from sigstore.verify import Verifier
    except ImportError:
        return False

    if getattr(Verifier.production, "_axolotl_trust_lock", False):
        return True

    from filelock import FileLock

    original = Verifier.production.__func__

    @functools.wraps(original)
    def production(cls, *args, **kwargs):
        with FileLock(str(_lock_path())):
            return original(cls, *args, **kwargs)

    production._axolotl_trust_lock = True  # type: ignore[attr-defined]
    Verifier.production = classmethod(production)  # type: ignore[method-assign]
    LOG.debug("serializing sigstore trust-root refreshes across processes")
    return True
