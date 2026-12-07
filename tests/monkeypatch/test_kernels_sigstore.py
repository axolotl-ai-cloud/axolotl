"""Tests for the cross-process lock around sigstore's trust-root refresh."""

import sys
import types

import pytest
from filelock import FileLock, Timeout

from axolotl.monkeypatch import kernels_sigstore


@pytest.fixture
def fake_sigstore(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    calls = []

    class Verifier:
        @classmethod
        def production(cls, offline=False):
            # the lock is held: a second handle on the same file cannot take it
            with pytest.raises(Timeout):
                FileLock(str(kernels_sigstore._lock_path()), timeout=0).acquire()
            calls.append((cls, offline))
            return "verifier"

    verify = types.ModuleType("sigstore.verify")
    verify.Verifier = Verifier
    monkeypatch.setitem(sys.modules, "sigstore", types.ModuleType("sigstore"))
    monkeypatch.setitem(sys.modules, "sigstore.verify", verify)
    return Verifier, calls


def test_production_runs_under_the_lock(fake_sigstore):
    verifier_cls, calls = fake_sigstore

    assert kernels_sigstore.patch_sigstore_trust_lock() is True
    assert verifier_cls.production(offline=True) == "verifier"

    assert calls == [(verifier_cls, True)]
    lock = kernels_sigstore._lock_path()
    assert lock.name == "axolotl-tuf.lock"
    FileLock(str(lock), timeout=0).acquire()


def test_patch_is_idempotent(fake_sigstore):
    verifier_cls, calls = fake_sigstore

    kernels_sigstore.patch_sigstore_trust_lock()
    patched = verifier_cls.production.__func__
    kernels_sigstore.patch_sigstore_trust_lock()

    assert verifier_cls.production.__func__ is patched
    verifier_cls.production()
    assert len(calls) == 1


def test_no_sigstore_is_a_noop(monkeypatch):
    monkeypatch.setitem(sys.modules, "sigstore.verify", None)

    assert kernels_sigstore.patch_sigstore_trust_lock() is False
