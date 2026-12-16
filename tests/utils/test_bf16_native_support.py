"""`bf16: auto` must ignore emulated bf16 (Turing/Volta), see #4304."""

import os

import pytest
import torch

from axolotl.utils import environment, trainer
from axolotl.utils.dict import DictDefault
from axolotl.utils.environment import is_bf16_natively_supported


def _fake_cuda(monkeypatch, native: bool):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # torch counts emulated bf16 unless `including_emulation=False`
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: native or including_emulation,
    )


def test_turing_emulated_bf16_is_not_native(monkeypatch):
    _fake_cuda(monkeypatch, native=False)
    assert torch.cuda.is_bf16_supported() is True
    assert is_bf16_natively_supported() is False


def test_ampere_bf16_is_native(monkeypatch):
    _fake_cuda(monkeypatch, native=True)
    assert is_bf16_natively_supported() is True


def test_non_cuda_defers_to_transformers(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(environment, "is_torch_bf16_gpu_available", lambda: True)
    assert is_bf16_natively_supported() is True


@pytest.fixture
def restore_environ():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.mark.parametrize(
    "cfg",
    [
        DictDefault(bf16="auto", use_ray=True),
        DictDefault(bf16="auto", bfloat16=True),
        DictDefault(bf16="auto", cut_cross_entropy=True),
    ],
)
@pytest.mark.usefixtures("restore_environ")
def test_optim_env_exports_bf16_when_auto_keeps_bf16(monkeypatch, cfg):
    # no native bf16, but Ray or a conflicting setting keeps bf16 training
    monkeypatch.setattr(trainer, "is_bf16_natively_supported", lambda: False)
    trainer.prepare_optim_env(cfg)
    assert os.environ["ACCELERATE_MIXED_PRECISION"] == "bf16"
