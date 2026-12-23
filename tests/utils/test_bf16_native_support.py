"""`bf16: auto` must ignore emulated bf16 (Turing/Volta), see #4304."""

import os

import pytest
import torch
from peft import LoraConfig, get_peft_model

from axolotl.utils import config, environment, trainer
from axolotl.utils.dict import DictDefault
from axolotl.utils.environment import is_bf16_natively_supported
from axolotl.utils.lora_precision import upcast_lora_parameters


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
    "options, amp, dtype",
    [
        ({}, "fp16", torch.float32),
        ({"adapter": "lora"}, "fp16", torch.float16),
        ({"adapter": "qlora"}, "fp16", torch.float16),
        (
            {"adapter": "qlora", "peft_autocast_adapter_dtype": False},
            "bf16",
            torch.bfloat16,
        ),
        (
            {"adapter": "lora", "peft_autocast_adapter_dtype": False, "fp16": False},
            "no",
            torch.float32,
        ),
        ({"fp16": False}, "no", torch.float32),
        ({"float16": True}, "no", torch.float16),
        ({"float32": True}, "no", torch.float32),
        ({"float32": False}, "bf16", torch.bfloat16),
        ({"bfloat16": True}, "bf16", torch.bfloat16),
        ({"cut_cross_entropy": True}, "bf16", torch.bfloat16),
        ({"cut_cross_entropy": True, "fp16": False}, "bf16", torch.bfloat16),
        (
            {"cut_cross_entropy": True, "adapter": "lora", "fp16": False},
            "bf16",
            torch.bfloat16,
        ),
        (
            {"cut_cross_entropy": True, "fp16": False, "float16": True},
            "no",
            torch.float16,
        ),
        ({"capabilities": {"bf16": True}}, "bf16", torch.bfloat16),
        ({"capabilities": {"bf16": True}, "fp16": True}, "fp16", torch.float16),
        ({"use_ray": True, "capabilities": {"bf16": False}}, "fp16", torch.float32),
        ({"use_ray": True, "capabilities": {"bf16": True}}, "bf16", torch.bfloat16),
    ],
)
@pytest.mark.usefixtures("restore_environ")
def test_auto_precision_before_accelerator(monkeypatch, options, amp, dtype):
    cfg = DictDefault(bf16="auto", **options)
    monkeypatch.setattr(config, "is_bf16_natively_supported", lambda: False)
    trainer.prepare_optim_env(cfg)
    assert os.environ["ACCELERATE_MIXED_PRECISION"] == amp
    config.resolve_dtype(cfg)
    assert bool(cfg.bf16) == (amp == "bf16")
    assert bool(cfg.fp16) == (amp == "fp16")
    assert cfg.torch_dtype == dtype


@pytest.mark.parametrize(
    "peft_upcast, fp32_gradients, dtype",
    [
        (True, False, torch.float16),
        (False, False, torch.bfloat16),
        (False, True, torch.float16),
    ],
)
def test_auto_lora_optimizer_step(peft_upcast, fp32_gradients, dtype):
    cfg = DictDefault(
        bf16="auto",
        capabilities={"bf16": False},
        adapter="lora",
        peft_autocast_adapter_dtype=peft_upcast,
        lora_fp32_gradients=fp32_gradients,
    )
    config.resolve_dtype(cfg)
    model = get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(4, 4, dtype=cfg.torch_dtype)),
        LoraConfig(r=2, target_modules=["0"]),
        autocast_adapter_dtype=cfg.peft_autocast_adapter_dtype,
    )
    if cfg.lora_fp32_gradients:
        upcast_lora_parameters(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cpu", enabled=bool(cfg.fp16), init_scale=1.0)
    loss = model(torch.ones(1, 4, dtype=cfg.torch_dtype)).float().sum()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    assert cfg.torch_dtype == dtype
    assert scaler.is_enabled() == (dtype == torch.float16)


@pytest.mark.usefixtures("restore_environ")
def test_ray_driver_defers_auto_precision(monkeypatch):
    cfg = DictDefault(bf16="auto", use_ray=True)
    monkeypatch.setattr(
        config, "is_bf16_natively_supported", lambda: pytest.fail("driver GPU probe")
    )
    trainer.prepare_optim_env(cfg)
    assert cfg.bf16 == "auto"
    assert cfg.fp16 is None and cfg.float32 is None


@pytest.mark.parametrize(
    "policy, amp",
    [
        (None, "fp16"),
        ("fp16", "fp16"),
        ("fp32", "bf16"),
        ({"param_dtype": "native"}, "bf16"),
        ({"param_dtype": "float32"}, "bf16"),
        ({"reduce_dtype": "float32"}, "fp16"),
        (
            {
                "param_dtype": "float16",
                "overrides": [{"modules": ["$root"], "param_dtype": "float32"}],
            },
            "bf16",
        ),
        (
            {
                "param_dtype": "float32",
                "overrides": [{"modules": ["$root"], "param_dtype": "float16"}],
            },
            "fp16",
        ),
    ],
)
@pytest.mark.usefixtures("restore_environ")
def test_auto_precision_with_cce_and_fsdp2(policy, amp):
    cfg = DictDefault(
        bf16="auto",
        capabilities={"bf16": False},
        cut_cross_entropy=True,
        fsdp_config={"mixed_precision_policy": policy},
    )
    trainer.prepare_optim_env(cfg)
    config.resolve_dtype(cfg)
    assert os.environ["ACCELERATE_MIXED_PRECISION"] == amp
    assert bool(cfg.float32) == (amp == "fp16")
    assert cfg.torch_dtype == (torch.float32 if amp == "fp16" else torch.bfloat16)


@pytest.mark.usefixtures("restore_environ")
def test_auto_precision_precedes_deepspeed_init(monkeypatch):
    cfg = DictDefault(
        bf16="auto",
        capabilities={"bf16": False},
        deepspeed={"zero_optimization": {"stage": 2}},
    )
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "bf16")
    seen = []

    def check_precision(cfg, stage):
        seen.append((stage, os.environ["ACCELERATE_MIXED_PRECISION"], cfg.float32))

    monkeypatch.setattr(trainer, "setup_deepspeed_env", check_precision)
    trainer.prepare_optim_env(cfg)
    assert seen == [(2, "fp16", True)]
