"""Adapter loading must not require bitsandbytes, which pyproject excludes on macOS."""

import importlib
import sys

import pytest
import torch
from torch import nn


@pytest.fixture(name="without_bitsandbytes")
def _without_bitsandbytes(monkeypatch):
    for name in list(sys.modules):
        if name == "bitsandbytes" or name.startswith("bitsandbytes."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    monkeypatch.setitem(sys.modules, "bitsandbytes.nn", None)
    for name in (
        "axolotl.loaders.adapter",
        "axolotl.loaders.model",
        "axolotl.loaders.patch_manager",
        "axolotl.utils.model_shard_quant",
        "axolotl.kernels.lora",
        "axolotl.monkeypatch.lora_kernels",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)


class _Config:
    model_type = "llama"


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.v_proj = nn.Linear(4, 4)
        self.lm_head = nn.Linear(4, 4)
        self.config = _Config()


def test_adapter_module_imports_without_bitsandbytes(without_bitsandbytes):
    module = importlib.import_module("axolotl.loaders.adapter")
    assert module.bnb is None
    assert module.Params4bit is None


def test_model_loader_imports_without_bitsandbytes(without_bitsandbytes):
    importlib.import_module("axolotl.loaders.model")
    assert "axolotl.utils.model_shard_quant" not in sys.modules


def test_find_all_linear_names_without_bitsandbytes(without_bitsandbytes):
    adapter = importlib.import_module("axolotl.loaders.adapter")
    names = adapter.find_all_linear_names(_TinyModel())
    assert "q_proj" in names
    assert "v_proj" in names


def test_quantized_meta_helpers_are_nops_without_bitsandbytes(without_bitsandbytes):
    adapter = importlib.import_module("axolotl.loaders.adapter")
    model = _TinyModel()
    before = model.q_proj.weight.detach().clone()
    adapter.setup_quantized_meta_for_peft(model)
    adapter.setup_quantized_peft_meta_for_training(model)
    assert torch.equal(model.q_proj.weight, before)


def test_default_lora_config_skips_kernels_without_accelerator(
    without_bitsandbytes, monkeypatch
):
    from axolotl.utils.config import validate_config
    from axolotl.utils.dict import DictDefault

    monkeypatch.setattr(
        "axolotl.utils.schemas.validation.lora_kernel_accelerator_available",
        lambda: False,
    )
    cfg = validate_config(
        DictDefault(
            {
                "adapter": "lora",
                "lora_r": 8,
                "lora_alpha": 16,
                "lora_target_modules": ["q_proj", "v_proj"],
                "datasets": [{"path": "dummy_dataset", "type": "alpaca"}],
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "learning_rate": 1e-5,
                "base_model": "dummy_model",
            }
        ),
        capabilities={"n_gpu": 1, "bf16": False, "compute_capability": None},
        env_capabilities={"torch_version": "2.13.0"},
    )
    assert not cfg.get("lora_mlp_kernel")
    assert not cfg.get("lora_qkv_kernel")
    assert not cfg.get("lora_o_kernel")
    assert not cfg.get("lora_embedding_kernel")


def test_explicit_lora_kernels_raise_without_accelerator(monkeypatch):
    from axolotl.loaders.patch_manager import PatchManager
    from axolotl.utils.dict import DictDefault

    monkeypatch.setattr(
        "axolotl.utils.schemas.validation.lora_kernel_accelerator_available",
        lambda: False,
    )
    manager = PatchManager(
        DictDefault(
            {
                "lora_qkv_kernel": True,
                "lora_o_kernel": False,
                "model_config_type": "llama",
            }
        ),
        model_config=None,
        tokenizer=None,
    )
    with pytest.raises(ValueError, match="CUDA or XPU"):
        manager._apply_self_attention_lora_patch()
