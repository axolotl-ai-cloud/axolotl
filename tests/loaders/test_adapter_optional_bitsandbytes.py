"""Adapter loading must not require bitsandbytes, which pyproject excludes on macOS."""

import importlib
import sys

import pytest
import torch
from torch import nn

_MISSING = object()
_REIMPORT_MODULES = (
    "axolotl.loaders.adapter",
    "axolotl.loaders.model",
    "axolotl.loaders.patch_manager",
    "axolotl.utils.model_shard_quant",
    "axolotl.kernels.lora",
    "axolotl.monkeypatch.lora_kernels",
)


def _parent_attr(name):
    parent_name, _, attr = name.rpartition(".")
    return sys.modules.get(parent_name), attr


def _bind_parent(name, module):
    parent, attr = _parent_attr(name)
    if parent is None:
        return
    if module is _MISSING:
        if hasattr(parent, attr):
            delattr(parent, attr)
        return
    setattr(parent, attr, module)


@pytest.fixture(name="without_bitsandbytes")
def _without_bitsandbytes():
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "bitsandbytes"
        or name.startswith("bitsandbytes.")
        or name in _REIMPORT_MODULES
    }
    saved_parents = {}
    for name in _REIMPORT_MODULES:
        parent, attr = _parent_attr(name)
        saved_parents[name] = (
            getattr(parent, attr, _MISSING) if parent is not None else _MISSING
        )

    for name in list(sys.modules):
        if name == "bitsandbytes" or name.startswith("bitsandbytes."):
            del sys.modules[name]
    sys.modules["bitsandbytes"] = None
    sys.modules["bitsandbytes.nn"] = None
    for name in _REIMPORT_MODULES:
        sys.modules.pop(name, None)
        _bind_parent(name, _MISSING)

    try:
        yield
    finally:
        for name in list(sys.modules):
            if (
                name == "bitsandbytes"
                or name.startswith("bitsandbytes.")
                or name in _REIMPORT_MODULES
            ):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        for name in _REIMPORT_MODULES:
            _bind_parent(name, saved_parents[name])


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


def test_explicit_embedding_kernel_raises_without_accelerator(monkeypatch):
    from axolotl.loaders.patch_manager import PatchManager
    from axolotl.utils.dict import DictDefault

    monkeypatch.setattr(
        "axolotl.utils.schemas.validation.lora_kernel_accelerator_available",
        lambda: False,
    )
    manager = PatchManager(
        DictDefault(
            {
                "lora_mlp_kernel": False,
                "lora_qkv_kernel": False,
                "lora_o_kernel": False,
                "lora_embedding_kernel": True,
                "model_config_type": "llama",
            }
        ),
        model_config=None,
        tokenizer=None,
    )
    with pytest.raises(ValueError, match="CUDA or XPU"):
        manager._apply_lora_kernel_patch(object())


def test_optional_import_restores_loader_module_identity():
    import axolotl.loaders as loaders_pkg
    from axolotl.loaders.model import ModelLoader

    assert sys.modules["axolotl.loaders.model"] is loaders_pkg.model
    assert loaders_pkg.model.ModelLoader is ModelLoader
