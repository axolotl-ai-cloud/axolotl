import ast
from pathlib import Path
from types import SimpleNamespace

from torch import nn


def _load_save_fn():
    base_path = Path(__file__).resolve().parents[1] / "src" / "axolotl" / "core" / "trainers" / "base.py"
    source = base_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    save_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "AxolotlTrainer":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_save":
                    save_node = item
                    break
    assert save_node is not None
    save_node.decorator_list = []
    mod = ast.Module(body=[save_node], type_ignores=[])
    ast.fix_missing_locations(mod)

    captured = {}

    class _DummyPreTrained:
        pass

    ns = {
        "os": __import__("os"),
        "torch": __import__("torch"),
        "LOG": SimpleNamespace(info=lambda *a, **k: None),
        "PreTrainedModel": _DummyPreTrained,
        "PeftModel": _DummyPreTrained,
        "is_peft_available": lambda: False,
        "SAFE_WEIGHTS_NAME": "model.safetensors",
        "TRAINING_ARGS_NAME": "training_args.bin",
        "safetensors": SimpleNamespace(
            torch=SimpleNamespace(save_file=lambda sd, path, metadata=None: captured.update(sd))
        ),
        "Optional": __import__("typing").Optional,
    }
    exec(compile(mod, str(base_path), "exec"), ns)  # noqa: S102
    return ns["_save"], captured


def test_save_strips_checkpoint_wrapped_model_keys(tmp_path):
    _save, captured = _load_save_fn()

    class _Wrapper(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self._checkpoint_wrapped_module = mod

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Wrapper(nn.Linear(2, 2))])

    model = DummyModel()
    raw_sd = model.state_dict()
    assert any("_checkpoint_wrapped_module." in k for k in raw_sd)

    fake_trainer = SimpleNamespace(
        args=__import__("argparse").Namespace(output_dir=str(tmp_path), should_save=True),
        axolotl_cfg=None,
        is_fsdp_enabled=False,
        accelerator=SimpleNamespace(
            is_main_process=True,
            unwrap_model=lambda m, keep_torch_compile=False: m,
        ),
        model=model,
        _save_fsdp2_model_only_checkpoint=lambda *a, **k: None,
        processing_class=None,
        data_collator=None,
        tokenizer=None,
    )

    # 1. Passed-in state_dict (DeepSpeed path)
    _save(fake_trainer, output_dir=str(tmp_path), state_dict=raw_sd)
    assert "layers.0.weight" in captured
    assert "layers.0.bias" in captured
    assert not any("_checkpoint_wrapped_module" in k for k in captured)

    # 2. Implicit self.model.state_dict() path
    captured.clear()
    _save(fake_trainer, output_dir=str(tmp_path), state_dict=None)
    assert "layers.0.weight" in captured
    assert "layers.0.bias" in captured
    assert not any("_checkpoint_wrapped_module" in k for k in captured)
