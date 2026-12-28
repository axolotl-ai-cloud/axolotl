"""Tests for scripts/check_greedy_inference.py quality checks."""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "packages"
    / "axolotl-npu"
    / "scripts"
    / "check_greedy_inference.py"
)


@pytest.fixture
def greedy_module():
    spec = importlib.util.spec_from_file_location("check_greedy_inference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_args_supports_repetition_penalty_and_disable_adapter(greedy_module):
    args = greedy_module.parse_args(
        [
            "--config",
            "cfg.yaml",
            "--repetition-penalty",
            "1.1",
            "--disable-adapter",
            "--max-new-tokens",
            "32",
        ]
    )
    assert args.repetition_penalty == 1.1
    assert args.disable_adapter is True
    assert args.max_new_tokens == 32
    defaults = greedy_module.parse_args(["--config", "cfg.yaml"])
    assert defaults.repetition_penalty == 1.0
    assert defaults.disable_adapter is False


def test_assess_generation_flags_repeated_loop(greedy_module):
    loop = list(range(10, 30)) * 5
    result = greedy_module.assess_generation(" ".join(["word"] * len(loop)), loop)
    assert result["degenerate"] is True
    assert result["garbled"] is False
    assert result["quality_ok"] is False
    assert result["metrics"]["repeated_ngram_ratio"] > 0.30


def test_assess_generation_passes_normal_short_output(greedy_module):
    ids = list(range(1, 25))
    result = greedy_module.assess_generation("The capital of France is Paris.", ids)
    assert result["degenerate"] is False
    assert result["garbled"] is False
    assert result["quality_ok"] is True
    assert result["metrics"]["max_ngram_repeat"] == 1


def test_assess_generation_flags_garbled_and_empty(greedy_module):
    ids = list(range(1, 25))
    empty = greedy_module.assess_generation("   ", [])
    assert empty["quality_ok"] is False
    assert empty["degenerate"] is True
    garbled = greedy_module.assess_generation("abc\ufffd\ufffd\ufffd", ids)
    assert garbled["garbled"] is True
    assert garbled["quality_ok"] is False


def _run_fake(
    monkeypatch,
    greedy_module,
    output_ids,
    prompt="The capital of France is",
    extra_args=(),
    model_cls=None,
):
    vocab = {i: f" tok{i}" for i in range(1, 1000)}
    vocab[1] = prompt

    class FakeTokenizer:
        bos_token_id = None
        eos_token_id = None
        pad_token_id = None

        def __call__(self, text, return_tensors=None):
            return {"input_ids": torch.tensor([[1]])}

        def decode(self, ids):
            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            return "".join(vocab.get(int(i), "?") for i in ids)

    class FakeModel:
        device = "cpu"

        def to(self, device, dtype=None):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            self.last_kwargs = kwargs
            seq = [1] + list(output_ids)
            return SimpleNamespace(sequences=torch.tensor([seq]))

    fake_model = FakeModel() if model_cls is None else model_cls()
    cfg = SimpleNamespace(
        base_model="fake/model",
        device="cpu",
        torch_dtype=torch.float32,
        adapter="lora",
        lora_model_dir=None,
    )
    monkeypatch.setattr(
        "axolotl.cli.config.load_cfg", lambda *a, **k: cfg, raising=False
    )
    monkeypatch.setattr(
        "axolotl.cli.utils.load_model_and_tokenizer",
        lambda **kwargs: (fake_model, FakeTokenizer(), None),
        raising=False,
    )
    monkeypatch.setattr(greedy_module, "_plugin_active", lambda: True)
    argv = ["--config", "cfg.yaml", "--max-new-tokens", "64", *extra_args]
    return greedy_module.run_diagnostic(greedy_module.parse_args(argv)), fake_model


def test_run_diagnostic_fails_on_degenerate_loop(monkeypatch, greedy_module):
    loop = list(range(10, 26)) * 4
    (result, status), _ = _run_fake(monkeypatch, greedy_module, loop)
    assert status == 1
    assert result["degenerate"] is True
    assert "degenerate_repetition" in result["failure_reasons"]
    assert result["quality_ok"] is False


def test_run_diagnostic_passes_clean_output_and_sets_generation_config(
    monkeypatch, greedy_module
):
    clean = list(range(100, 120))
    (result, status), fake_model = _run_fake(monkeypatch, greedy_module, clean)
    assert status == 0
    assert result["quality_ok"] is True
    assert result["adapter_disabled"] is False
    assert result["metrics"]["num_tokens"] == 20
    gen_cfg = fake_model.last_kwargs["generation_config"]
    assert gen_cfg.repetition_penalty == 1.0
    assert gen_cfg.do_sample is False


def test_run_diagnostic_disable_adapter_enters_context_manager(
    monkeypatch, greedy_module
):
    clean_ids = list(range(100, 120))
    events = []

    class AdapterModel:
        device = "cpu"

        def __init__(self):
            self.adapter_disabled = False
            self.disabled_during_generate = None

        def to(self, device, dtype=None):
            return self

        def eval(self):
            return self

        @contextmanager
        def disable_adapter(self):
            events.append("enter")
            previous = self.adapter_disabled
            self.adapter_disabled = True
            try:
                yield
            finally:
                self.adapter_disabled = previous
                events.append("exit")

        def generate(self, **kwargs):
            events.append("generate")
            self.disabled_during_generate = self.adapter_disabled
            self.last_kwargs = kwargs
            seq = [1] + list(clean_ids)
            return SimpleNamespace(sequences=torch.tensor([seq]))

    (result, status), fake_model = _run_fake(
        monkeypatch,
        greedy_module,
        clean_ids,
        extra_args=("--disable-adapter",),
        model_cls=AdapterModel,
    )
    assert status == 0
    assert result["adapter_disabled"] is True
    assert fake_model.disabled_during_generate is True
    assert fake_model.adapter_disabled is False
    assert events == ["enter", "generate", "exit"]


def test_run_diagnostic_disable_adapter_requires_method(monkeypatch, greedy_module):
    clean_ids = list(range(100, 120))
    (result, status), _ = _run_fake(
        monkeypatch,
        greedy_module,
        clean_ids,
        extra_args=("--disable-adapter",),
    )
    assert status == 1
    assert result["adapter_disabled"] is False
    assert "disable_adapter()" in result["error"]


def test_run_diagnostic_disable_adapter_requires_context_manager(
    monkeypatch, greedy_module
):
    clean_ids = list(range(100, 120))

    class NonContextManagerModel:
        device = "cpu"

        def __init__(self):
            self.generate_called = False

        def to(self, device, dtype=None):
            return self

        def eval(self):
            return self

        def disable_adapter(self):
            return object()

        def generate(self, **kwargs):
            self.generate_called = True
            raise AssertionError("generate must not run")

    (result, status), fake_model = _run_fake(
        monkeypatch,
        greedy_module,
        clean_ids,
        extra_args=("--disable-adapter",),
        model_cls=NonContextManagerModel,
    )
    assert status == 1
    assert result["adapter_disabled"] is False
    assert "context manager" in result["error"]
    assert fake_model.generate_called is False
