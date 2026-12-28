"""Tests for plugin-side LoRA merge validation and embedding merge."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from axolotl_npu import merge as npu_merge


def _write_base(tmp_path: Path, *, tie: bool = True) -> Path:
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "tie_word_embeddings": tie,
                "vocab_size": 16,
                "hidden_size": 8,
            }
        ),
        encoding="utf-8",
    )
    from safetensors.torch import save_file

    save_file(
        {
            "model.embed_tokens.weight": torch.zeros((16, 8), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                (8, 8), dtype=torch.bfloat16
            ),
        },
        str(base / "model.safetensors"),
    )
    return base


def _write_adapter(
    tmp_path: Path,
    *,
    tensors: dict[str, torch.Tensor],
    config: dict | None = None,
    name: str = "adapter",
) -> Path:
    adapter = tmp_path / name
    adapter.mkdir()
    payload = {
        "peft_type": "LORA",
        "r": 2,
        "lora_alpha": 4,
        "target_modules": ["q_proj"],
        "ensure_weight_tying": False,
    }
    if config:
        payload.update(config)
    (adapter / "adapter_config.json").write_text(json.dumps(payload), encoding="utf-8")
    from safetensors.torch import save_file

    save_file(tensors, str(adapter / "adapter_model.safetensors"))
    return adapter


def _write_model_dir(
    model_dir: Path, tensors: dict[str, torch.Tensor], *, tie: bool = False
) -> Path:
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "tie_word_embeddings": tie,
                "vocab_size": 16,
                "hidden_size": 8,
            }
        ),
        encoding="utf-8",
    )
    from safetensors.torch import save_file

    save_file(tensors, str(model_dir / "model.safetensors"))
    return model_dir


def _load_parity_module():
    import importlib.util

    script_path = (
        Path(__file__).resolve().parents[3]
        / "packages"
        / "axolotl-npu"
        / "scripts"
        / "check_merge_parity.py"
    )
    spec = importlib.util.spec_from_file_location("check_merge_parity", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_validate_merge_adapter_accepts_linear_and_tied_embedding(tmp_path):
    base = _write_base(tmp_path, tie=True)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
            "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(
                (2, 16)
            ),
            "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros((8, 2)),
        },
        config={
            "ensure_weight_tying": True,
            "target_modules": ["q_proj", "embed_tokens"],
        },
    )
    npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_accepts_peft_base_layer_snapshots(tmp_path):
    base = _write_base(tmp_path, tie=True)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
            "base_model.model.model.embed_tokens.base_layer.weight": torch.zeros(
                (16, 8), dtype=torch.bfloat16
            ),
            "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(
                (2, 16)
            ),
            "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros((8, 2)),
            "base_model.model.lm_head.base_layer.weight": torch.zeros(
                (16, 8), dtype=torch.bfloat16
            ),
            "base_model.model.lm_head.lora_A.weight": torch.zeros((2, 8)),
            "base_model.model.lm_head.lora_B.weight": torch.zeros((16, 2)),
        },
        config={
            "ensure_weight_tying": True,
            "target_modules": ["q_proj", "embed_tokens", "lm_head"],
        },
    )
    npu_merge.validate_merge_adapter(base, adapter)


def _write_bin_base(tmp_path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    base = tmp_path / "bin_base"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "tie_word_embeddings": False,
                "vocab_size": 16,
                "hidden_size": 8,
            }
        ),
        encoding="utf-8",
    )
    torch.save(tensors, base / "pytorch_model.bin")
    return base


def test_validate_merge_adapter_accepts_single_file_bin_base(tmp_path):
    base = _write_bin_base(
        tmp_path,
        {
            "model.embed_tokens.weight": torch.zeros((16, 8), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                (8, 8), dtype=torch.bfloat16
            ),
        },
    )
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
        },
        config={"target_modules": ["q_proj"]},
    )
    npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_unknown_target_with_bin_base(tmp_path):
    base = _write_bin_base(
        tmp_path,
        {
            "model.embed_tokens.weight": torch.zeros((16, 8), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                (8, 8), dtype=torch.bfloat16
            ),
        },
    )
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.missing_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.missing_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
        },
        config={"target_modules": ["missing_proj"]},
    )
    with pytest.raises(ValueError, match="missing_proj"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_unknown_base_layer_snapshot(tmp_path):
    base = _write_base(tmp_path, tie=True)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.missing.base_layer.weight": torch.zeros(
                (16, 8), dtype=torch.bfloat16
            ),
        },
    )
    with pytest.raises(ValueError, match="base_layer snapshot"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_untied_lm_head_base_layer_snapshot(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.lm_head.base_layer.weight": torch.zeros(
                (16, 8), dtype=torch.bfloat16
            ),
        },
    )
    with pytest.raises(ValueError, match="base_layer snapshot"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_tied_embedding_without_weight_tying(tmp_path):
    base = _write_base(tmp_path, tie=True)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(
                (2, 16)
            ),
            "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros((8, 2)),
        },
        config={"ensure_weight_tying": False},
    )
    with pytest.raises(NotImplementedError, match="peft_ensure_weight_tying"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_unmatched_lora_target(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.missing_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.missing_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
        },
    )
    with pytest.raises(ValueError, match="silently drop"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_incomplete_embedding_pair(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(
                (2, 16)
            ),
        },
    )
    with pytest.raises(ValueError, match="without lora_embedding_B"):
        npu_merge.validate_merge_adapter(base, adapter)


@pytest.mark.parametrize(
    ("bad_key", "exc_type", "match"),
    [
        (
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight",
            NotImplementedError,
            r"lora_A\.default\.weight",
        ),
        (
            "base_model.model.model.layers.0._checkpoint_wrapped_module."
            "q_proj.lora_A.weight",
            NotImplementedError,
            "_checkpoint_wrapped_module",
        ),
        (
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.bias",
            NotImplementedError,
            r"lora_B\.bias",
        ),
        (
            "base_model.model.model.layers.0.self_attn.q_proj.base_layer.lora_A.weight",
            NotImplementedError,
            "base_layer",
        ),
    ],
)
def test_validate_merge_adapter_rejects_unsupported_lora_key_forms(
    tmp_path, bad_key, exc_type, match
):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
            bad_key: torch.zeros((2, 2)),
        },
    )
    with pytest.raises(exc_type, match=match):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_incomplete_linear_pair(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
        },
    )
    with pytest.raises(ValueError, match="without lora_B"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_mismatched_linear_pair_modules(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
        },
    )
    with pytest.raises(ValueError, match="q_proj"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_mismatched_lora_pair_shapes(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (8, 4)
            ),
        },
    )
    with pytest.raises(ValueError, match="Invalid linear LoRA shapes"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_accepts_standard_peft_keys(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
            "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(
                (2, 16)
            ),
            "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros((8, 2)),
            "base_model.model.model.layers.0.self_attn.q_proj."
            "modules_to_save.default.weight": torch.zeros((8, 8)),
            "base_model.model.model.embed_tokens.weight": torch.zeros((16, 8)),
        },
    )
    npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_accepts_trainable_tokens_delta(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.embed_tokens.token_adapter."
            "trainable_tokens_delta": torch.zeros((2, 8)),
        },
        config={"trainable_token_indices": [0, 1]},
    )
    npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_malformed_trainable_tokens_key(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.embed_tokens.trainable_tokens_delta": torch.zeros(
                (2, 8)
            ),
        },
    )
    with pytest.raises(ValueError, match="trainable_tokens_delta"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_accepts_linear_dora_magnitude(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj."
            "lora_magnitude_vector": torch.ones((8,)),
        },
        config={"use_dora": True},
    )
    npu_merge.validate_merge_adapter(base, adapter)


def test_validate_merge_adapter_rejects_dora_magnitude_without_use_dora(tmp_path):
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj."
            "lora_magnitude_vector": torch.ones((8,)),
        },
        config={"use_dora": False},
    )
    with pytest.raises(ValueError, match="lora_magnitude_vector"):
        npu_merge.validate_merge_adapter(base, adapter)


def test_embedding_lora_keys_uses_regex_weight_renamings():
    lora_a = torch.zeros((2, 16))
    lora_b = torch.zeros((8, 2))
    single_state = {
        "base_model.model.new.layers.0.embed_tokens.lora_embedding_A": lora_a,
        "base_model.model.new.layers.0.embed_tokens.lora_embedding_B": lora_b,
    }
    found = npu_merge._embedding_lora_keys(
        single_state,
        "old.layers.0.embed_tokens.weight",
        {r"^old\.": "new."},
    )
    assert found is not None
    assert found[0] == "new.layers.0.embed_tokens"

    composed_state = {
        "base_model.model.model.language_model.embed_tokens.lora_embedding_A": lora_a,
        "base_model.model.model.language_model.embed_tokens.lora_embedding_B": lora_b,
    }
    renamings = {
        r"^language_model": "model.language_model",
        r"^model\.language_model\.model": "model.language_model",
    }
    found = npu_merge._embedding_lora_keys(
        composed_state,
        "language_model.model.embed_tokens.weight",
        renamings,
    )
    assert found is not None
    assert found[0] == "model.language_model.embed_tokens"

    dotted_state = {
        "base_model.model.model.layers.0.q_proj.lora_embedding_A": lora_a,
        "base_model.model.model.layers.0.q_proj.lora_embedding_B": lora_b,
    }
    found = npu_merge._embedding_lora_keys(
        dotted_state,
        "model.layers.0.wq.weight",
        {r"\.wq\.": ".q_proj."},
    )
    assert found is not None
    assert found[0] == "model.layers.0.q_proj"

    merged, did_merge = npu_merge.merge_embedding_tensor(
        torch.zeros((16, 8)),
        "language_model.model.embed_tokens.weight",
        composed_state,
        {"r": 2, "lora_alpha": 4},
        "cpu",
        weight_renamings=renamings,
    )
    assert did_merge is True
    torch.testing.assert_close(merged, torch.zeros((16, 8)))


def test_validate_merge_adapter_accepts_renamed_embedding_base(tmp_path):
    base = tmp_path / "renamed_base"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "tie_word_embeddings": False}),
        encoding="utf-8",
    )
    from safetensors.torch import save_file

    save_file(
        {
            "language_model.model.embed_tokens.weight": torch.zeros(
                (16, 8), dtype=torch.bfloat16
            ),
        },
        str(base / "model.safetensors"),
    )
    renamings = {
        r"^language_model": "model.language_model",
        r"^model\.language_model\.model": "model.language_model",
    }
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.language_model.embed_tokens.lora_embedding_A": (
                torch.zeros((2, 16))
            ),
            "base_model.model.model.language_model.embed_tokens.lora_embedding_B": (
                torch.zeros((8, 2))
            ),
        },
    )
    npu_merge.validate_merge_adapter(base, adapter, weight_renamings=renamings)


def test_merge_embedding_tensor_matches_peft_delta_formula():
    base = torch.randn(16, 8, dtype=torch.float32)
    lora_a = torch.randn(2, 16, dtype=torch.float32)
    lora_b = torch.randn(8, 2, dtype=torch.float32)
    lora_state = {
        "base_model.model.model.embed_tokens.lora_embedding_A": lora_a,
        "base_model.model.model.embed_tokens.lora_embedding_B": lora_b,
    }
    config = {"r": 2, "lora_alpha": 4, "use_rslora": False, "use_dora": False}
    result = npu_merge.merge_embedding_tensor(
        base,
        "model.embed_tokens.weight",
        lora_state,
        config,
        "cpu",
    )
    assert result is not None
    merged, did_merge = result
    assert did_merge is True
    expected = base + (lora_b @ lora_a).T * (4 / 2)
    torch.testing.assert_close(merged, expected)

    assert (
        npu_merge.merge_embedding_tensor(
            base,
            "model.layers.0.self_attn.q_proj.weight",
            lora_state,
            config,
            "cpu",
        )
        is None
    )


def test_merge_embedding_tensor_supports_rslora():
    base = torch.zeros(16, 8)
    lora_a = torch.ones(4, 16)
    lora_b = torch.ones(8, 4)
    lora_state = {
        "base_model.model.model.embed_tokens.lora_embedding_A": lora_a,
        "base_model.model.model.embed_tokens.lora_embedding_B": lora_b,
    }
    merged, _ = npu_merge.merge_embedding_tensor(
        base,
        "model.embed_tokens.weight",
        lora_state,
        {"r": 4, "lora_alpha": 8, "use_rslora": True},
        "cpu",
    )
    expected = (lora_b @ lora_a).T * (8 / 2)
    torch.testing.assert_close(merged, expected)


def test_merge_embedding_tensor_rejects_dora_and_bad_shape():
    lora_state = {
        "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(2, 16),
        "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros(8, 2),
    }
    with pytest.raises(NotImplementedError, match="use_dora"):
        npu_merge.merge_embedding_tensor(
            torch.zeros(16, 8),
            "model.embed_tokens.weight",
            lora_state,
            {"r": 2, "lora_alpha": 4, "use_dora": True},
            "cpu",
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        npu_merge.merge_embedding_tensor(
            torch.zeros(12, 8),
            "model.embed_tokens.weight",
            lora_state,
            {"r": 2, "lora_alpha": 4},
            "cpu",
        )


def test_merge_wrappers_delegate_when_inactive(monkeypatch):
    calls = []

    def original_merge_tensor(*args, **kwargs):
        calls.append(("tensor", args, kwargs))
        return "orig", False

    def original_efficient(*args, **kwargs):
        calls.append(("efficient", args, kwargs))
        return "efficient-orig"

    wrapped_tensor = npu_merge.wrap_merge_tensor_with_lora(
        original_merge_tensor, lambda: False
    )
    assert wrapped_tensor("t", "k", {}, 1.0, {}, "cpu") == ("orig", False)
    assert calls[-1][0] == "tensor"

    wrapped_efficient = npu_merge.wrap_merge_lora_sharded_efficient(
        original_efficient, lambda: False
    )
    assert wrapped_efficient("base", "adapter", "out") == "efficient-orig"
    assert calls[-1][0] == "efficient"


def test_merge_wrapper_renames_single_bin_merged_output(monkeypatch, tmp_path):
    monkeypatch.setattr(
        npu_merge,
        "validate_merge_adapter",
        lambda *args, **kwargs: None,
    )
    output = tmp_path / "out"
    output.mkdir()
    (output / "pytorch_model.safetensors").write_bytes(b"merged")

    def original_efficient(*args, **kwargs):
        return "ok"

    wrapped_efficient = npu_merge.wrap_merge_lora_sharded_efficient(
        original_efficient, lambda: True
    )
    assert wrapped_efficient(tmp_path / "base", tmp_path / "adapter", output) == "ok"
    assert (output / "model.safetensors").read_bytes() == b"merged"
    assert not (output / "pytorch_model.safetensors").exists()


def test_merge_wrappers_active_use_embedding_merge_and_validate(monkeypatch, tmp_path):
    base = _write_base(tmp_path, tie=True)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(
                (2, 16)
            ),
            "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros((8, 2)),
        },
        config={"ensure_weight_tying": True},
    )
    monkeypatch.setattr(
        npu_merge,
        "validate_merge_adapter",
        lambda *args, **kwargs: None,
    )
    seen = []

    def original_efficient(*args, **kwargs):
        seen.append("called")
        return "ok"

    wrapped_efficient = npu_merge.wrap_merge_lora_sharded_efficient(
        original_efficient, lambda: True
    )
    assert wrapped_efficient(base, adapter, tmp_path / "out") == "ok"
    assert seen == ["called"]

    called = []

    def original_tensor(tensor, key, lora_state, scale, config, device, *a, **kw):
        called.append(key)
        return tensor, False

    wrapped_tensor = npu_merge.wrap_merge_tensor_with_lora(
        original_tensor, lambda: True
    )
    tensor = torch.zeros(16, 8)
    lora_state = {
        "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(2, 16),
        "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros(8, 2),
    }
    merged, did_merge = wrapped_tensor(
        tensor,
        "model.embed_tokens.weight",
        lora_state,
        1.0,
        {"r": 2, "lora_alpha": 4},
        "cpu",
    )
    assert did_merge is True
    assert called == []


def test_install_patches_installs_merge_patch(monkeypatch):
    from axolotl_npu import patches as npu_patches

    monkeypatch.setattr(npu_patches, "is_npu_active", lambda: True)
    monkeypatch.setattr(
        npu_patches.npu_device, "validate_device_family", lambda: "Ascend910B3"
    )
    import axolotl.cli.utils.lora_merge as lora_merge

    original_merge_tensor = lora_merge._merge_tensor_with_lora
    npu_patches.install_patches()
    try:
        assert getattr(
            lora_merge._merge_tensor_with_lora, "__axolotl_npu_wrapped__", False
        )
        assert "lora_merge._merge_tensor_with_lora" in npu_patches._ORIGINALS
    finally:
        assert npu_patches.uninstall_patches()
    assert lora_merge._merge_tensor_with_lora is original_merge_tensor


def test_upstream_helper_failures_log_warnings_and_fall_back(
    monkeypatch, caplog, tmp_path
):
    import axolotl.cli.utils.lora_merge as lora_merge

    def _boom(*args, **kwargs):
        raise RuntimeError("upstream helper failed")

    monkeypatch.setattr(lora_merge, "_renamed_key_candidates", _boom)
    monkeypatch.setattr(lora_merge, "_get_conversion_info", _boom)
    monkeypatch.setattr(lora_merge, "_resolve_lora_alpha_for_key", _boom)

    with caplog.at_level("WARNING", logger="axolotl_npu.merge"):
        candidates = npu_merge._renamed_key_candidates(
            "old.layers.0.q_proj", {r"^old\.": "new."}
        )
        assert candidates == ["new.layers.0.q_proj"]
        assert npu_merge._conversion_weight_renamings(tmp_path) == {}
        scale = npu_merge.embedding_lora_scale(
            "model.embed_tokens.weight", 2, {"r": 2, "lora_alpha": 4}
        )
        assert scale == 2.0

    assert "_renamed_key_candidates" in caplog.text
    assert "_get_conversion_info" in caplog.text
    assert "_resolve_lora_alpha_for_key" in caplog.text


def test_merge_parity_script_metrics_and_no_embedding(monkeypatch, tmp_path):
    module = _load_parity_module()

    a = torch.zeros((1, 4, 8))
    b = a.clone()
    b[0, 0, 0] = 0.01
    metrics = module.parity_metrics(a, b)
    assert metrics["top1_agreement"] == 1.0
    assert metrics["max_abs_diff"] == pytest.approx(0.01)
    assert metrics["mean_abs_diff"] == pytest.approx(0.01 / 32)

    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 8)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (8, 2)
            ),
        },
    )
    merged = _write_model_dir(
        tmp_path / "merged",
        {
            "model.embed_tokens.weight": torch.zeros((16, 8), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                (8, 8), dtype=torch.bfloat16
            ),
        },
    )
    out = module.embedding_weight_metrics(base, adapter, merged)
    assert out["embedding_lora_modules"] == []
    assert out["embedding_lora_expected"] is False
    assert out["embedding_weight_applied"] is None
    assert out["embedding_weight_max_abs_diff"] == 0.0


def test_merge_parity_reports_embedding_not_applied_when_merged_equals_base(tmp_path):
    module = _load_parity_module()
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.embed_tokens.lora_embedding_A": torch.ones((2, 16)),
            "base_model.model.model.embed_tokens.lora_embedding_B": torch.ones((8, 2)),
        },
    )
    merged = _write_model_dir(
        tmp_path / "merged",
        {
            "model.embed_tokens.weight": torch.zeros((16, 8), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                (8, 8), dtype=torch.bfloat16
            ),
        },
    )
    out = module.embedding_weight_metrics(base, adapter, merged)
    assert out["embedding_lora_expected"] is True
    assert out["embedding_lora_modules"] == ["base_model.model.model.embed_tokens"]
    assert out["embedding_weight_applied"] is False
    assert out["embedding_weight_max_abs_diff"] > 0.0


def test_merge_parity_accepts_zero_delta_embedding_when_merged_equals_base(tmp_path):
    module = _load_parity_module()
    base = _write_base(tmp_path, tie=False)
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(
                (2, 16)
            ),
            "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros((8, 2)),
        },
    )
    merged = _write_model_dir(
        tmp_path / "merged",
        {
            "model.embed_tokens.weight": torch.zeros((16, 8), dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                (8, 8), dtype=torch.bfloat16
            ),
        },
    )
    out = module.embedding_weight_metrics(base, adapter, merged)
    assert out["embedding_lora_expected"] is True
    assert out["embedding_weight_applied"] is True
    assert out["embedding_weight_max_abs_diff"] == 0.0


def test_merge_parity_honors_rslora_and_alpha_pattern(tmp_path):
    module = _load_parity_module()
    base = _write_base(tmp_path, tie=False)
    generator_a = torch.Generator().manual_seed(0)
    generator_b = torch.Generator().manual_seed(1)
    lora_a = torch.randn((2, 16), generator=generator_a)
    lora_b = torch.randn((8, 2), generator=generator_b)
    alpha_pattern = {"embed_tokens": 32}
    adapter = _write_adapter(
        tmp_path,
        tensors={
            "base_model.model.model.embed_tokens.lora_embedding_A": lora_a,
            "base_model.model.model.embed_tokens.lora_embedding_B": lora_b,
        },
        config={
            "r": 2,
            "lora_alpha": 4,
            "use_rslora": True,
            "alpha_pattern": alpha_pattern,
        },
    )
    expected_delta = ((lora_b @ lora_a).T * (32 / math.sqrt(2))).contiguous()
    merged = _write_model_dir(
        tmp_path / "merged",
        {
            "model.embed_tokens.weight": expected_delta,
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                (8, 8), dtype=torch.float32
            ),
        },
    )
    out = module.embedding_weight_metrics(base, adapter, merged)
    assert out["embedding_lora_expected"] is True
    assert out["embedding_weight_applied"] is True
    assert out["embedding_weight_max_abs_diff"] == pytest.approx(0.0)
