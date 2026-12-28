"""Validate the NPU example configs, fixtures, and plugin gate on CPU."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from axolotl_npu import device as npu_device, patches as npu_patches
from axolotl_npu.config import validate_npu_config

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_DIR = REPO_ROOT / "examples" / "npu"
DATA_DIR = EXAMPLES_DIR / "data"
EXPECTED_EXAMPLES = {
    "qwen2-lora-sft.yaml",
    "smollm2-lora-sft.yaml",
    "qwen2-dpo.yaml",
    "qwen2-ddp.yaml",
    "qwen2-inference.yaml",
    "llama2-7b-lora-sft.yaml",
    "llama3-2-1b-lora-sft.yaml",
    "llama3-1-8b-lora-sft.yaml",
    "llama3-2-1b-inference.yaml",
}
EXPECTED_FIXTURES = {"sft_tiny.jsonl", "dpo_tiny.jsonl"}


def _activate_npu(monkeypatch) -> None:
    import axolotl.utils.schemas.validation as validation_mod

    monkeypatch.setattr(npu_device, "is_npu_active", lambda: True)
    monkeypatch.setattr(npu_device, "validate_device_family", lambda: "Ascend910B3")
    monkeypatch.setattr(
        npu_device,
        "npu_capabilities",
        lambda: (
            {
                "bf16": True,
                "fp8": False,
                "tf32": False,
                "n_gpu": 1,
                "compute_capability": None,
            },
            {"torch_version": "2.14.0"},
        ),
    )
    monkeypatch.setattr(validation_mod, "is_torch_npu_available", lambda: True)
    monkeypatch.setattr(validation_mod, "_is_validated_ascend_npu", lambda: True)


def _isolate_load_cfg(monkeypatch) -> None:
    import axolotl.cli.config as cli_config

    for name in (
        "preload_forkserver_modules",
        "prepare_debug_log",
        "normalize_config",
        "normalize_cfg_datasets",
        "prepare_optim_env",
        "setup_wandb_env_vars",
        "setup_mlflow_env_vars",
        "setup_comet_env_vars",
        "setup_trackio_env_vars",
    ):
        monkeypatch.setattr(cli_config, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli_config.TELEMETRY_MANAGER, "send_event", lambda *args, **kwargs: None
    )


@pytest.fixture
def npu_plugin_discoverable(monkeypatch):
    """Ensure the NpuPlugin schema mixin is discoverable in minimal test envs."""
    import axolotl.integrations.base as base

    original = base.get_builtin_plugins
    plugin_name = "axolotl_npu.plugin.NpuPlugin"

    def _get_builtin_plugins():
        names = tuple(original())
        if plugin_name not in names:
            names = (*names, plugin_name)
        return names

    monkeypatch.setattr(base, "get_builtin_plugins", _get_builtin_plugins)
    return plugin_name


def _write_dummy_config(tmp_path: Path) -> Path:
    path = tmp_path / "minimal.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "base_model": "Qwen/Qwen2.5-0.5B",
                "datasets": [
                    {"path": "examples/npu/data/sft_tiny.jsonl", "type": "alpaca"}
                ],
                "sequence_len": 128,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "learning_rate": 1.0e-4,
                "output_dir": "./outputs/test-examples-dummy",
                "bf16": "auto",
                "tf32": False,
                "attn_implementation": "sdpa",
                "dataloader_pin_memory": False,
                "adapter": "lora",
                "lora_r": 16,
                "lora_alpha": 32,
                "lora_target_modules": ["q_proj"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _raw_example(name: str) -> dict:
    return yaml.safe_load((EXAMPLES_DIR / name).read_text(encoding="utf-8"))


def test_example_file_set_matches_validated_scope():
    names = {path.name for path in EXAMPLES_DIR.glob("*.yaml")}
    assert names == EXPECTED_EXAMPLES
    assert (EXAMPLES_DIR / "smollm2-lora-sft.yaml").is_file()
    for llama_name in (
        "llama2-7b-lora-sft.yaml",
        "llama3-2-1b-lora-sft.yaml",
        "llama3-1-8b-lora-sft.yaml",
        "llama3-2-1b-inference.yaml",
    ):
        assert (EXAMPLES_DIR / llama_name).is_file()

    fixture_names = {path.name for path in DATA_DIR.glob("*.jsonl")}
    assert fixture_names == EXPECTED_FIXTURES
    for name in EXPECTED_FIXTURES:
        assert (DATA_DIR / name).stat().st_size > 0


def test_example_fixtures_are_valid_jsonl():
    for name in ("sft_tiny.jsonl", "dpo_tiny.jsonl"):
        lines = [
            line
            for line in (DATA_DIR / name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert lines
        rows = [json.loads(line) for line in lines]
        assert all(isinstance(row, dict) for row in rows)
    sft_rows = [
        json.loads(line)
        for line in (DATA_DIR / "sft_tiny.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert {"instruction", "input", "output"} <= set(sft_rows[0])
    dpo_rows = [
        json.loads(line)
        for line in (DATA_DIR / "dpo_tiny.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert {"messages", "chosen", "rejected"} <= set(dpo_rows[0])


def test_examples_do_not_reference_private_paths_or_editable_default_install():
    for path in sorted(EXAMPLES_DIR.glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        assert "pip install --no-deps -e packages/axolotl-npu" not in text
        assert "pip install -e packages/axolotl-npu" not in text
        assert "/home/" not in text
        assert "install_npu.sh" in text
        assert "requirements/WHEELS.md" in text
        assert "docs/npu.qmd" in text
        assert "Standard uv install" in text
        assert "air-gapped" in text
        assert "--no-index" not in text


def _markdown_section(text: str, heading_prefix: str) -> str:
    lines = text.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.startswith(heading_prefix)),
        None,
    )
    assert start is not None, f"section {heading_prefix!r} not found"
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("### "):
            end = i
            break
    return "\n".join(lines[start:end])


def test_standard_uv_install_is_online_and_offline_helper_is_separate():
    for relpath in ("docs/npu.qmd", "packages/axolotl-npu/README.md"):
        text = (REPO_ROOT / relpath).read_text(encoding="utf-8")
        standard = _markdown_section(text, "### Standard uv install")
        assert "uv pip install" in standard
        assert "--index-strategy unsafe-best-match" in standard
        assert "--no-index" not in standard
        assert "--find-links" not in standard
        assert "uv build --wheel --out-dir dist ." in standard
        assert "uv build --wheel --out-dir dist packages/axolotl-npu" in standard
        assert "-c packages/axolotl-npu/requirements/constraints-npu.txt" in standard
        assert "https://download.pytorch.org/whl/cpu" in standard
        assert "https://pypi.org/simple" in standard
        assert "torch_npu-2.14.0" in standard
        assert "triton_ascend-3.2.1" in standard

        offline = _markdown_section(text, "### Offline wheelhouse helper (alternative)")
        assert "--no-index --find-links" in offline
        assert "air-gapped" in offline
        assert "1 GB" in offline


def test_docs_and_examples_do_not_leak_internal_paths_rounds_or_commits():
    paths = [
        REPO_ROOT / "docs" / "npu.qmd",
        REPO_ROOT / "packages" / "axolotl-npu" / "README.md",
        REPO_ROOT / "packages" / "axolotl-npu" / "requirements" / "WHEELS.md",
        REPO_ROOT / "packages" / "axolotl-npu" / "VALIDATION.md",
        *sorted(EXAMPLES_DIR.glob("*.yaml")),
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        assert "/home/" not in text, f"{rel} leaks an absolute /home/ path"
        assert not re.search(r"\bv\d+\b", text), f"{rel} leaks an internal round marker"
        assert not re.search(
            r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{9,40}\b", text
        ), f"{rel} leaks an internal commit-like hash"


def test_docs_record_auth_merge_parity_and_gate_caveats():
    docs = (REPO_ROOT / "docs" / "npu.qmd").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "packages" / "axolotl-npu" / "README.md").read_text(
        encoding="utf-8"
    )
    validation = (REPO_ROOT / "packages" / "axolotl-npu" / "VALIDATION.md").read_text(
        encoding="utf-8"
    )
    llama_example = (EXAMPLES_DIR / "llama3-1-8b-lora-sft.yaml").read_text(
        encoding="utf-8"
    )

    for text in (docs, readme):
        assert "HF_TOKEN" in text
        assert "Llama-3.1-8B-Instruct" in text
    assert "meta-llama/Llama-3.1-8B-Instruct" in llama_example
    assert "HF_TOKEN" in llama_example
    for text in (docs, readme, validation):
        assert "default thresholds" in text
        assert "calibrated" in text
        assert "tokens/s" in text
    for text in (docs, readme):
        assert "CPU-side `axolotl preprocess`" in text
        assert "AXOLOTL_NPU_DISABLE=1" in text
    assert not re.search(r"\bB4\b|\bN[1-8]\b", validation)


@pytest.mark.parametrize("name", sorted(EXPECTED_EXAMPLES))
def test_example_yaml_passes_schema_load_cfg_and_plugin_gate(
    name, monkeypatch, npu_plugin_discoverable
):
    _activate_npu(monkeypatch)
    _isolate_load_cfg(monkeypatch)

    path = EXAMPLES_DIR / name
    raw = _raw_example(name)
    validate_npu_config(dict(raw))

    assert raw["bf16"] == "auto"
    assert raw["tf32"] is False
    assert raw["attn_implementation"] == "sdpa"
    assert raw["dataloader_pin_memory"] is False
    assert raw["datasets"]
    for dataset in raw["datasets"]:
        dataset_path = dataset["path"]
        assert isinstance(dataset_path, str)
        assert not Path(dataset_path).is_absolute()
        assert (REPO_ROOT / dataset_path).is_file()

    from axolotl.cli.config import load_cfg

    cfg = load_cfg(str(path))
    assert cfg.base_model == raw["base_model"]
    assert cfg.sequence_len == raw["sequence_len"]
    assert cfg.output_dir == raw["output_dir"]
    assert cfg.bf16 == "auto"
    assert cfg.tf32 is False
    assert cfg.attn_implementation == "sdpa"
    assert cfg.dataloader_pin_memory is False
    if raw.get("inference") is True:
        assert cfg.inference is True
    else:
        assert cfg.inference is False


def test_qwen2_lora_sft_example_aligns_with_qwen2_lora_sft_contract():
    raw = _raw_example("qwen2-lora-sft.yaml")
    assert raw["base_model"] == "Qwen/Qwen2.5-0.5B"
    assert raw["sequence_len"] == 512
    assert raw["pad_to_sequence_len"] is True
    assert "embed_tokens" in raw["lora_target_modules"]
    assert raw["lora_embedding_kernel"] is True
    assert raw["peft_ensure_weight_tying"] is True
    assert raw["lora_mlp_kernel"] is False
    assert raw["lora_qkv_kernel"] is False
    assert raw["lora_o_kernel"] is False
    assert raw["max_steps"] == 30
    assert raw["activation_checkpointing"] is True
    assert raw["micro_batch_size"] == 2
    assert raw["gradient_accumulation_steps"] == 2
    assert raw["learning_rate"] == 1.0e-4
    assert raw["datasets"] == [
        {"path": "examples/npu/data/sft_tiny.jsonl", "type": "alpaca"}
    ]
    assert raw["output_dir"] == "./outputs/npu-qwen2-lora-sft"


def test_smollm2_lora_sft_example_aligns_with_smollm2_lora_sft_contract():
    raw = _raw_example("smollm2-lora-sft.yaml")
    assert raw["base_model"] == "HuggingFaceTB/SmolLM2-135M"
    assert raw["sequence_len"] == 512
    assert raw["activation_checkpointing"] is True
    assert raw["max_steps"] == 30
    assert raw["learning_rate"] == 1.0e-3
    assert raw["lora_r"] == 8
    assert raw["lora_alpha"] == 16
    assert raw["lora_target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert raw["datasets"] == [
        {"path": "examples/npu/data/sft_tiny.jsonl", "type": "alpaca"}
    ]
    assert raw["output_dir"] == "./outputs/npu-smollm2-lora-sft"


def test_qwen2_dpo_example_aligns_with_qwen2_dpo_contract():
    raw = _raw_example("qwen2-dpo.yaml")
    assert raw["base_model"] == "Qwen/Qwen2.5-0.5B"
    assert raw["chat_template"] == "tokenizer_default"
    assert raw["rl"] == "dpo"
    assert "embed_tokens" in raw["lora_target_modules"]
    assert raw["lora_embedding_kernel"] is True
    assert "peft_ensure_weight_tying" not in raw
    assert raw["lora_mlp_kernel"] is False
    assert raw["lora_qkv_kernel"] is False
    assert raw["lora_o_kernel"] is False
    assert raw["sequence_len"] == 512
    assert raw["max_steps"] == 20
    assert raw["gradient_accumulation_steps"] == 2
    assert raw["precompute_ref_log_probs"] is False
    dataset = raw["datasets"][0]
    assert dataset["path"] == "examples/npu/data/dpo_tiny.jsonl"
    assert dataset["type"] == "chat_template.default"
    assert dataset["field_messages"] == "messages"
    assert dataset["field_chosen"] == "chosen"
    assert dataset["field_rejected"] == "rejected"
    assert raw["output_dir"] == "./outputs/npu-qwen2-dpo"


def test_qwen2_ddp_example_aligns_with_qwen2_ddp_contract():
    raw = _raw_example("qwen2-ddp.yaml")
    assert raw["base_model"] == "Qwen/Qwen2.5-0.5B"
    assert raw["ddp"] is True
    assert raw["ddp_timeout"] == 900
    assert raw["ddp_find_unused_parameters"] is False
    assert raw["max_steps"] == 20
    assert raw["sequence_len"] == 512
    assert raw["datasets"] == [
        {"path": "examples/npu/data/sft_tiny.jsonl", "type": "alpaca"}
    ]
    assert "dp_shard_size" not in raw
    assert "dp_replicate_size" not in raw
    assert "fsdp" not in raw
    assert "fsdp_config" not in raw
    assert raw["output_dir"] == "./outputs/npu-qwen2-ddp"


LLAMA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _assert_llama_lora_sft_common(raw: dict, *, max_steps: int, learning_rate: float):
    assert raw["adapter"] == "lora"
    assert raw["lora_r"] == 8
    assert raw["lora_alpha"] == 16
    assert raw["lora_dropout"] == 0.0
    assert raw["lora_target_modules"] == LLAMA_TARGET_MODULES
    assert raw["lora_mlp_kernel"] is False
    assert raw["lora_qkv_kernel"] is False
    assert raw["lora_o_kernel"] is False
    assert raw["datasets"] == [
        {"path": "examples/npu/data/sft_tiny.jsonl", "type": "alpaca"}
    ]
    assert raw["sequence_len"] == 512
    assert raw["sample_packing"] is False
    assert raw["pad_to_sequence_len"] is False
    assert raw["micro_batch_size"] == 1
    assert raw["gradient_accumulation_steps"] == 2
    assert raw["num_epochs"] == 1
    assert raw["max_steps"] == max_steps
    assert raw["learning_rate"] == learning_rate
    assert raw["optimizer"] == "adamw_torch_fused"
    assert raw["bf16"] == "auto"
    assert raw["tf32"] is False
    assert raw["attn_implementation"] == "sdpa"
    assert raw["dataloader_pin_memory"] is False
    assert raw["report_to"] == "none"
    assert raw["activation_checkpointing"] is False
    assert "dataset_prepared_path" not in raw


def test_llama2_7b_lora_sft_example_aligns_with_llama2_7b_contract():
    raw = _raw_example("llama2-7b-lora-sft.yaml")
    assert raw["base_model"] == "meta-llama/Llama-2-7b-hf"
    assert raw["warmup_steps"] == 1
    assert raw["output_dir"] == "./outputs/npu-llama2-7b-lora-sft"
    _assert_llama_lora_sft_common(raw, max_steps=10, learning_rate=1.0e-4)


def test_llama3_2_1b_lora_sft_example_aligns_with_llama3_2_1b_contract():
    raw = _raw_example("llama3-2-1b-lora-sft.yaml")
    assert raw["base_model"] == "meta-llama/Llama-3.2-1B-Instruct"
    assert raw["warmup_steps"] == 1
    assert raw["output_dir"] == "./outputs/npu-llama3-2-1b-lora-sft"
    _assert_llama_lora_sft_common(raw, max_steps=20, learning_rate=2.0e-4)


def test_llama3_1_8b_lora_sft_example_aligns_with_llama3_1_8b_contract():
    raw = _raw_example("llama3-1-8b-lora-sft.yaml")
    assert raw["base_model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert raw["warmup_steps"] == 1
    assert raw["output_dir"] == "./outputs/npu-llama3-1-8b-lora-sft"
    _assert_llama_lora_sft_common(raw, max_steps=10, learning_rate=1.0e-4)


def test_llama3_2_1b_inference_example_matches_inference_scope():
    raw = _raw_example("llama3-2-1b-inference.yaml")
    assert raw["inference"] is True
    assert raw["base_model"] == "meta-llama/Llama-3.2-1B-Instruct"
    assert raw["output_dir"] == "./outputs/npu-llama3-2-1b-inference"
    assert raw["sequence_len"] == 512
    assert raw["max_new_tokens"] == 128
    assert raw["generation_max_new_tokens"] == 128
    assert raw["datasets"] == [
        {"path": "examples/npu/data/sft_tiny.jsonl", "type": "alpaca"}
    ]
    assert raw["micro_batch_size"] == 1
    assert raw["gradient_accumulation_steps"] == 1
    assert raw["learning_rate"] == 2.0e-4
    assert raw["bf16"] == "auto"
    assert raw["tf32"] is False
    assert raw["attn_implementation"] == "sdpa"
    assert raw["dataloader_pin_memory"] is False
    assert raw["report_to"] == "none"
    assert not any(key == "adapter" or key.startswith("lora_") for key in raw), (
        f"inference example must not define adapter/lora fields: {sorted(raw)}"
    )


def test_qwen2_inference_example_matches_inference_scope():
    raw = _raw_example("qwen2-inference.yaml")
    assert raw["inference"] is True
    assert raw["base_model"] == "Qwen/Qwen2.5-0.5B"
    assert raw["bf16"] == "auto"
    assert raw["tf32"] is False
    assert raw["attn_implementation"] == "sdpa"
    assert raw["dataloader_pin_memory"] is False
    assert raw["datasets"] == [
        {"path": "examples/npu/data/sft_tiny.jsonl", "type": "alpaca"}
    ]
    assert not any(key == "adapter" or key.startswith("lora_") for key in raw), (
        f"inference example must not define adapter/lora fields: {sorted(raw)}"
    )


def test_examples_load_cfg_gate_rejects_out_of_scope_override(
    tmp_path, monkeypatch, npu_plugin_discoverable
):
    """Sanity check that load_cfg runs the active NPU plugin gate on examples."""
    _activate_npu(monkeypatch)
    _isolate_load_cfg(monkeypatch)
    from axolotl.cli.config import load_cfg

    path = _write_dummy_config(tmp_path)
    load_cfg(str(path))
    npu_patches.uninstall_patches()

    with pytest.raises(NotImplementedError, match="sample_packing"):
        load_cfg(str(path), sample_packing=True)
