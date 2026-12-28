"""Tests for the Ascend NPU configuration gate."""

from __future__ import annotations

import pytest
from axolotl_npu.config import validate_npu_config

BASE_V_CONFIG = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "chat_template": "chatml",
    "adapter": "lora",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "v_proj"],
    "sequence_len": 2048,
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "num_epochs": 1,
    "max_steps": 10,
    "learning_rate": 1e-4,
    "weight_decay": 0.0,
    "lr_scheduler": "cosine",
    "warmup_steps": 5,
    "optimizer": "adamw_torch_fused",
    "bf16": True,
    "tf32": False,
    "attn_implementation": "sdpa",
    "sample_packing": False,
    "activation_checkpointing": True,
    "pad_to_sequence_len": True,
    "datasets": [{"path": "tatsu-lab/alpaca", "type": "alpaca"}],
    "val_set_size": 0.0,
    "output_dir": "./outputs/npu-smoke",
    "save_steps": 5,
    "save_strategy": "steps",
    "save_total_limit": 2,
    "logging_steps": 1,
    "report_to": "none",
    "seed": 42,
    "ddp": True,
    "ddp_timeout": 1800,
    "ddp_find_unused_parameters": False,
    "rl": "dpo",
    "precompute_ref_log_probs": False,
}


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"optimizer": None},
        {"optimizer": "adamw_torch"},
        {"optimizer": "adamw_torch_fused"},
        {"optimizer": "adamw_torch_npu_fused"},
        {"attn_implementation": None},
        {"attn_implementation": "eager"},
        {"attn_implementation": "sdpa"},
        {"tf32": False},
        {"tf32": None},
        {"tf32": "false"},
        {"sample_packing": False},
        {"activation_checkpointing": False},
        {"large_head_attention": "sdpa"},
        {"large_head_attention": "auto"},
        {"large_head_attention": "SDPA"},
        {"context_parallel_size": 1},
        {"sequence_parallel_degree": 1},
        {"context_parallel": {"size": 1}},
        {"cut_cross_entropy": False},
        {"lora_embedding_kernel": True},
        {"lora_mlp_kernel": False},
        {"lora_qkv_kernel": False},
        {"lora_o_kernel": False},
        {"profiler_steps": 0},
        {"profiler_steps": None},
        {"sync_profiler_steps": 0},
        {"sync_profiler_steps": None},
        {"flash_optimum": False},
        {"dpo_use_liger_kernel": False},
        {"layer_offloading": None},
        {"layer_offloading": False},
        {"layer_offloading": "false"},
        {"activation_checkpointing": True},
        {"activation_offloading": False},
        {"activation_offloading": None},
        {"activation_offloading": "none"},
        {"gradient_checkpointing": True},
        {"gradient_checkpointing": False},
        {"gradient_checkpointing_kwargs": {"use_reentrant": False}},
        {"gradient_checkpointing_kwargs": {"offload": False}},
        {"selective_checkpointing": True},
        {"selective_checkpointing": {"save": ["attention"]}},
        {"selective_checkpointing": {"save": ["attention"], "offload": False}},
        {"activation_checkpointing": {"enabled": True}},
        {"activation_checkpointing": {"enabled": True, "offload": {}}},
        {
            "activation_checkpointing": {
                "enabled": True,
                "offload": {
                    "hidden_states": "none",
                    "all": "none",
                    "selective": "none",
                },
            }
        },
        {
            "activation_checkpointing": {
                "enabled": True,
                "offload": {"hidden_states": None, "all": False, "selective": ""},
            }
        },
        {
            "activation_checkpointing": {
                "enabled": True,
                "offload": {
                    "hidden_states": "false",
                    "all": "NONE",
                    "selective": "null",
                },
            }
        },
        {
            "activation_checkpointing": {
                "enabled": False,
                "offload": {"all": "none", "disk": None},
            }
        },
        {
            "activation_checkpointing": {
                "enabled": True,
                "offload": {"disk": False},
            }
        },
    ],
)
def test_valid_v_configs_pass(overrides):
    cfg = {**BASE_V_CONFIG, **overrides}
    validate_npu_config(cfg)  # must not raise


@pytest.mark.parametrize(
    "optimizer",
    [
        "adamw_8bit",
        "adamw_bnb_8bit",
        "paged_adamw_8bit",
        "adamw_torch_8bit",
        "adamw_torch_4bit",
        "ao_adamw_fp8",
        "ao_adamw_4bit",
        "flash_adamw",
        "flash_adamw_8bit",
        "flash_adam",
        "flash_sgd",
        "flash_sgdw",
        "flash_lion",
        "muon",
        "muon_8bit",
        "dion",
        "sinkgd",
        "polora",
        "optimi_adamw",
        "adopt_adamw",
        "adamc",
        "came_pytorch",
        "scao",
        "sgd",
        "adafactor",
        "some_future_optimizer",
    ],
)
def test_optimizer_whitelist_rejects_everything_else(optimizer):
    cfg = {**BASE_V_CONFIG, "optimizer": optimizer}
    with pytest.raises(NotImplementedError, match="optimizer"):
        validate_npu_config(cfg)


@pytest.mark.parametrize(
    "attn_impl",
    [
        "flash_attention_2",
        "flash_attention_3",
        "flash_attention_4",
        "flash_attention_torch",
        "flash_attention",
        "flex_attention",
        "varlen",
        "sdpa_varlen",
    ],
)
def test_attention_backend_gate(attn_impl):
    cfg = {**BASE_V_CONFIG, "attn_implementation": attn_impl}
    with pytest.raises(NotImplementedError, match="attn_implementation"):
        validate_npu_config(cfg)


@pytest.mark.parametrize(
    "overrides",
    [
        {"xformers_attention": True},
        {"sage_attention": True},
        {"flex_attention": True},
        {"flash_attention": True},
        {"large_head_attention": "triton_flash"},
        {"large_head_attention": "TRITON_FLASH"},
        {"large_head_attention": "  Triton_Flash  "},
        {"large_head_attention": "bogus"},
        {"flash_attn_d512": True},
        {"use_kernels": True},
        {"trl": {"use_liger_loss": True}},
        {"quantize_moe_experts": True},
        {"qlora_sharded_model_loading": True},
        {"sample_packing": True},
        {"sdpa_varlen": True},
        {"deepspeed": {"zero_optimization": {"stage": 2}}},
        {"deepspeed": "deepspeed_configs/zero2.json"},
        {"load_in_4bit": True},
        {"load_in_8bit": True},
        {"tf32": True},
        {"tf32": "auto"},
        {"fp8": True},
        {"fp8_config": {"recipe": "delayed"}},
        {"fp8_enable_fsdp_float8_all_gather": True},
        {"torch_compile": True},
        {"torch_compile_mode": "default"},
        {"torch_compile_options": {"triton.cudagraphs": True}},
        {"flash_attn_cross_entropy": True},
        {"flash_attn_fuse_mlp": True},
        {"ring_attn_func": "zigzag"},
        {"context_parallel_size": 2},
        {"sequence_parallel_degree": 2},
        {"context_parallel": {"size": 2}},
        {"gptq": True},
        {"model_quantization_config": "Mxfp4Config"},
        {"use_onebitllms": True},
        {"qat": {"enabled": True}},
        {"quantization": {"method": "ptq"}},
        {"cut_cross_entropy": True},
        {"profiler_steps": 5},
        {"sync_profiler_steps": 5},
        {"lora_mlp_kernel": True},
        {"lora_qkv_kernel": True},
        {"lora_o_kernel": True},
        {"lora_mlp_kernel": "true"},
        {"flash_optimum": True},
        {"dpo_use_liger_kernel": True},
        {"fused_attn_kernel": True},
        {"fused_attn_kernel": "true"},
        {"gemma4_hybrid_attn_impl": True},
        {"tiled_mlp": True},
        {"use_eaft": True},
        {"use_dft": True},
        {"deepcompile": True},
        {"layer_offloading": True},
        {"layer_offloading": "true"},
        {
            "activation_checkpointing": {
                "enabled": True,
                "offload": {"hidden_states": "cpu"},
            }
        },
        {
            "activation_checkpointing": {
                "enabled": True,
                "offload": {"all": "cpu"},
            }
        },
        {
            "activation_checkpointing": {
                "enabled": True,
                "selective": True,
                "offload": {"selective": "cpu"},
            }
        },
        {
            "activation_checkpointing": {
                "enabled": True,
                "offload": {
                    "hidden_states": "none",
                    "disk": {"path": "/tmp/off"},  # nosec B108  # test fixture
                },
            }
        },
        {"activation_offloading": True},
        {"activation_offloading": "hidden_states"},
        {"gradient_checkpointing": "offload"},
        {"gradient_checkpointing": "offload_disk"},
        {"gradient_checkpointing_kwargs": {"offload": True}},
        {"selective_checkpointing": {"save": ["attention"], "offload": True}},
    ],
)
def test_out_of_scope_configs_rejected(overrides):
    cfg = {**BASE_V_CONFIG, **overrides}
    with pytest.raises(NotImplementedError):
        validate_npu_config(cfg)


def test_unset_lora_kernel_keys_are_allowed_and_embedding_allowed():
    cfg = {**BASE_V_CONFIG, "lora_embedding_kernel": True}
    assert "lora_mlp_kernel" not in cfg
    assert "lora_qkv_kernel" not in cfg
    assert "lora_o_kernel" not in cfg
    validate_npu_config(cfg)


def test_all_rejected_keys_in_one_config_still_rejected():
    cfg = {
        **BASE_V_CONFIG,
        "quantize_moe_experts": True,
        "qlora_sharded_model_loading": True,
        "sample_packing": True,
        "sdpa_varlen": True,
        "deepspeed": "zero2.json",
        "fp8": True,
        "fp8_config": {"recipe": "delayed"},
        "fp8_enable_fsdp_float8_all_gather": True,
        "torch_compile": True,
        "torch_compile_mode": "default",
        "torch_compile_options": {"triton.cudagraphs": True},
        "flash_attn_cross_entropy": True,
        "flash_attn_fuse_mlp": True,
        "ring_attn_func": "zigzag",
        "context_parallel_size": 2,
        "sequence_parallel_degree": 2,
        "context_parallel": {"size": 2},
        "gptq": True,
        "model_quantization_config": "Mxfp4Config",
        "use_onebitllms": True,
        "qat": {"enabled": True},
        "quantization": {"method": "ptq"},
        "cut_cross_entropy": True,
    }
    with pytest.raises(NotImplementedError):
        validate_npu_config(cfg)


# ---------------------------------------------------------------------------
# Canonical attention gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_attn", "expected"),
    [
        (None, None),
        ("eager", "eager"),
        ("sdpa", "sdpa"),
        ("EAGER", "eager"),
        ("  SdPa  ", "sdpa"),
    ],
)
def test_attention_explicit_values_normalized(raw_attn, expected):
    cfg = {**BASE_V_CONFIG, "attn_implementation": raw_attn}
    validate_npu_config(cfg)
    assert cfg["attn_implementation"] == expected


def test_supported_attention_impl_constant_is_single_source():
    from axolotl_npu.config import (
        SUPPORTED_ATTENTION_IMPLS,
        normalize_attention_implementation,
    )

    assert tuple(SUPPORTED_ATTENTION_IMPLS) == (None, "eager", "sdpa")
    for value in SUPPORTED_ATTENTION_IMPLS:
        expected = value.lower() if isinstance(value, str) else None
        assert normalize_attention_implementation(value) == expected


@pytest.mark.parametrize(
    "raw_attn",
    [
        "",
        "   ",
        "flash_attention_2",
        "flash_attention_3",
        "flex_attention",
        "varlen",
        "foo",
        "null",
        "sdpa2",
        123,
        True,
    ],
)
def test_attention_rejects_empty_unknown_and_non_string(raw_attn):
    cfg = {**BASE_V_CONFIG, "attn_implementation": raw_attn}
    with pytest.raises(NotImplementedError, match="attn_implementation"):
        validate_npu_config(cfg)


@pytest.mark.parametrize(
    ("flag", "canonical"),
    [
        ("sdp_attention", "sdpa"),
        ("eager_attention", "eager"),
    ],
)
def test_legacy_attention_flag_normalizes_when_attn_unset(flag, canonical):
    cfg = {**BASE_V_CONFIG}
    cfg.pop("attn_implementation", None)
    cfg[flag] = True
    validate_npu_config(cfg)
    assert cfg["attn_implementation"] == canonical
    assert flag not in cfg


def test_legacy_attention_flag_normalizes_with_explicit_null_attn():
    cfg = {**BASE_V_CONFIG, "attn_implementation": None, "sdp_attention": True}
    validate_npu_config(cfg)
    assert cfg["attn_implementation"] == "sdpa"
    assert "sdp_attention" not in cfg


def test_legacy_attention_flag_false_is_allowed():
    cfg = {
        **BASE_V_CONFIG,
        "attn_implementation": None,
        "sdp_attention": False,
        "eager_attention": False,
    }
    validate_npu_config(cfg)
    assert cfg["attn_implementation"] is None


@pytest.mark.parametrize(
    ("attn_impl", "flag"),
    [
        ("sdpa", "sdp_attention"),
        ("eager", "eager_attention"),
        ("sdpa", "eager_attention"),
        ("eager", "sdp_attention"),
    ],
)
def test_legacy_attention_flag_conflicts_with_explicit_attn(attn_impl, flag):
    cfg = {**BASE_V_CONFIG, "attn_implementation": attn_impl, flag: True}
    with pytest.raises(NotImplementedError, match="cannot be combined"):
        validate_npu_config(cfg)


def test_multiple_legacy_attention_flags_conflict():
    cfg = {**BASE_V_CONFIG}
    cfg.pop("attn_implementation", None)
    cfg["sdp_attention"] = True
    cfg["eager_attention"] = True
    with pytest.raises(NotImplementedError, match="Conflicting legacy"):
        validate_npu_config(cfg)


@pytest.mark.parametrize(
    "flag",
    [
        "xformers_attention",
        "sage_attention",
        "flex_attention",
        "flash_attention",
    ],
)
def test_unsupported_legacy_attention_flags_rejected(flag):
    cfg = {**BASE_V_CONFIG, "attn_implementation": None, flag: True}
    with pytest.raises(NotImplementedError, match=flag):
        validate_npu_config(cfg)

    cfg_false = {**BASE_V_CONFIG, flag: False}
    validate_npu_config(cfg_false)


# ---------------------------------------------------------------------------
# FSDP / parallelism scope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"fsdp": False},
        {"fsdp": None},
        {"fsdp": []},
        {"fsdp_config": None},
        {"fsdp_config": {}},
        {"fsdp_version": 2},
        {"fsdp_version": 1},
        {"fsdp_version": None},
        {"tensor_parallel_size": 1},
        {"tensor_parallel_size": None},
        {"dp_replicate_size": 1},
        {"dp_replicate_size": None},
        {"expert_parallel_size": 1},
        {"expert_parallel_size": None},
        {"dp_shard_size": 1},
        {"dp_shard_size": None},
        {"context_parallel_size": 1},
        {"sequence_parallel_degree": 1},
        {
            "fsdp": False,
            "fsdp_version": 2,
            "tensor_parallel_size": 1,
            "dp_replicate_size": 1,
            "expert_parallel_size": 1,
            "dp_shard_size": 1,
            "context_parallel_size": 1,
            "sequence_parallel_degree": 1,
        },
    ],
)
def test_disabled_or_unit_fsdp_and_parallelism_pass(overrides):
    cfg = {**BASE_V_CONFIG, **overrides}
    validate_npu_config(cfg)


@pytest.mark.parametrize(
    "overrides",
    [
        {"fsdp": True},
        {"fsdp": ["full_shard"]},
        {"fsdp_config": {"offload_params": True}},
        {"fsdp_config": {"fsdp_version": 2}},
        {"tensor_parallel_size": 2},
        {"tensor_parallel_size": 1.5},
        {"dp_replicate_size": 2},
        {"expert_parallel_size": 2},
        {"dp_shard_size": 2},
        {"dp_shard_size": "2"},
        {"dp_shard_size": "1.5"},
        {"context_parallel_size": 2},
        {"context_parallel_size": 1.5},
        {"sequence_parallel_degree": 2},
        {"sequence_parallel_degree": 1.5},
        {"context_parallel": {"size": 2}},
        {"context_parallel": {"size": 1.5}},
    ],
)
def test_enabled_or_multi_rank_fsdp_and_parallelism_rejected(overrides):
    cfg = {**BASE_V_CONFIG, **overrides}
    with pytest.raises(NotImplementedError):
        validate_npu_config(cfg)


# ---------------------------------------------------------------------------
# Activation offloading / layer offloading scope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, "true", "1", "yes"])
def test_layer_offloading_rejected(value):
    cfg = {**BASE_V_CONFIG, "layer_offloading": value}
    with pytest.raises(NotImplementedError, match="layer_offloading"):
        validate_npu_config(cfg)


@pytest.mark.parametrize("value", [None, False, "", "false", "none", "off"])
def test_layer_offloading_disabled_passes(value):
    cfg = {**BASE_V_CONFIG, "layer_offloading": value}
    validate_npu_config(cfg)


def test_activation_checkpointing_bare_bool_passes():
    validate_npu_config({**BASE_V_CONFIG, "activation_checkpointing": True})
    validate_npu_config({**BASE_V_CONFIG, "activation_checkpointing": False})


@pytest.mark.parametrize("target", ["hidden_states", "all", "selective"])
@pytest.mark.parametrize("value", ["cpu", True, "true", "disk", 1, "YES"])
def test_activation_checkpointing_offload_targets_rejected(target, value):
    cfg = {
        **BASE_V_CONFIG,
        "activation_checkpointing": {
            "enabled": True,
            "offload": {target: value},
        },
    }
    with pytest.raises(NotImplementedError, match=f"offload.{target}"):
        validate_npu_config(cfg)


@pytest.mark.parametrize(
    "offload",
    [
        {},
        {"hidden_states": None},
        {"hidden_states": False, "all": "", "selective": "none"},
        {"hidden_states": "false", "all": "NONE", "selective": "null"},
        {"hidden_states": None, "all": False, "selective": "none", "disk": None},
        {"disk": False},
        {"disk": {}},
        {"disk": ""},
    ],
)
def test_activation_checkpointing_offload_disabled_passes(offload):
    cfg = {
        **BASE_V_CONFIG,
        "activation_checkpointing": {"enabled": True, "offload": offload},
    }
    validate_npu_config(cfg)


@pytest.mark.parametrize("offload", [True, "cpu", "disk", "true", 1, ["cpu"]])
def test_activation_checkpointing_non_mapping_offload_rejected(offload):
    cfg = {
        **BASE_V_CONFIG,
        "activation_checkpointing": {"enabled": True, "offload": offload},
    }
    with pytest.raises(NotImplementedError, match="activation_checkpointing.offload"):
        validate_npu_config(cfg)


@pytest.mark.parametrize(
    "disk",
    [True, {"path": "/tmp/offload"}, {"path": None}, "disk", "/tmp/offload", 1],  # nosec B108  # test fixture
)
def test_activation_checkpointing_offload_disk_rejected(disk):
    cfg = {
        **BASE_V_CONFIG,
        "activation_checkpointing": {
            "enabled": True,
            "offload": {"hidden_states": "none", "disk": disk},
        },
    }
    with pytest.raises(NotImplementedError, match="offload.disk"):
        validate_npu_config(cfg)


def test_activation_offloading_attr_object_forms_rejected():
    from types import SimpleNamespace

    cfg = {
        **BASE_V_CONFIG,
        "activation_checkpointing": SimpleNamespace(
            enabled=True,
            offload=SimpleNamespace(hidden_states="cpu", all="none", selective="none"),
        ),
    }
    with pytest.raises(NotImplementedError, match="offload.hidden_states"):
        validate_npu_config(cfg)

    cfg_disk = {
        **BASE_V_CONFIG,
        "activation_checkpointing": SimpleNamespace(
            enabled=True,
            offload=SimpleNamespace(
                hidden_states="none",
                all="none",
                selective="none",
                disk=SimpleNamespace(path="/tmp/offload"),  # nosec B108  # test fixture
            ),
        ),
    }
    with pytest.raises(NotImplementedError, match="offload.disk"):
        validate_npu_config(cfg_disk)


def test_activation_offloading_attr_object_disabled_passes():
    from types import SimpleNamespace

    cfg = {
        **BASE_V_CONFIG,
        "activation_checkpointing": SimpleNamespace(
            enabled=True,
            offload=SimpleNamespace(
                hidden_states="none", all=False, selective=None, disk=None
            ),
        ),
    }
    validate_npu_config(cfg)


@pytest.mark.parametrize(
    "block",
    [
        {"kwargs": {"offload": True}},
        {"selective": {"offload": True}},
        {"selective": {"save": ["attention"], "offload": "cpu"}},
    ],
)
def test_activation_checkpointing_nested_offload_forms_rejected(block):
    cfg = {**BASE_V_CONFIG, "activation_checkpointing": block}
    with pytest.raises(NotImplementedError, match="activation_checkpointing"):
        validate_npu_config(cfg)


@pytest.mark.parametrize("value", [True, "legacy", "hidden_states", "disk", "true", 1])
def test_legacy_activation_offloading_rejected(value):
    cfg = {**BASE_V_CONFIG, "activation_offloading": value}
    with pytest.raises(NotImplementedError, match="activation_offloading"):
        validate_npu_config(cfg)


@pytest.mark.parametrize("value", [False, None, "none", "false", "", 0])
def test_legacy_activation_offloading_disabled_passes(value):
    cfg = {**BASE_V_CONFIG, "activation_offloading": value}
    validate_npu_config(cfg)


@pytest.mark.parametrize(
    "value", ["offload", "offload_disk", " OFFLOAD ", "Offload_Disk"]
)
def test_gradient_checkpointing_offload_values_rejected(value):
    cfg = {**BASE_V_CONFIG, "gradient_checkpointing": value}
    with pytest.raises(NotImplementedError, match="gradient_checkpointing"):
        validate_npu_config(cfg)


@pytest.mark.parametrize("value", [True, False, None])
def test_gradient_checkpointing_plain_values_pass(value):
    cfg = {**BASE_V_CONFIG, "gradient_checkpointing": value}
    validate_npu_config(cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"offload": True},
        {"offload": "true"},
        {"offload": "cpu"},
        {"offload": 1},
        {"use_reentrant": False, "offload": True},
    ],
)
def test_gradient_checkpointing_kwargs_offload_rejected(kwargs):
    cfg = {**BASE_V_CONFIG, "gradient_checkpointing_kwargs": kwargs}
    with pytest.raises(
        NotImplementedError, match="gradient_checkpointing_kwargs.offload"
    ):
        validate_npu_config(cfg)


def test_gradient_checkpointing_kwargs_attr_offload_rejected():
    from types import SimpleNamespace

    cfg = {
        **BASE_V_CONFIG,
        "gradient_checkpointing_kwargs": SimpleNamespace(offload=True),
    }
    with pytest.raises(
        NotImplementedError, match="gradient_checkpointing_kwargs.offload"
    ):
        validate_npu_config(cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"use_reentrant": False},
        {"offload": False},
        {"offload": None},
        {"offload": "none"},
        {"offload": ""},
    ],
)
def test_gradient_checkpointing_kwargs_without_offload_pass(kwargs):
    cfg = {**BASE_V_CONFIG, "gradient_checkpointing_kwargs": kwargs}
    validate_npu_config(cfg)


@pytest.mark.parametrize(
    "sac",
    [
        {"save": ["attention"], "offload": True},
        {"offload": "true"},
        {"offload": "cpu"},
        {"offload": 1},
    ],
)
def test_selective_checkpointing_offload_rejected(sac):
    cfg = {**BASE_V_CONFIG, "selective_checkpointing": sac}
    with pytest.raises(NotImplementedError, match="selective_checkpointing.offload"):
        validate_npu_config(cfg)


def test_selective_checkpointing_attr_offload_rejected():
    from types import SimpleNamespace

    cfg = {
        **BASE_V_CONFIG,
        "selective_checkpointing": SimpleNamespace(offload=True),
    }
    with pytest.raises(NotImplementedError, match="selective_checkpointing.offload"):
        validate_npu_config(cfg)


@pytest.mark.parametrize(
    "sac",
    [
        True,
        False,
        None,
        {},
        {"save": ["attention"]},
        {"save": ["attention"], "offload": False},
        {"offload": None},
        {"offload": "none"},
    ],
)
def test_selective_checkpointing_without_offload_pass(sac):
    cfg = {**BASE_V_CONFIG, "selective_checkpointing": sac}
    validate_npu_config(cfg)


# ---------------------------------------------------------------------------
# Existing supported/unsupported behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"bf16": True},
        {"bf16": False},
        {"bf16": None},
        {"load_in_4bit": False},
        {"load_in_8bit": False},
        {"tf32": False},
        {"tf32": None},
        {"tf32": "false"},
        {"fused_attn_kernel": False},
        {"fused_attn_kernel": None},
        {"gemma4_hybrid_attn_impl": False},
        {"gemma4_hybrid_attn_impl": None},
        {"tiled_mlp": False},
        {"tiled_mlp": None},
        {"use_eaft": False},
        {"use_eaft": None},
        {"use_dft": False},
        {"use_dft": None},
        {"deepcompile": False},
        {"deepcompile": None},
        {"tiled_mlp_use_original_mlp": True},
    ],
)
def test_bf16_and_existing_flags_pass(overrides):
    cfg = {**BASE_V_CONFIG, **overrides}
    validate_npu_config(cfg)


@pytest.mark.parametrize(
    "disabled",
    ["", "   ", "false", "False", "none", "null", "0", "no", "off", " OFF "],
)
def test_falsey_string_tokens_disable_plugin_owned_flags(disabled):
    cfg = {
        **BASE_V_CONFIG,
        "load_in_4bit": disabled,
        "load_in_8bit": disabled,
        "tf32": disabled,
        "sample_packing": disabled,
        "fused_attn_kernel": disabled,
    }
    validate_npu_config(cfg)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("load_in_4bit", True),
        ("load_in_4bit", "true"),
        ("load_in_4bit", "1"),
        ("load_in_4bit", "yes"),
        ("load_in_8bit", True),
        ("load_in_8bit", "true"),
        ("load_in_8bit", "1"),
        ("load_in_8bit", "yes"),
        ("tf32", True),
        ("tf32", "True"),
        ("tf32", "1"),
        ("tf32", "yes"),
        ("tf32", "auto"),
    ],
)
def test_4bit_8bit_tf32_rejected_by_plugin_gate(key, value):
    """The plugin rejects quantization/tf32 itself, independent of upstream."""
    cfg = {**BASE_V_CONFIG, key: value}
    with pytest.raises(NotImplementedError, match=key):
        validate_npu_config(cfg)


@pytest.mark.parametrize(
    "version",
    ["0.22.0", "0.22.2", "0.22.2.dev0", "0.22.2a1", "0.23.0", "not-a-version"],
)
def test_axolotl_version_guard_rejects_unsupported_version(monkeypatch, version):
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda name: version)
    with pytest.raises(RuntimeError, match=r">=0\.22\.1\.dev0,<0\.22\.2"):
        validate_npu_config({**BASE_V_CONFIG})


@pytest.mark.parametrize("version", ["0.22.1.dev0", "0.22.1"])
def test_axolotl_version_guard_accepts_supported_versions(monkeypatch, version):
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda name: version)
    validate_npu_config({**BASE_V_CONFIG})


def test_axolotl_version_guard_missing_distribution_raises(monkeypatch):
    import importlib.metadata

    def _missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", _missing)
    with pytest.raises(RuntimeError, match=r"axolotl.*>=0\.22\.1\.dev0,<0\.22\.2"):
        validate_npu_config({**BASE_V_CONFIG})


def test_pyproject_axolotl_version_range_matches_runtime_guard():
    import tomllib
    from pathlib import Path

    from axolotl_npu import config as npu_config
    from packaging.requirements import Requirement

    pyproject_path = (
        Path(__file__).resolve().parents[3]
        / "packages"
        / "axolotl-npu"
        / "pyproject.toml"
    )
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    requirements = [Requirement(dep) for dep in data["project"]["dependencies"]]
    axolotl_req = next(req for req in requirements if req.name == "axolotl")
    specifier = axolotl_req.specifier

    assert specifier.contains(npu_config.MIN_AXOLOTL_VERSION, prereleases=True)
    assert specifier.contains("0.22.1", prereleases=True)
    assert not specifier.contains("0.22.2.dev0", prereleases=True)
    assert not specifier.contains("0.22.2", prereleases=True)
    assert not specifier.contains("0.22.2a1", prereleases=True)


def test_trl_object_use_liger_loss_rejected():
    from types import SimpleNamespace

    cfg = {**BASE_V_CONFIG, "trl": SimpleNamespace(use_liger_loss=True)}
    with pytest.raises(NotImplementedError, match="use_liger_loss"):
        validate_npu_config(cfg)


def test_optimizer_allowlist_note_bit_optimizers_owned_by_upstream_scope():
    """Bit optimizers are rejected by the plugin allowlist (scope) and upstream.

    This is a single scope allowlist (not a second independent bit-optimizer
    check); upstream check_npu_config guarantees the device-level rejection.
    """
    cfg = {**BASE_V_CONFIG, "optimizer": "adamw_8bit"}
    with pytest.raises(NotImplementedError, match="optimizer"):
        validate_npu_config(cfg)


# ---------------------------------------------------------------------------
# Real Axolotl import-path contract
# ---------------------------------------------------------------------------


def test_real_axolotl_config_entrypoint_imports():
    from axolotl.cli.config import load_cfg
    from axolotl.utils.config import validate_config

    assert callable(load_cfg)
    assert callable(validate_config)
    assert load_cfg.__module__ == "axolotl.cli.config"
    assert validate_config.__module__ == "axolotl.utils.config"


def test_real_validate_config_with_simulated_npu_active(monkeypatch):
    from types import SimpleNamespace

    import torch
    from axolotl_npu import device as npu_device, patches as npu_patches
    from axolotl_npu.plugin import NpuPlugin

    from axolotl.utils.config import validate_config
    from axolotl.utils.dict import DictDefault

    fake_npu = SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda idx=0: "Ascend910B3",
        device_count=lambda: 1,
        current_device=lambda: 0,
        is_bf16_supported=lambda: True,
        can_device_access_peer=lambda *args: True,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    # Force the active NPU path even on a CPU-only host without torch_npu.
    monkeypatch.setattr(npu_device, "npu_available", lambda: True)

    cfg_dict = {**BASE_V_CONFIG}
    cfg_dict.pop("attn_implementation", None)
    cfg_dict["sdp_attention"] = True
    NpuPlugin().register(cfg_dict)
    assert npu_patches.has_installed_patches() is True
    assert cfg_dict["attn_implementation"] == "sdpa"
    assert "sdp_attention" not in cfg_dict

    validated = validate_config(
        DictDefault(cfg_dict),
        capabilities={
            "bf16": True,
            "fp8": False,
            "tf32": False,
            "n_gpu": 1,
            "compute_capability": None,
        },
        env_capabilities={"torch_version": "2.14"},
    )
    assert validated.attn_implementation == "sdpa"
    assert validated.optimizer == "adamw_torch_fused"


@pytest.mark.parametrize("adapter", [None, "full", "fft", "qlora", "QLORA"])
def test_unvalidated_adapter_rejected(adapter):
    cfg = {**BASE_V_CONFIG, "adapter": adapter}
    with pytest.raises(NotImplementedError, match="adapter"):
        validate_npu_config(cfg)


@pytest.mark.parametrize("rl_objective", ["ipo", "kto", "grpo", "KTO"])
def test_unvalidated_rl_objectives_rejected(rl_objective):
    cfg = {**BASE_V_CONFIG, "rl": rl_objective}
    with pytest.raises(NotImplementedError, match="rl"):
        validate_npu_config(cfg)


@pytest.mark.parametrize("loss_type", ["ipo", "IPO", "kto_pair"])
def test_unvalidated_dpo_loss_types_rejected(loss_type):
    cfg = {**BASE_V_CONFIG, "rl": "dpo", "dpo_loss_type": [loss_type]}
    with pytest.raises(NotImplementedError, match="dpo_loss_type"):
        validate_npu_config(cfg)


def test_unvalidated_dpo_loss_type_message_names_ipo_kto():
    cfg = {**BASE_V_CONFIG, "rl": "dpo", "dpo_loss_type": ["ipo"]}
    with pytest.raises(NotImplementedError, match=r"IPO/KTO"):
        validate_npu_config(cfg)


def test_mapping_dpo_loss_type_keys_are_validated():
    cfg = {**BASE_V_CONFIG, "rl": "dpo", "dpo_loss_type": {"ipo": 1.0}}
    with pytest.raises(NotImplementedError, match=r"IPO/KTO"):
        validate_npu_config(cfg)


def test_mixed_dpo_loss_types_rejected():
    cfg = {**BASE_V_CONFIG, "rl": "dpo", "dpo_loss_type": ["sigmoid", "ipo"]}
    with pytest.raises(NotImplementedError, match="dpo_loss_type"):
        validate_npu_config(cfg)


def test_string_dpo_loss_type_rejected():
    cfg = {**BASE_V_CONFIG, "rl": "dpo", "dpo_loss_type": "ipo"}
    with pytest.raises(NotImplementedError, match="dpo_loss_type"):
        validate_npu_config(cfg)


@pytest.mark.parametrize("loss_type", ["sigmoid", "hinge", "sigmoid_norm"])
def test_supported_dpo_loss_types_allowed(loss_type):
    cfg = {**BASE_V_CONFIG, "rl": "dpo", "dpo_loss_type": [loss_type]}
    validate_npu_config(cfg)


def test_unset_dpo_loss_type_allowed():
    validate_npu_config({**BASE_V_CONFIG, "rl": "dpo"})


def test_inference_config_without_adapter_is_allowed():
    cfg = {k: v for k, v in BASE_V_CONFIG.items() if k != "adapter"}
    cfg["inference"] = True
    validate_npu_config(cfg)


def test_unvalidated_model_family_warns(caplog):
    cfg = {
        **BASE_V_CONFIG,
        "model": "mistralai/Mistral-7B-v0.1",
        "base_model": "mistralai/Mistral-7B-v0.1",
    }
    with caplog.at_level("WARNING", logger="axolotl_npu.config"):
        validate_npu_config(cfg)
    assert "outside the validated model families" in caplog.text


def test_validated_model_family_does_not_warn(caplog):
    with caplog.at_level("WARNING", logger="axolotl_npu.config"):
        validate_npu_config(dict(BASE_V_CONFIG))
    assert "outside the validated model families" not in caplog.text
