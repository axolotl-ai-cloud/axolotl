"""Configurable FSDP2 mixed-precision policy: schema, resolution and wrap."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy

from axolotl.utils.config import validate_config
from axolotl.utils.dict import DictDefault
from axolotl.utils.precision.fsdp2 import module_name, resolve_policies

BF16, FP32 = torch.bfloat16, torch.float32
ROOT_FP32_OUT = {"overrides": [{"modules": ["$root"], "output_dtype": "float32"}]}
LORA = {
    "adapter": "lora",
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_target_linear": True,
    "lora_fp32_gradients": True,
}


def _fields(policy):
    return (
        policy.param_dtype,
        policy.reduce_dtype,
        policy.output_dtype,
        policy.cast_forward_inputs,
    )


@pytest.mark.parametrize(
    "policy, extra, error",
    [
        ("bf16", {}, None),
        (ROOT_FP32_OUT, {}, None),
        (
            {
                "param_dtype": "bfloat16",
                "cast_forward_inputs": False,
                "overrides": [
                    {"classes": ["RMSNorm"], "param_dtype": "float32"},
                    {"modules": ["*.mlp"], "output_dtype": "native"},
                ],
            },
            {},
            None,
        ),
        ({"output_dtype": "float32"}, LORA, None),
        ({"param_dtype": "fp32"}, {}, "native"),
        ({"output_dtype": "float32", "typo": 1}, {}, "Extra inputs"),
        ({"overrides": [{"output_dtype": "float32"}]}, {}, "`modules` and/or"),
        ({"overrides": [{"modules": ["$root"]}]}, {}, "at least one of"),
        ({"param_dtype": "float32"}, LORA, "param_dtype conflicts with lora_fp32"),
        ({"reduce_dtype": "float32"}, LORA, "reduce_dtype conflicts with lora_fp32"),
        (ROOT_FP32_OUT, {"fsdp_version": 1}, "no longer supported"),
    ],
)
def test_schema(min_base_cfg, policy, extra, error):
    cfg = min_base_cfg | DictDefault(
        bf16=True, fsdp_config={"mixed_precision_policy": policy}, **extra
    )
    if error:
        with pytest.raises(ValueError, match=error):
            validate_config(cfg)
        return
    assert validate_config(cfg).fsdp_config.mixed_precision_policy == policy


# accelerate's bf16 FSDP2 policy: no output_dtype, so outputs keep the dtype computed
BASE = MixedPrecisionPolicy(BF16, BF16)
TOP_FP32_OUT = {"output_dtype": "float32"}
ROOT_BF16_OUT = {"overrides": [{"modules": ["$root"], "output_dtype": "bfloat16"}]}


@pytest.mark.parametrize(
    "base, lora, mapping, default, overrides, root",
    [
        (BASE, False, None, None, None, None),
        (BASE, True, None, None, None, None),
        (BASE, False, {}, (BF16, BF16, None, True), [], (BF16, BF16, None, True)),
        (
            BASE,
            False,
            ROOT_FP32_OUT,
            (BF16, BF16, None, True),
            [(BF16, BF16, FP32, True)],
            (BF16, BF16, FP32, True),
        ),
        (
            BASE,
            False,
            ROOT_BF16_OUT,
            (BF16, BF16, None, True),
            [(BF16, BF16, BF16, True)],
            (BF16, BF16, BF16, True),
        ),
        (
            BASE,
            True,
            ROOT_FP32_OUT,
            (None, FP32, None, True),
            [(None, FP32, FP32, True)],
            (None, FP32, FP32, True),
        ),
        (
            BASE,
            False,
            TOP_FP32_OUT,
            (BF16, BF16, None, True),
            [],
            (BF16, BF16, FP32, True),
        ),
        (
            BASE,
            True,
            TOP_FP32_OUT,
            (None, FP32, None, True),
            [],
            (None, FP32, FP32, True),
        ),
        (
            BASE,
            False,
            {
                **TOP_FP32_OUT,
                "overrides": [
                    {"modules": ["$root", "a"], "param_dtype": "float32"},
                    {"modules": ["b"], "output_dtype": "float16"},
                ],
            },
            (BF16, BF16, None, True),
            [(FP32, BF16, None, True), (BF16, BF16, torch.float16, True)],
            (FP32, BF16, FP32, True),
        ),
        (
            BASE,
            False,
            {
                **TOP_FP32_OUT,
                "overrides": [{"modules": ["$root"], "output_dtype": "native"}],
            },
            (BF16, BF16, None, True),
            [(BF16, BF16, None, True)],
            (BF16, BF16, None, True),
        ),
        (
            BASE,
            False,
            {
                "param_dtype": "float32",
                "cast_forward_inputs": False,
                "overrides": [
                    {"classes": ["X"], "reduce_dtype": "native"},
                    {"modules": ["a"], "param_dtype": "bfloat16"},
                ],
            },
            (FP32, BF16, None, False),
            [(FP32, None, None, False), (BF16, BF16, None, False)],
            (FP32, BF16, None, False),
        ),
        (
            MixedPrecisionPolicy(),
            False,
            {"output_dtype": "bfloat16"},
            (None, None, None, True),
            [],
            (None, None, BF16, True),
        ),
    ],
    ids=[
        "unset",
        "unset_lora",
        "empty",
        "root_override",
        "root_bf16_output",
        "root_override_lora",
        "top_level_output",
        "top_level_output_lora",
        "top_level_output_inner_overrides",
        "root_override_beats_top_level",
        "default_fields",
        "native_base",
    ],
)
def test_resolve(base, lora, mapping, default, overrides, root):
    resolved = resolve_policies(mapping, base, lora_fp32_gradients=lora)
    if default is None:
        assert resolved is None
        return
    assert _fields(resolved[0]) == default
    assert [_fields(o.policy) for o in resolved[1]] == overrides
    assert _fields(resolved[2]) == root


@pytest.fixture(name="gloo")
def fixture_gloo(tmp_path, monkeypatch):
    from accelerate import PartialState

    from axolotl.utils import distributed as axolotl_distributed

    for key, value in {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"}.items():
        monkeypatch.setenv(key, value)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1
    )
    axolotl_distributed.distributed_state = None
    PartialState._reset_state()
    PartialState(cpu=True)
    yield
    dist.destroy_process_group()
    PartialState._reset_state()
    axolotl_distributed.distributed_state = None


def _wrap(mapping, fp32_norms=None):
    from accelerate import FullyShardedDataParallelPlugin
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import LlamaConfig, LlamaForCausalLM

    from axolotl.monkeypatch.accelerate.fsdp2 import (
        fsdp2_apply_ac,
        fsdp2_prepare_model,
    )

    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=64,
        )
    ).to(BF16)
    if mapping is not None:
        model._axolotl_fsdp2_mp_policy = mapping
    if fp32_norms:
        model._axolotl_fp32_norm_patterns = fp32_norms
    plugin = FullyShardedDataParallelPlugin(
        fsdp_version=2,
        auto_wrap_policy="TRANSFORMER_BASED_WRAP",
        transformer_cls_names_to_wrap=["LlamaDecoderLayer"],
        activation_checkpointing=True,
    )
    plugin.set_mixed_precision("bf16")
    accelerator = SimpleNamespace(
        device=torch.device("cpu"),
        is_main_process=True,
        state=SimpleNamespace(
            fsdp_plugin=plugin,
            device_mesh=init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",)),
            parallelism_config=SimpleNamespace(fsdp_dim_names=("dp_shard",)),
        ),
    )
    plugin.set_auto_wrap_policy(model)
    model = fsdp2_prepare_model(accelerator, fsdp2_apply_ac(accelerator, model))
    units = {
        module_name(name): _fields(module._get_fsdp_state()._mp_policy)
        for name, module in model.named_modules()
        if isinstance(module, FSDPModule)
    }
    logits = model(torch.randint(0, 64, (1, 8))).logits
    applied = getattr(model, "_axolotl_fsdp2_default_mp_policy", None)
    return units, logits.dtype, plugin.mixed_precision_policy, applied


DEFAULT = (BF16, BF16, None, True)


@pytest.mark.parametrize(
    "mapping, expected, logits_dtype, applied_default",
    [
        (None, {"": DEFAULT, "model.layers.0": DEFAULT}, BF16, None),
        (
            {
                "overrides": [
                    {"modules": ["$root"], "output_dtype": "float32"},
                    {"modules": ["model.layers.0.mlp"], "param_dtype": "float32"},
                    {"classes": ["LlamaDecoderLayer"], "output_dtype": "native"},
                ]
            },
            {
                "": (BF16, BF16, FP32, True),
                "model.layers.0.mlp": (FP32, BF16, None, True),
                "model.layers.0": (BF16, BF16, None, True),
                "model.layers.1": (BF16, BF16, None, True),
            },
            FP32,
            DEFAULT,
        ),
        (
            TOP_FP32_OUT,
            {"": (BF16, BF16, FP32, True), "model.layers.0": DEFAULT},
            FP32,
            DEFAULT,
        ),
        (
            {"param_dtype": "float32"},
            {"": (FP32, BF16, None, True), "model.layers.0": (FP32, BF16, None, True)},
            FP32,
            (FP32, BF16, None, True),
        ),
        (
            ROOT_BF16_OUT,
            {"": (BF16, BF16, BF16, True), "model.layers.0": DEFAULT},
            BF16,
            DEFAULT,
        ),
    ],
    ids=[
        "no_mapping",
        "overrides",
        "top_level_output",
        "top_level_param",
        "root_bf16_output",
    ],
)
def test_wrap(gloo, mapping, expected, logits_dtype, applied_default):
    units, dtype, plugin_policy, applied = _wrap(mapping)
    assert {name: units[name] for name in expected} == expected
    assert dtype == logits_dtype
    # the accelerate plugin is shared with models prepared later, so it stays unchanged
    assert _fields(plugin_policy) == DEFAULT
    assert (applied and _fields(applied)) == applied_default
    if mapping is None:
        assert set(units.values()) == {_fields(plugin_policy)}


@pytest.mark.parametrize(
    "mapping, fp32_norms, error",
    [
        (
            {"overrides": [{"modules": ["lm_head"], "output_dtype": "float32"}]},
            None,
            r"\$root",
        ),
        (
            {"overrides": [{"modules": ["nope.*"], "output_dtype": "float32"}]},
            None,
            "match no module",
        ),
        (
            {"overrides": [{"classes": ["RMSNorm"], "output_dtype": "float32"}]},
            ["RMSNorm"],
            "already is or sits inside",
        ),
    ],
)
def test_wrap_rejects(gloo, mapping, fp32_norms, error):
    with pytest.raises(ValueError, match=error):
        _wrap(mapping, fp32_norms)
