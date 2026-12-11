"""LFM2 uses the native PEFT implementation by default."""

from axolotl.utils.config import validate_config
from axolotl.utils.dict import DictDefault


def test_lfm2_does_not_auto_enable_fused_lora_kernels():
    config = validate_config(
        DictDefault(
            base_model="LiquidAI/LFM2.5-1.2B-Base",
            model_config_type="lfm2",
            datasets=[{"path": "fixture", "type": "alpaca"}],
            adapter="lora",
            lora_dropout=0.0,
            micro_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=0.001,
        ),
        capabilities={"n_gpu": 1, "bf16": True, "compute_capability": "sm_90"},
        env_capabilities={"torch_version": "2.13.0"},
    )

    assert not config.lora_qkv_kernel
    assert not config.lora_o_kernel
    assert not config.lora_mlp_kernel
    assert not config.lora_embedding_kernel
