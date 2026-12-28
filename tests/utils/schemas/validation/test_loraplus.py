"""Validation tests for the optimizers LoRA+ can be combined with."""

import pytest

from axolotl.utils.config import validate_config
from axolotl.utils.dict import DictDefault

LORA = {"adapter": "lora", "lora_r": 8, "lora_alpha": 16, "lora_target_linear": True}


@pytest.mark.parametrize(
    "optimizer", ["galore_adamw", "galore_adafactor_layerwise", "apollo_adamw", "lomo"]
)
def test_optimizer_with_its_own_groups_rejected(min_base_cfg, optimizer):
    cfg = min_base_cfg | DictDefault(optimizer=optimizer, **LORA)
    validate_config(cfg)
    with pytest.raises(ValueError, match=f"{optimizer} groups the model's parameters"):
        validate_config(cfg | DictDefault(loraplus_lr_ratio=16))


def test_other_optimizer_accepted(min_base_cfg):
    cfg = min_base_cfg | DictDefault(
        optimizer="adamw_torch", loraplus_lr_ratio=16, **LORA
    )
    assert validate_config(cfg).loraplus_lr_ratio == 16
