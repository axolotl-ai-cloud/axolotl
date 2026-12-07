"""`lora_exclude_modules` survives validation so PEFT's exclude_modules receives it."""

import pytest

from axolotl.utils.config import validate_config
from axolotl.utils.dict import DictDefault


@pytest.mark.parametrize("exclude", [["o_proj"], r".*\.vision_tower\..*"])
def test_lora_exclude_modules_kept(min_base_cfg, exclude):
    cfg = validate_config(
        DictDefault(
            adapter="lora",
            lora_r=8,
            lora_alpha=16,
            lora_target_linear=True,
            lora_exclude_modules=exclude,
        )
        | min_base_cfg
    )
    assert cfg.lora_exclude_modules == exclude
