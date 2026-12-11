"""Tests for NPU device_map preservation in ModelLoader._set_device_map_config."""

from unittest.mock import patch

from axolotl.loaders.model import ModelLoader
from axolotl.utils.dict import DictDefault


def _run_set_device_map(device_map, world_size=1):
    loader = ModelLoader.__new__(ModelLoader)
    loader.cfg = DictDefault(
        device_map=device_map,
        max_memory=None,
        gpu_memory_limit=None,
        torch_dtype="bfloat16",
        world_size=world_size,
        ple_cpu_offload=False,
    )
    loader.model_kwargs = {}
    loader.is_fsdp_enabled = False
    loader.is_qlora_and_fsdp_enabled = False
    with (
        patch("axolotl.loaders.model.is_deepspeed_zero3_enabled", return_value=False),
        patch("axolotl.loaders.model.get_device_type", return_value="npu"),
    ):
        loader._set_device_map_config()
    return loader.model_kwargs["device_map"]


def test_single_process_explicit_dict_preserved_on_npu():
    explicit = {"model.embed_tokens": "npu:0", "lm_head": "npu:1"}
    assert _run_set_device_map(explicit, world_size=1) == explicit


def test_auto_and_distributed_fall_back_to_npu0():
    assert _run_set_device_map("auto", world_size=1) == "npu:0"
    assert _run_set_device_map({"model": "npu:0"}, world_size=2) == "npu:0"
