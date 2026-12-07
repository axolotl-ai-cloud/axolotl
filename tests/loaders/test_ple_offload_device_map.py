"""``ple_cpu_offload`` leaves the n-gram table out of the load-time device map.

transformers concatenates the sharded table on CPU and then moves it to the device the map
gives its name; a ``{"": 0}`` map names everything, so the table would land in VRAM.
"""

from types import SimpleNamespace

import pytest
import transformers
from transformers.integrations.accelerate import expand_device_map

from axolotl.loaders.model import ModelLoader
from axolotl.utils.dict import DictDefault

modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

TEXT_CONFIG = {
    "vocab_size": 512,
    "hidden_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 32,
    "hc_count": 2,
    "hc_lowrank": 8,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_conv_kernel_dim": 4,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "ple_layer_ids": [2],
    "ple_embed_dim": 32,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 2003,
    "eos_token_id": 7,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "mrope_section": [2, 1, 1],
        "partial_rotary_factor": 1.0,
    },
}
VISION_CONFIG = {
    "depth": 1,
    "hidden_size": 32,
    "num_heads": 2,
    "out_hidden_size": 32,
    "intermediate_size": 32,
}


def _loader(device_map, model_config=None):
    return SimpleNamespace(
        model_kwargs={"device_map": device_map},
        auto_model_loader=transformers.AutoModelForImageTextToText,
        model_config=model_config
        or modeling.Qwen4MoeConfig(
            text_config=TEXT_CONFIG, vision_config=VISION_CONFIG
        ),
        cfg=DictDefault(trust_remote_code=False),
    )


@pytest.mark.parametrize("device_map", [{"": 0}, "auto", None])
def test_only_the_ngram_table_loads_on_cpu(device_map):
    loader = _loader(device_map)
    ModelLoader._map_no_placement_params_to_cpu(loader)
    covering = loader.model_kwargs["device_map"]

    model = transformers.AutoModelForImageTextToText.from_config(loader.model_config)
    names = [n for n, _ in model.named_parameters()]
    names += [n for n, _ in model.named_buffers()]
    placed = expand_device_map(covering, names)

    assert "" not in covering
    assert [n for n, d in placed.items() if d == "cpu"] == [
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    ]
    assert {d for d in placed.values() if d != "cpu"} == {0}


def test_a_user_device_map_is_kept():
    custom = {"model": 0, "lm_head": "cpu"}
    loader = _loader(dict(custom))
    ModelLoader._map_no_placement_params_to_cpu(loader)

    assert loader.model_kwargs["device_map"] == custom
