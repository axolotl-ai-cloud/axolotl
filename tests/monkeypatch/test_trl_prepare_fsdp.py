"""TRL prepares reference, teacher and reward models with ``prepare_fsdp``; under FSDP2
they must be sharded per layer and frozen, so their root reshards after forward."""

import copy
from types import SimpleNamespace

import pytest
import torch


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            attn_implementation="sdpa",
        )
    )


@pytest.fixture
def single_rank_gloo(tmp_path, monkeypatch):
    import torch.distributed as dist
    from accelerate import PartialState

    from axolotl.utils import distributed as axolotl_distributed

    for key, value in {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"}.items():
        monkeypatch.setenv(key, value)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1
    )
    axolotl_distributed.distributed_state = None
    PartialState._reset_state()
    try:
        PartialState(cpu=True)
        yield
    finally:
        dist.destroy_process_group()
        PartialState._reset_state()
        axolotl_distributed.distributed_state = None


@pytest.mark.parametrize("cpu_ram_efficient_loading", [False, True])
def test_reference_model_is_sharded_per_layer_and_frozen(
    single_rank_gloo, cpu_ram_efficient_loading
):
    from accelerate import FullyShardedDataParallelPlugin
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    from axolotl.monkeypatch.trainer.trl import prepare_fsdp

    # handed over as TRL's trainers do: trainable and in train mode
    ref_model = _tiny_llama().train()
    input_ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        expected = copy.deepcopy(ref_model).eval()(input_ids=input_ids).logits

    plugin = FullyShardedDataParallelPlugin(
        fsdp_version=2,
        auto_wrap_policy="TRANSFORMER_BASED_WRAP",
        transformer_cls_names_to_wrap=["LlamaDecoderLayer"],
        reshard_after_forward=True,
    )
    plugin.cpu_ram_efficient_loading = cpu_ram_efficient_loading
    accelerator = SimpleNamespace(
        device=torch.device("cpu"),
        is_main_process=True,
        state=SimpleNamespace(
            fsdp_plugin=plugin,
            device_mesh=init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",)),
            parallelism_config=SimpleNamespace(fsdp_dim_names=("dp_shard",)),
        ),
    )

    ref_model = prepare_fsdp(ref_model, accelerator)

    assert isinstance(ref_model, FSDPModule)
    layers = [m for m in ref_model.modules() if isinstance(m, LlamaDecoderLayer)]
    assert layers and all(isinstance(layer, FSDPModule) for layer in layers)
    assert not ref_model.training
    assert not any(param.requires_grad for param in ref_model.parameters())

    with torch.no_grad():
        logits = ref_model(input_ids=input_ids).logits
    torch.testing.assert_close(logits, expected)
    # the root (embedding, head, final norm) resharded after forward
    assert all(isinstance(param, DTensor) for param in ref_model.parameters())
