"""TRL prepares reference, teacher and reward models with ``prepare_fsdp``, which its
trainers bind at import; every binding must reach Axolotl's FSDP2 path, and under FSDP2
the models must be sharded per layer and frozen, so their root reshards after forward."""

import copy
import subprocess  # nosec B404
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_BINDING_CHECK = """
import importlib
import sys

import trl.models.utils

from axolotl.monkeypatch.trainer import trl as trl_patch

original = trl.models.utils.prepare_fsdp
order, users = sys.argv[1], sys.argv[2:]
if order == "before":
    for name in users:
        importlib.import_module(name)
    trl_patch.patch_trl_prepare_fsdp2()
else:
    trl_patch.patch_trl_prepare_fsdp2()
    for name in users:
        importlib.import_module(name)
    # the reference model's load applies the patch again
    trl_patch.patch_trl_prepare_fsdp2()

stale = [
    f"{name}.{attr}"
    for name, module in list(sys.modules.items())
    if module is not None and name.partition(".")[0] == "trl"
    for attr, value in vars(module).items()
    if value is original
]
assert not stale, stale
unpatched = [
    name for name in users if sys.modules[name].prepare_fsdp is not trl_patch.prepare_fsdp
]
assert not unpatched, unpatched
from trl.models import prepare_fsdp

assert prepare_fsdp is trl_patch.prepare_fsdp
"""


def _trl_prepare_fsdp_users() -> list[str]:
    import trl

    root = Path(trl.__file__).parent
    users = {
        ".".join(path.relative_to(root.parent).with_suffix("").parts)
        for path in root.rglob("*.py")
        if "prepare_fsdp(" in path.read_text(encoding="utf-8")
    }
    return sorted(users - {"trl.models.utils"})


@pytest.mark.parametrize("trainers_imported", ["before", "after"])
def test_every_trl_binding_resolves_to_axolotl(trainers_imported):
    users = _trl_prepare_fsdp_users()
    assert {
        "trl.trainer.dpo_trainer",
        "trl.trainer.grpo_trainer",
        "trl.trainer.kto_trainer",
        "trl.trainer.rloo_trainer",
    } <= set(users)
    # a fresh interpreter, so the import order is the one under test
    subprocess.run(  # nosec B603
        [sys.executable, "-c", _BINDING_CHECK, trainers_imported, *users],
        check=True,
    )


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
