"""Axolotl's copy of ``ParallelismConfig._validate_accelerator``."""

from types import SimpleNamespace

import pytest
from accelerate import DistributedType

from axolotl.monkeypatch.accelerate.parallelism_config import _validate_accelerator


def _config(dp_shard_cp_dim_names, **sizes):
    sizes = {"dp_replicate": 1, "dp_shard": 1, "tp": 1, "cp": 1, "sp": 1, **sizes}
    total = 1
    for size in sizes.values():
        total *= size
    return SimpleNamespace(
        _sizes=sizes,
        total_size=total,
        sp_backend="torch",
        sp_size=1,
        cp_size=sizes["cp"],
        dp_shard_size=sizes["dp_shard"],
        tp_size=sizes["tp"],
        ep_enabled=sizes.get("ep", 1) > 1,
        dp_shard_cp_dim_names=dp_shard_cp_dim_names,
    )


def _accelerator(is_fsdp2, world=4):
    return SimpleNamespace(
        multi_device=True,
        num_processes=world,
        is_fsdp2=is_fsdp2,
        is_main_process=True,
        distributed_type=DistributedType.FSDP
        if is_fsdp2
        else DistributedType.MULTI_GPU,
    )


@pytest.mark.parametrize(
    "sizes", [{"tp": 4}, {"dp_replicate": 4}], ids=["tp_is_world", "replicate_is_world"]
)
def test_fsdp2_without_a_shard_dim_is_rejected(sizes):
    with pytest.raises(ValueError, match="no dimension for FSDP to shard across"):
        _validate_accelerator(_config([], **sizes), _accelerator(is_fsdp2=True))


@pytest.mark.parametrize(
    "names,sizes",
    [
        (["dp_shard"], {"dp_shard": 4}),
        (["cp"], {"cp": 4}),
        # EP regroups the dp_shard ranks: accelerate's dp_shard_size stays 1
        (["ep"], {"ep": 4}),
        (["ep", "cp"], {"ep": 2, "cp": 2}),
    ],
    ids=["dp_shard", "cp", "ep", "ep_cp"],
)
def test_fsdp2_with_a_shard_dim_passes(names, sizes):
    _validate_accelerator(_config(names, **sizes), _accelerator(is_fsdp2=True))


def test_non_fsdp_layouts_are_not_checked():
    # DDP replicas, and CP standalone (patched is_fsdp2 is falsy without an fsdp_plugin)
    _validate_accelerator(_config([], dp_replicate=4), _accelerator(is_fsdp2=False))
    _validate_accelerator(_config(["cp"], cp=4), _accelerator(is_fsdp2=None))
