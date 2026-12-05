"""Tensor parallelism on an MoE model warns that the routed experts stay replicated."""

import logging
import socket

import pytest
import torch


def _tiny_qwen3_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
    )
    torch.manual_seed(0)
    return Qwen3MoeForCausalLM(config)


def test_plain_experts_warn(caplog):
    from axolotl.loaders.model import warn_replicated_experts_under_tp

    with caplog.at_level(logging.WARNING, logger="axolotl.loaders.model"):
        assert warn_replicated_experts_under_tp(_tiny_qwen3_moe(), 2)
    assert "Qwen3MoeExperts" in caplog.text
    assert "expert_parallel_size" in caplog.text


def test_dense_model_does_not_warn():
    from transformers import LlamaConfig, LlamaForCausalLM

    from axolotl.loaders.model import warn_replicated_experts_under_tp

    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
        )
    )
    assert not warn_replicated_experts_under_tp(model, 2)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _tp_worker(rank, world_size, port, path, results):
    import os

    import torch.distributed as dist
    from transformers import AutoModelForCausalLM

    from axolotl.loaders.model import warn_replicated_experts_under_tp

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_RANK=str(rank),
    )
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32, use_kernels=False, tp_plan="auto"
        )
        ids = torch.arange(24).reshape(2, 12) % 64
        loss = model(input_ids=ids, labels=ids).loss.item()
        results[rank] = (warn_replicated_experts_under_tp(model, world_size), loss)
    finally:
        dist.destroy_process_group()


@pytest.mark.distributed_cpu
def test_tp_load_keeps_experts_whole_and_results_equal(tmp_path):
    import torch.multiprocessing as mp

    model = _tiny_qwen3_moe()
    model.save_pretrained(tmp_path)
    ids = torch.arange(24).reshape(2, 12) % 64
    with torch.no_grad():
        expected = model(input_ids=ids, labels=ids).loss.item()

    results = mp.Manager().dict()
    mp.spawn(
        _tp_worker, args=(2, _free_port(), str(tmp_path), results), nprocs=2, join=True
    )

    for rank in range(2):
        warned, loss = results[rank]
        assert warned
        assert loss == pytest.approx(expected, abs=1e-5)
