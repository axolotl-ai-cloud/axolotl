"""The expert-parallel and ScatterMoE gate probes still judge the gate when
`use_kernels` has swapped `act_fn` for a CUDA-only hub kernel."""

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def _clamp_before(self, gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    gate = gate.clamp(max=self.limit)
    up = up.clamp(min=-self.limit, max=self.limit)
    return self.act_fn(gate) * up


def _clamp_after(self, gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    gate = self.act_fn(gate).clamp(max=self.limit)
    up = up.clamp(min=-self.limit, max=self.limit)
    return gate * up


@pytest.fixture(name="experts", scope="module")
def fixture_experts(tmp_path_factory):
    pytest.importorskip("kernels")
    from transformers import AutoModelForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    path = tmp_path_factory.mktemp("qwen3_moe")
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
    )
    torch.manual_seed(0)
    Qwen3MoeForCausalLM(config).save_pretrained(path)
    # kernelize picks kernels for the device the model loads on, so load onto the GPU
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, use_kernels=True, device_map="cuda"
    )
    model.train()
    experts = model.model.layers[0].mlp.experts
    # the premise: act_fn is a hub kernel that cannot run on CPU tensors
    assert experts.act_fn.forward.__module__.startswith("_")
    with pytest.raises((NotImplementedError, RuntimeError)):
        experts.act_fn(torch.randn(2, 4))
    return experts


def _with_gate(experts, apply_gate, limit):
    experts.__class__ = type(
        "ProbedExperts", (type(experts),), {"_apply_gate": apply_gate}
    )
    experts.limit = limit
    return experts


@pytest.fixture(name="restore")
def fixture_restore(experts):
    cls, limit = experts.__class__, getattr(experts, "limit", None)
    yield
    experts.__class__, experts.limit = cls, limit


def test_ep_probe_accepts_clamp_before(experts, restore):
    from axolotl.integrations.expert_parallel.plugin import ExpertParallelPlugin

    _with_gate(experts, _clamp_before, 4.0)
    assert ExpertParallelPlugin._expert_activation(experts) == ("silu", 4.0, None)


def test_ep_probe_refuses_clamp_after(experts, restore):
    from axolotl.integrations.expert_parallel.plugin import ExpertParallelPlugin

    _with_gate(experts, _clamp_after, 4.0)
    activation, _, reason = ExpertParallelPlugin._expert_activation(experts)
    assert activation == "custom" and "clamped gate" in reason


def test_scattermoe_probe_accepts_clamp_before(experts, restore):
    from axolotl.integrations.kernels.libs.scattermoe_lora.epilogue import (
        scattermoe_epilogue_mismatch,
    )

    _with_gate(experts, _clamp_before, 4.0)
    assert scattermoe_epilogue_mismatch(experts) is None


def test_scattermoe_probe_refuses_clamp_after(experts, restore):
    from axolotl.integrations.kernels.libs.scattermoe_lora.epilogue import (
        scattermoe_epilogue_mismatch,
    )

    _with_gate(experts, _clamp_after, 4.0)
    assert scattermoe_epilogue_mismatch(experts) is not None
