"""GPU check: `use_kernels: true` swaps RMSNorm for liger's hub kernel, RoPE for
kernels-community/rotary and SiLU for kernels-community/activation in training. With Axolotl's RoPE/norm patches on top, the
kernelized model must still match the plain one on packed rows."""

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def _llama(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    return tmp_path


def _qwen3(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    torch.manual_seed(0)
    Qwen3ForCausalLM(config).save_pretrained(tmp_path)
    return tmp_path


def _liger_llama(monkeypatch):
    pytest.importorskip("liger_kernel")
    from liger_kernel.transformers import apply_liger_kernel_to_llama
    from transformers.models.llama import modeling_llama

    for name in ("apply_rotary_pos_emb", "LlamaRMSNorm"):
        monkeypatch.setattr(modeling_llama, name, getattr(modeling_llama, name))
    apply_liger_kernel_to_llama(
        rope=True,
        rms_norm=True,
        swiglu=False,
        cross_entropy=False,
        fused_linear_cross_entropy=False,
    )


def _fused_qwen3(monkeypatch):
    pytest.importorskip("triton")
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

    from axolotl.monkeypatch.models.qwen3.fused_attn import patch_qwen3_fused_attn

    monkeypatch.setattr(Qwen3Attention, "forward", Qwen3Attention.forward)
    monkeypatch.setattr(
        Qwen3Attention, "_axolotl_fused_attn_patched", False, raising=False
    )
    patch_qwen3_fused_attn()


CASES = {
    "llama": (_llama, None),
    "llama-liger-rope-rmsnorm": (_llama, _liger_llama),
    "qwen3-fused-attn": (_qwen3, _fused_qwen3),
}


def _run(path, use_kernels):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, use_kernels=use_kernels
    ).cuda()
    model.train()
    torch.manual_seed(1)
    ids = torch.randint(0, 128, (1, 24), device="cuda")
    # two packed documents
    position_ids = torch.cat([torch.arange(10), torch.arange(14)])[None].cuda()
    out = model(input_ids=ids, position_ids=position_ids, labels=ids, use_cache=False)
    out.loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    return model, out.logits.detach(), grads


def _hub_modules(model):
    # hub kernels load as private modules, e.g. `_activation_cuda_<hash>.layers`
    return {
        type(module).__name__
        for module in model.modules()
        if (getattr(module.forward, "__module__", "") or "").startswith("_")
    }


@pytest.mark.parametrize("case", CASES)
def test_kernelized_model_matches_plain(case, tmp_path, monkeypatch):
    build, patch = CASES[case]
    path = build(tmp_path)
    if patch is not None:
        patch(monkeypatch)

    plain, plain_logits, plain_grads = _run(path, use_kernels=False)
    kernelized, logits, grads = _run(path, use_kernels=True)

    assert kernelized.use_kernels and not plain.use_kernels
    assert not _hub_modules(plain)
    if case == "llama":
        # transformers 5.26 also maps the activation kernels in training
        assert {"LlamaRMSNorm", "SiLUActivation"} <= _hub_modules(kernelized)
    torch.testing.assert_close(logits, plain_logits, atol=2e-4, rtol=2e-4)
    for name, grad in plain_grads.items():
        torch.testing.assert_close(grads[name], grad, atol=2e-4, rtol=2e-3)
