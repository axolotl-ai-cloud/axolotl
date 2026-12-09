"""Parity of the fused DSV4 RoPE against transformers' ``apply_rotary_pos_emb`` in both
layouts the model calls it with: [B, H, S, D] (``unsqueeze_dim=1``) and [B, S, H, D]
(``unsqueeze_dim=2``), forward and input grad, including the pre-negated ``sin`` of the
attention output's inverse rotation."""

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@pytest.mark.parametrize("negate_sin", [False, True], ids=["rope", "inverse"])
@pytest.mark.parametrize("unsqueeze_dim", [1, 2])
def test_rope_matches_reference(unsqueeze_dim, negate_sin):
    mod = pytest.importorskip("transformers.models.deepseek_v4.modeling_deepseek_v4")
    from axolotl.integrations.kernels.libs.dsv4.patch import _rope

    torch.manual_seed(0)
    batch, heads, seq, dim, rope_dim = 2, 8, 96, 128, 64
    shape = (batch, heads, seq, dim) if unsqueeze_dim == 1 else (batch, seq, heads, dim)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    half = torch.randn(batch, seq, rope_dim // 2, device="cuda")
    cos = half.cos().repeat_interleave(2, -1)
    sin = half.sin().repeat_interleave(2, -1)
    if negate_sin:
        sin = -sin

    x_ref = x.clone().requires_grad_()
    x_ker = x.clone().requires_grad_()
    expected = mod.apply_rotary_pos_emb(x_ref, cos, sin, unsqueeze_dim=unsqueeze_dim)
    actual = _rope(x_ker, cos, sin, unsqueeze_dim=unsqueeze_dim)
    grad = torch.randn_like(expected)
    expected.backward(grad)
    actual.backward(grad)

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_ker.grad, x_ref.grad, rtol=2e-2, atol=2e-2)
