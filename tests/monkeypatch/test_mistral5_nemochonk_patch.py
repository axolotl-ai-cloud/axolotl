"""Tests for the Mistral 5 (NemoChonk) Gated DeltaProduct and sample-packing monkeypatch."""

import pytest
import torch
import torch.nn.functional as F

modeling = pytest.importorskip(
    "transformers.models.mistral5_nemochonk.modeling_mistral5_nemochonk"
)

from transformers.models.mistral5_nemochonk.configuration_mistral5_nemochonk import (  # noqa: E402
    Mistral5NemochonkConfig,
)

from axolotl.monkeypatch.models.mistral5_nemochonk import (  # noqa: E402
    conversion_mapping,
    modeling as patch_module,
)

ROWS = [[7, 11, 5], [9, 14]]


def _torch_reference(dispatcher):
    """Unwrap a transformers hub-kernel ``Func`` back to its torch implementation."""
    if not hasattr(type(dispatcher), "forward"):
        return dispatcher  # `kernels` is not installed
    (cell,) = type(dispatcher).forward.__closure__
    return cell.cell_contents.__wrapped__


def _segments(cu_seqlens, total):
    bounds = [0, total] if cu_seqlens is None else cu_seqlens.tolist()
    return list(zip(bounds[:-1], bounds[1:], strict=False))


def _reference_conv(x, weight, bias, activation, cu_seqlens):
    """fla causal_conv1d semantics: depthwise causal conv restarting at each segment."""
    outs = []
    for start, end in _segments(cu_seqlens, x.shape[1]):
        seg = x[:, start:end].transpose(1, 2)
        out = F.conv1d(
            seg,
            weight.unsqueeze(1),
            bias,
            padding=weight.shape[-1] - 1,
            groups=weight.shape[0],
        )[..., : end - start]
        outs.append(F.silu(out) if activation else out)
    return torch.cat(outs, dim=-1).transpose(1, 2), None


def _reference_delta_product(
    q, k, v, g, beta, num_householder, use_qk_l2norm_in_kernel, cu_seqlens
):
    """fla's naive_recurrent_gated_delta_product, per segment."""
    assert use_qk_l2norm_in_kernel
    dtype, compute = q.dtype, torch.promote_types(q.dtype, torch.float32)
    # fla's in-kernel l2norm: x * rsqrt(sum(x^2) + 1e-6)
    q, k = (
        x.to(compute) * (x.to(compute).square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        for x in (q, k)
    )
    v, beta = v.to(compute), beta.to(compute)
    batch, _, heads, head_k = q.shape
    out = q.new_zeros(*q.shape[:3], v.shape[-1])
    for start, end in _segments(cu_seqlens, q.shape[1]):
        state = q.new_zeros(batch, heads, head_k, v.shape[-1])
        for t in range(start, end):
            state = state * g[:, t].exp()[..., None, None]
            for j in range(num_householder):
                i = t * num_householder + j
                k_i = k[:, i]
                delta = v[:, i] - (state * k_i[..., None]).sum(-2)
                state = (
                    state
                    + delta.unsqueeze(-2) * k_i[..., None] * beta[:, i, :, None, None]
                )
            out[:, t] = (state * (q[:, t] * head_k**-0.5)[..., None]).sum(-2)
    return out.to(dtype), None


@pytest.fixture(autouse=True)
def _cpu_kernels(monkeypatch):
    # fla's kernels need a GPU, and transformers resolves its own hub kernels without a device check
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        monkeypatch.setattr(modeling, name, _torch_reference(getattr(modeling, name)))
    monkeypatch.setattr(
        patch_module,
        "_kernels_for",
        lambda hidden_states: (_reference_conv, _reference_delta_product),
    )


@pytest.fixture
def patch_packing():
    unpatch = []

    def apply():
        unpatch.append(patch_module.patch_mistral5_nemochonk_modeling(packing=True))

    yield apply
    for fn in unpatch:
        fn()


def _model(linear_num_key_heads=2):
    torch.manual_seed(0)
    config = Mistral5NemochonkConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "num_hidden_layers": 12,
            "num_attention_heads": 2,
            "head_dim": 16,
            "intermediate_size": 32,
            "moe_intermediate_size": 16,
            "moe_latent_size": 16,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "linear_num_key_heads": linear_num_key_heads,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "index_n_heads": 2,
            "index_head_dim": 8,
            # small enough that the indexer actually drops keys within each document
            "index_topk": 4,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "head_dim": 8,
        },
    )
    config._attn_implementation = "sdpa"
    # grouped_mm has no float64 kernel
    config.text_config._experts_implementation = "eager"
    return modeling.Mistral5NemochonkForConditionalGeneration(config).eval()


@pytest.mark.parametrize("linear_num_key_heads", [2, 1])
def test_fla_path_matches_upstream_gated_delta_product(
    patch_packing, linear_num_key_heads
):
    model = _model(linear_num_key_heads)
    layer = model.model.language_model.layers[0].self_attn
    assert isinstance(layer, modeling.Mistral5NemochonkTextGatedDeltaProduct)
    hidden_states = torch.randn(2, 13, 32)
    with torch.no_grad():
        expected = layer(hidden_states)
        patch_packing()
        actual = layer(hidden_states)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_packed_rows_match_unpacked_documents(patch_packing):
    # float64 keeps the comparison tight enough to catch leakage through the small GDP outputs
    model = _model().double()
    seq_len = sum(ROWS[0])
    assert all(sum(row) == seq_len for row in ROWS)
    docs = [[torch.randint(0, 128, (n,)) for n in row] for row in ROWS]
    with torch.no_grad():
        expected = torch.stack(
            [
                torch.cat([model(input_ids=d[None]).logits[0] for d in row])
                for row in docs
            ]
        )
        patch_packing()
        input_ids = torch.stack([torch.cat(row) for row in docs])
        position_ids = torch.stack(
            [torch.cat([torch.arange(n) for n in row]) for row in ROWS]
        )
        actual = model(input_ids=input_ids, position_ids=position_ids).logits
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-7)


def test_packed_hidden_states_keep_batch_shape(patch_packing):
    model = _model()
    patch_packing()
    seq_len = sum(ROWS[0])
    position_ids = torch.stack(
        [torch.cat([torch.arange(n) for n in row]) for row in ROWS]
    )
    with torch.no_grad():
        outputs = model(
            input_ids=torch.randint(0, 128, (len(ROWS), seq_len)),
            position_ids=position_ids,
            output_hidden_states=True,
        )
    assert all(h.shape[:2] == (len(ROWS), seq_len) for h in outputs.hidden_states)


def test_packed_rows_without_fla_raise(patch_packing, monkeypatch):
    monkeypatch.setattr(patch_module, "_kernels_for", lambda hidden_states: None)
    model = _model()
    patch_packing()
    position_ids = torch.cat([torch.arange(n) for n in ROWS[0]])[None]
    with pytest.raises(RuntimeError, match="flash-linear-attention"):
        model(
            input_ids=torch.randint(0, 128, (1, sum(ROWS[0]))),
            position_ids=position_ids,
        )


def test_unpacked_rows_keep_the_batched_path(patch_packing, monkeypatch):
    model = _model()
    patch_packing()
    monkeypatch.setattr(patch_module, "get_cu_seqlens", lambda position_ids: 1 / 0)
    with torch.no_grad():
        model(
            input_ids=torch.randint(0, 128, (2, 5)),
            position_ids=torch.arange(5).expand(2, -1),
        )


def test_unpacked_row_has_no_cu_seqlens():
    assert patch_module.get_cu_seqlens(torch.arange(9)[None]) is None


FP4_E2M1 = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
)


def test_dequantize_loads_stacked_fp4_experts(tmp_path):
    """The transformers-format checkpoint layout: stacked packed-FP4 experts, FP8 linears."""
    import json

    from safetensors.torch import save_file
    from transformers import FineGrainedFP8Config

    model = _model()
    model.config.text_config.moe_latent_size = 32
    model.config.text_config.moe_intermediate_size = 64
    model = modeling.Mistral5NemochonkForConditionalGeneration(model.config)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    expected = {}
    for key in list(state):
        if key.endswith(("mlp.experts.up_proj", "mlp.experts.down_proj")):
            codes = torch.randint(0, 16, state[key].shape, dtype=torch.uint8)
            exponents = torch.randint(
                -2, 3, (*state[key].shape[:-1], state[key].shape[-1] // 32)
            )
            expected[key] = (
                FP4_E2M1[codes.long()] * exponents.repeat_interleave(32, -1).exp2()
            )
            state[key] = (codes[..., 0::2] | (codes[..., 1::2] << 4)).view(torch.int8)
            state[f"{key}_scale_inv"] = (
                exponents.float().exp2().to(torch.float8_e8m0fnu)
            )
        elif key.endswith("self_attn.q_proj.weight"):
            fp8 = torch.randn_like(state[key]).to(torch.float8_e4m3fn)
            expected[key] = fp8.float() * 2.0
            state[key] = fp8
            state[f"{key}_scale_inv"] = torch.full(
                (state[key].shape[0], state[key].shape[1] // 32), 2.0
            ).to(torch.float8_e8m0fnu)
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    config = model.config.to_dict()
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "expert_dtype": "fp4",
        "scale_fmt": "ue8m0",
        "weight_block_size": [1, 32],
    }
    (tmp_path / "config.json").write_text(json.dumps(config))

    conversion_mapping.register_mistral5_expert_dequantize(True)
    try:
        loaded = modeling.Mistral5NemochonkForConditionalGeneration.from_pretrained(
            tmp_path,
            quantization_config=FineGrainedFP8Config(dequantize=True),
            dtype=torch.float32,
        )
    finally:
        conversion_mapping.register_mistral5_expert_dequantize(False)
    loaded_state = loaded.state_dict()
    assert not [k for k in loaded_state if k.endswith("_scale_inv")]
    for key, value in expected.items():
        torch.testing.assert_close(loaded_state[key], value)
