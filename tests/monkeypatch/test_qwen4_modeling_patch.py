"""Tests for the Qwen4 and Qwen4-MoE sample-packing monkeypatches."""

import importlib
import inspect

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

from axolotl.monkeypatch.models.qwen4_exp import (  # noqa: E402
    modeling as patch_module,
)

MODELS = {
    "qwen4": "Qwen4",
    "qwen4_moe": "Qwen4Moe",
}
HIDDEN = 32
DOC_LENS = [7, 11, 5]
MOE_KWARGS = {
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "ple_layer_ids": [2],
    "ple_embed_dim": HIDDEN,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 2003,
}


def _modeling(model_type):
    return importlib.import_module(
        f"transformers.models.{model_type}.modeling_{model_type}"
    )


def _torch_reference(dispatcher):
    """Unwrap a transformers hub-kernel ``Func`` back to its torch implementation."""
    forward = getattr(type(dispatcher), "forward", None)
    if forward is not None:
        dispatcher = inspect.getclosurevars(forward).nonlocals["func"]
    return getattr(dispatcher, "__wrapped__", dispatcher)


@pytest.fixture(name="model_type", params=sorted(MODELS))
def fixture_model_type(request, monkeypatch):
    """Keep the stock forward on torch: fla's kernels need a GPU."""
    modeling = _modeling(request.param)
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        monkeypatch.setattr(modeling, name, _torch_reference(getattr(modeling, name)))
    return request.param


def _patch(model_type):
    return patch_module.patch_qwen4_family_packing(
        _modeling(model_type).__name__, MODELS[model_type]
    )


def _text_model(model_type):
    modeling = _modeling(model_type)
    prefix = MODELS[model_type]
    kwargs = {
        "vocab_size": 512,
        "hidden_size": HIDDEN,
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
        "eos_token_id": 7,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 1.0,
        },
        "max_position_embeddings": 512,
    }
    if model_type == "qwen4_moe":
        kwargs.update(MOE_KWARGS)
    config = getattr(modeling, f"{prefix}TextConfig")(**kwargs)
    config._attn_implementation = "sdpa"

    torch.manual_seed(0)
    model = getattr(modeling, f"{prefix}TextModel")(config).eval()
    for param in model.parameters():
        if param.dim() >= 2:
            torch.nn.init.normal_(param, std=0.05)
    if model_type == "qwen4_moe":
        # upstream zero-inits the PLE conv; make it live so cross-document leakage shows
        torch.nn.init.normal_(model.layers[1].ple.conv1d.weight, std=0.5)
    return model


def _varlen_stubs(modeling):
    """Reference varlen kernels standing in for FLA: upstream torch ops, per segment."""

    def segments(cu_seqlens):
        return zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True)

    def causal_conv1d(x, weight, bias=None, activation=None, cu_seqlens=None):
        outputs = [
            modeling.causal_conv1d_fn(
                x[:, start:end].transpose(1, 2), weight, bias, activation=activation
            ).transpose(1, 2)
            for start, end in segments(cu_seqlens)
        ]
        return torch.cat(outputs, dim=1), None

    def chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=None,
    ):
        outputs = []
        last_state = None
        for start, end in segments(cu_seqlens):
            out, last_state = modeling.torch_chunk_gated_delta_rule(
                query[:, start:end],
                key[:, start:end],
                value[:, start:end],
                g=g[:, start:end],
                beta=beta[:, start:end],
                initial_state=None,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            outputs.append(out)
        return torch.cat(outputs, dim=1), last_state

    return causal_conv1d, chunk_gated_delta_rule


@pytest.fixture(name="packing_patch")
def fixture_packing_patch(model_type, monkeypatch):
    """Apply the packing patch with reference varlen kernels, then restore."""
    modeling = _modeling(model_type)
    monkeypatch.setattr(patch_module, "_load_fla", lambda: _varlen_stubs(modeling))
    unpatch = _patch(model_type)
    yield
    unpatch()


def _docs(seed=1):
    torch.manual_seed(seed)
    return [torch.randint(10, 500, (1, n)) for n in DOC_LENS]


def _positions(length):
    return torch.arange(length).view(1, -1)


def test_patch_and_unpatch(model_type):
    modeling = _modeling(model_type)
    prefix = MODELS[model_type]
    targets = [
        (getattr(modeling, f"{prefix}{suffix}"), attr)
        for _, suffix, attr in patch_module._PATCH_TARGETS
        if hasattr(modeling, f"{prefix}{suffix}")
    ]
    originals = [getattr(cls, attr) for cls, attr in targets]

    unpatch = _patch(model_type)
    assert all(
        getattr(cls, attr) is not original
        for (cls, attr), original in zip(targets, originals, strict=True)
    )
    assert _patch(model_type) is None, "patch should be idempotent"

    unpatch()
    assert [getattr(cls, attr) for cls, attr in targets] == originals


def test_unpacked_forward_is_unchanged(model_type, monkeypatch):
    """Without packed position_ids every patched path defers to the stock one."""
    model = _text_model(model_type)
    input_ids = torch.randint(10, 500, (1, 12))

    with torch.no_grad():
        stock = model(
            input_ids=input_ids, position_ids=_positions(12), use_cache=False
        ).last_hidden_state

    monkeypatch.setattr(
        patch_module, "_load_fla", lambda: _varlen_stubs(_modeling(model_type))
    )
    unpatch = _patch(model_type)
    try:
        with torch.no_grad():
            patched = model(
                input_ids=input_ids, position_ids=_positions(12), use_cache=False
            ).last_hidden_state
    finally:
        unpatch()

    assert torch.equal(patched, stock)


def test_packed_documents_are_isolated(model_type, packing_patch):
    """Every packed document reproduces its standalone forward and gradients."""
    model = _text_model(model_type)
    docs = _docs()

    packed = model(
        input_ids=torch.cat(docs, dim=1),
        position_ids=torch.cat([_positions(doc.shape[1]) for doc in docs], dim=1),
        use_cache=False,
    ).last_hidden_state
    probe = torch.randn_like(packed)
    (packed * probe).sum().backward()
    packed_grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)

    solo = torch.cat(
        [
            model(
                input_ids=doc, position_ids=_positions(doc.shape[1]), use_cache=False
            ).last_hidden_state
            for doc in docs
        ],
        dim=1,
    )
    (solo * probe).sum().backward()
    solo_grads = [p.grad for p in model.parameters() if p.grad is not None]

    assert torch.allclose(packed, solo, atol=1e-5)
    assert len(packed_grads) == len(solo_grads)
    for packed_grad, solo_grad in zip(packed_grads, solo_grads, strict=True):
        assert torch.allclose(packed_grad, solo_grad, rtol=1e-4, atol=1e-5)


def test_packed_rows_are_isolated_at_micro_batch_size_2(model_type, packing_patch):
    """QSA remaps document boundaries per row."""
    model = _text_model(model_type)
    torch.manual_seed(3)
    rows = [
        [torch.randint(10, 500, (1, n)) for n in lens]
        for lens in ([7, 11, 5], [4, 9, 10])
    ]

    with torch.no_grad():
        packed = model(
            input_ids=torch.cat([torch.cat(docs, dim=1) for docs in rows]),
            position_ids=torch.cat(
                [
                    torch.cat([_positions(d.shape[1]) for d in docs], dim=1)
                    for docs in rows
                ]
            ),
            use_cache=False,
        ).last_hidden_state
        solo = torch.cat(
            [
                torch.cat(
                    [
                        model(
                            input_ids=d,
                            position_ids=_positions(d.shape[1]),
                            use_cache=False,
                        ).last_hidden_state
                        for d in docs
                    ],
                    dim=1,
                )
                for docs in rows
            ]
        )

    assert torch.allclose(packed, solo, atol=1e-5)


def test_async_grpo_tree_attention_keeps_the_qsa_picks(
    model_type, packing_patch, monkeypatch
):
    """Async GRPO packs these models as chains under TRL's tree attention name."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    from axolotl.core.trainers.async_grpo.trainer import (
        TREE_ATTENTION,
        _qsa_tree_attention,
    )

    monkeypatch.setitem(
        AttentionInterface._global_mapping, TREE_ATTENTION, _qsa_tree_attention
    )
    monkeypatch.setitem(
        AttentionMaskInterface._global_mapping, TREE_ATTENTION, lambda **_: None
    )
    model = _text_model(model_type)
    torch.manual_seed(2)
    # longer than the indexer budget, so the picks drop keys
    docs = [torch.randint(10, 500, (1, n)) for n in (23, 17, 9)]

    with torch.no_grad():
        solo = torch.cat(
            [
                model(
                    input_ids=doc,
                    position_ids=_positions(doc.shape[1]),
                    use_cache=False,
                ).last_hidden_state
                for doc in docs
            ],
            dim=1,
        )
        model.config._attn_implementation = TREE_ATTENTION
        packed = model(
            input_ids=torch.cat(docs, dim=1),
            position_ids=torch.cat([_positions(doc.shape[1]) for doc in docs], dim=1),
            use_cache=False,
        ).last_hidden_state

    assert torch.allclose(packed, solo, atol=1e-5)
