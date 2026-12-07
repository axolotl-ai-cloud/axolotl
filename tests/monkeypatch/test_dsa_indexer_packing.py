"""Packed documents stay apart in the stock DSA-indexer models through cu_seq_lens."""

import pytest
import torch
from transformers import AutoConfig, AutoModel

from axolotl.monkeypatch.multipack import validate_cu_seq_lens_packing
from axolotl.utils.collators import BatchSamplerDataCollatorForSeq2Seq
from axolotl.utils.dict import DictDefault

LEN_A, LEN_B = 12, 10


class _Tokenizer:
    padding_side = "right"

    @staticmethod
    def pad(features, **kwargs):
        return {
            key: torch.tensor([feature[key] for feature in features])
            for key in features[0]
        }


def _tiny_model(model_type, attn_implementation):
    config = AutoConfig.for_model(
        model_type,
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=64,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=16,
        index_topk=4,
        index_head_dim=16,
        index_n_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
    )
    return AutoModel.from_config(config, attn_implementation=attn_implementation)


def _packed_batch(doc_a, doc_b):
    """The packing collator's batch for one row holding [doc_a | doc_b], mask dropped."""
    collator = BatchSamplerDataCollatorForSeq2Seq(
        _Tokenizer(), return_tensors="pt", emit_fa_varlen_kwargs=True
    )
    docs = [
        {"input_ids": doc, "position_ids": list(range(len(doc)))}
        for doc in (doc_a, doc_b)
    ]
    batch = collator([docs])
    batch.pop("labels", None)
    return batch


@pytest.mark.parametrize("model_type", ["mistral_large4_text", "glm_moe_dsa"])
@pytest.mark.parametrize("attn_implementation", ["sdpa", "eager"])
def test_packed_document_ignores_the_document_before_it(
    model_type, attn_implementation
):
    torch.manual_seed(0)
    model = _tiny_model(model_type, attn_implementation).float().eval()
    doc_a, other_a, doc_b = (
        torch.randint(1, 128, (n,)).tolist() for n in (LEN_A, LEN_A, LEN_B)
    )

    with torch.no_grad():
        outs = [
            model(**_packed_batch(a, doc_b), use_cache=False).last_hidden_state[
                0, LEN_A:
            ]
            for a in (doc_a, other_a)
        ]

    torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"micro_batch_size": 2, "sample_packing": True},
        {"eval_batch_size": 2, "eval_sample_packing": True},
    ],
)
def test_packed_rows_beyond_one_are_refused(cfg_kwargs):
    cfg = DictDefault(model_config_type="mistral_large4", **cfg_kwargs)
    with pytest.raises(ValueError, match="batch_size: 1"):
        validate_cu_seq_lens_packing(cfg)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"model_config_type": "mistral_large4", "micro_batch_size": 1},
        {"model_config_type": "mistral_large4", "sample_packing": False},
        {"model_config_type": "glm_moe_dsa", "use_glm_dsa_kernels": True},
        {"model_config_type": "deepseek_v3"},
    ],
)
def test_single_row_kernel_and_other_models_pass(cfg_kwargs):
    cfg = DictDefault({"sample_packing": True, "micro_batch_size": 2, **cfg_kwargs})
    validate_cu_seq_lens_packing(cfg)
