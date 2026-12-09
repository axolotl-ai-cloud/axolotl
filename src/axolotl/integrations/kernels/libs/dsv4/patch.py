"""Monkeypatch DeepSeek-V4 to use the fused Triton training kernels.

V4 ships eager-only attention (head_dim 512 > FlashAttention's cap, plus a per-head sink
and an in-block compressor KV-concat). This registers a custom attention backend that
routes sliding-attention layers to ``sliding_attn`` and CSA/HCA layers to
``csa_attn`` (splitting the eager-combined ``[sliding | compressed]`` KV and
``[sliding_mask | block_bias]`` mask back apart), and swaps the interleaved partial-RoPE
and the mHC HyperConnection for their fused kernels. o_a_proj stays on cuBLAS (a fused
grouped GEMM doesn't beat it).

Kernels assume ``attention_dropout == 0`` (the V4 default).
"""

from axolotl.utils.logging import get_logger

from .attention import sliding_attn
from .attention_csa import csa_attn
from .indexer import indexer_scores
from .mhc import hyperconnection_forward
from .rope import apply_rotary_pos_emb_triton

LOG = get_logger(__name__)


def _dsv4_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling=None,
    dropout=0.0,
    sliding_window=None,
    s_aux=None,
    **kwargs,
):
    """Drop-in for ``eager_attention_forward``. ``query`` [B,H,S,D]; ``key``/``value``
    [B,1,KV,D] (shared MQA); ``s_aux`` = per-head sinks; ``attention_mask`` is the
    eager-built [sliding | block_bias] mask. Returns (attn_output [B,S,H,D], None).

    Patched onto the module's ``eager_attention_forward`` (V4's default backend) so the
    mask — and thus the compressor's ``block_bias`` — is still built and handed to us."""
    B, H, S, D = query.shape
    KV = key.shape[2]
    if scaling is None:
        scaling = D**-0.5
    window = sliding_window if sliding_window is not None else module.sliding_window

    if KV == S:  # sliding-attention layer (no compressor entries)
        out = sliding_attn(query, key, value, s_aux, scaling, window)
    else:  # CSA / HCA: keys are [sliding (S) | compressed (KV-S)], mask carries block_bias
        kv_slide = key[:, :, :S]
        kv_comp = key[:, :, S:]
        block_bias = attention_mask[..., S:]
        out = csa_attn(query, kv_slide, kv_comp, block_bias, s_aux, scaling, window)
    return out.transpose(1, 2).contiguous(), None


def _indexer_scorer_forward(self, q, compressed_kv, hidden_states):
    """Fused DeepseekV4IndexerScorer: never materializes the [B,S,H,T] fp32 score
    tensor (H=64 index heads). Output feeds only topk().indices, so no grad needed."""
    weights = self.weights_proj(hidden_states).float() * self.weights_scaling  # [B,S,H]
    return indexer_scores(q, compressed_kv, weights, self.softmax_scale)


def _hyperconnection_forward(self, hidden_streams):
    return hyperconnection_forward(
        hidden_streams,
        self.input_norm,
        self.fn,
        self.base,
        self.scale,
        self.hc_mult,
        self.hc_sinkhorn_iters,
        self.hc_eps,
        post_mult=2.0,
    )


def patch_deepseek_v4_kernels():
    """Patch the eager attention backend + RoPE + HyperConnection. Idempotent.

    V4 stays on ``_attn_implementation='eager'`` (head_dim 512 bans the real flash
    backends), so transformers still builds the mask and cats the compressor's
    ``block_bias`` — we just replace the eager kernel itself."""
    from transformers.models.deepseek_v4 import modeling_deepseek_v4 as mod

    def _rope(x, cos, sin, unsqueeze_dim=1):
        # transformers repeat-interleaves the tables; the kernel takes one entry per pair
        return apply_rotary_pos_emb_triton(
            x, cos[..., ::2], sin[..., ::2], unsqueeze_dim
        )

    mod.eager_attention_forward = _dsv4_attention
    mod.apply_rotary_pos_emb = _rope
    mod.DeepseekV4HyperConnection.forward = _hyperconnection_forward
    mod.DeepseekV4IndexerScorer.forward = _indexer_scorer_forward
    LOG.info(
        "Patched DeepSeek-V4 with fused Triton kernels (attention/rope/mHC/indexer scorer)"
    )
