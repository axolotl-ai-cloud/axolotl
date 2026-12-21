"""Sample packing and fla kernels for Mistral 5 (NemoChonk).

Packed rows carry only `position_ids`, so the text model derives `cu_seq_lens_q` and flattens
the batch into the single row that transformers' varlen indexer mask and fla's varlen kernels
expect. The Gated DeltaProduct runs fla's `chunk_gated_delta_product`; the upstream torch
recurrence ignores `cu_seq_lens_q`.
"""

import importlib
from functools import wraps
from typing import Optional

import torch
import torch.nn.functional as F
from transformers.integrations.accelerate import force_accelerate_hooks

from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)

MODULE_NAME = "transformers.models.mistral5_nemochonk.modeling_mistral5_nemochonk"

_ORIGINALS: dict[str, object] = {}


def _import_modeling():
    try:
        return importlib.import_module(MODULE_NAME)
    except ImportError:
        LOG.warning("mistral5_nemochonk not found in transformers, skipping patch")
        return None


def _load_fla():
    """(causal_conv1d, chunk_gated_delta_product), or None when flash-linear-attention is missing."""
    try:
        from fla.modules.causal_conv1d import causal_conv1d
        from fla.ops.gated_delta_product import chunk_gated_delta_product
    except ImportError:
        return None
    return causal_conv1d, chunk_gated_delta_product


_FLA_KERNELS = None


def _kernels_for(hidden_states: torch.Tensor):
    """fla's (conv, delta product) kernels when they can run on these inputs, else None."""
    global _FLA_KERNELS
    if not hidden_states.is_cuda or hidden_states.dtype == torch.float32:
        return None
    if _FLA_KERNELS is None:
        _FLA_KERNELS = _load_fla() or ()
    return _FLA_KERNELS or None


def get_cu_seqlens(position_ids: torch.Tensor) -> Optional[torch.Tensor]:
    """Cumulative sequence lengths over the flattened batch, or None for a single sequence.

    Adapted from transformers.modeling_flash_attention_utils.prepare_fa_kwargs_from_position_ids.
    """
    tensor_kwargs = {"dtype": torch.int32, "device": position_ids.device}
    position_ids = position_ids.reshape(-1)
    indices_q = (position_ids == position_ids.min()).nonzero().view(-1)
    if indices_q.numel() < 2:
        return None
    return torch.cat(
        (
            indices_q.to(**tensor_kwargs),
            torch.tensor(position_ids.size(), **tensor_kwargs),
        )
    )


def _make_text_model_forward(original):
    """Run packed rows as one flattened varlen row carrying `cu_seq_lens_q`."""

    @wraps(original)
    def patched_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        inputs = input_ids if input_ids is not None else inputs_embeds
        packed = (
            cache is None
            and inputs is not None
            and position_ids is not None
            and position_ids.numel() == inputs.shape[0] * inputs.shape[1]
            and (
                attention_mask is None
                or (
                    isinstance(attention_mask, torch.Tensor)
                    and attention_mask.ndim == 2
                    # all-ones, or the multipack collator's per-sample segment ids
                    and bool(attention_mask.all() or attention_mask.max() > 1)
                )
            )
        )
        cu_seqlens = kwargs.get("cu_seq_lens_q")
        if packed and cu_seqlens is None:
            # rows that each hold one sequence keep the stock (batched, cacheable) path
            position_ids = position_ids.reshape(inputs.shape[:2])
            if bool((position_ids[:, 1:] <= position_ids[:, :-1]).any()):
                cu_seqlens = get_cu_seqlens(position_ids)
        if not packed or cu_seqlens is None:
            return original(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        batch_size, seq_len = inputs.shape[:2]
        if input_ids is not None:
            input_ids = input_ids.reshape(1, -1)
        if inputs_embeds is not None:
            inputs_embeds = inputs_embeds.reshape(1, batch_size * seq_len, -1)
        kwargs["cu_seq_lens_q"] = cu_seqlens
        outputs = original(
            self,
            input_ids=input_ids,
            attention_mask=None,
            position_ids=position_ids.reshape(1, -1),
            cache=None,
            inputs_embeds=inputs_embeds,
            # a cache would take the non-varlen recurrence
            use_cache=False,
            **kwargs,
        )
        outputs.last_hidden_state = outputs.last_hidden_state.reshape(
            batch_size, seq_len, -1
        )
        if outputs.hidden_states is not None:
            outputs.hidden_states = tuple(
                hidden.reshape(batch_size, seq_len, *hidden.shape[2:])
                for hidden in outputs.hidden_states
            )
        return outputs

    return patched_forward


@force_accelerate_hooks("conv1d")
def _fla_gated_delta_product(
    self, module, hidden_states, attention_mask, cu_seqlens, kernels
):
    """Upstream Gated DeltaProduct forward on fla's kernels, without a cache."""
    causal_conv1d, chunk_gated_delta_product = kernels
    hidden_states = module.apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape
    num_householder = self.num_householder

    def flatten(tensor):
        # fla's varlen kernels treat the whole batch as one sequence
        if cu_seqlens is None:
            return tensor
        return tensor.reshape(1, -1, *tensor.shape[2:])

    mixed_qkv, _ = causal_conv1d(
        x=flatten(self.in_proj_qkv(hidden_states)),
        weight=self.conv1d.weight.squeeze(1),
        bias=self.conv1d.bias,
        activation=self.activation,
        cu_seqlens=cu_seqlens,
    )
    mixed_qkv = mixed_qkv.reshape(batch_size, seq_len, -1)
    z = self.in_proj_z(hidden_states)
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)

    query, key, value = torch.split(
        mixed_qkv,
        [
            self.key_dim,
            num_householder * self.key_dim,
            num_householder * self.value_dim,
        ],
        dim=-1,
    )
    # fla interleaves the Householder updates per token: index t * num_householder + j
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, num_householder, self.head_k_dim)
    key = key.transpose(2, 3).reshape(
        batch_size, seq_len * num_householder, -1, self.head_k_dim
    )
    if self.num_v_heads != self.num_k_heads:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    value = value.reshape(batch_size, seq_len, -1, num_householder, self.head_v_dim)
    value = value.transpose(2, 3).reshape(
        batch_size, seq_len * num_householder, -1, self.head_v_dim
    )
    beta = b.float().sigmoid().to(query.dtype)
    beta = beta.reshape(batch_size, seq_len, -1, num_householder)
    beta = beta.transpose(2, 3).reshape(batch_size, seq_len * num_householder, -1)

    g = -self.A_log.exp() * F.softplus(a.float() + self.dt_bias)
    if self.decay_lower_bound is not None:
        g = g.clamp_min(self.decay_lower_bound)

    core_attn_out, _ = chunk_gated_delta_product(
        flatten(query),
        flatten(key),
        flatten(value),
        g=flatten(g),
        beta=flatten(beta),
        num_householder=num_householder,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )

    core_attn_out = core_attn_out.reshape(-1, self.value_dim)
    core_attn_out = self.norm(core_attn_out, z.reshape(-1, self.value_dim))
    return self.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))


def _make_gated_delta_product_forward(module, original):
    @wraps(original)
    def patched_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        cu_seqlens = kwargs.get("cu_seq_lens_q")
        kernels = _kernels_for(hidden_states) if cache is None else None
        if kernels is None:
            if cu_seqlens is not None:
                # the torch delta rule accepts cu_seqlens but ignores it, which would
                # silently mix state across packed samples
                raise RuntimeError(
                    "Packed sequences require flash-linear-attention on CUDA for the "
                    "Gated DeltaProduct layers. Install flash-linear-attention or "
                    "disable sample_packing."
                )
            return original(
                self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                **kwargs,
            )
        return _fla_gated_delta_product(
            self, module, hidden_states, attention_mask, cu_seqlens, kernels
        )

    return patched_forward


def patch_mistral5_nemochonk_modeling(*, packing: bool):
    """Route the Gated DeltaProduct through fla and, with `packing`, isolate packed samples."""
    modeling = _import_modeling()
    if modeling is None:
        return None

    gdp_cls = modeling.Mistral5NemochonkTextGatedDeltaProduct
    text_model_cls = modeling.Mistral5NemochonkTextModel
    if "gated_delta_product" not in _ORIGINALS:
        _ORIGINALS.update(gated_delta_product=gdp_cls.forward)
        gdp_cls.forward = _make_gated_delta_product_forward(
            modeling, _ORIGINALS["gated_delta_product"]
        )
    if packing and "text_model" not in _ORIGINALS:
        _ORIGINALS.update(text_model=text_model_cls.forward)
        text_model_cls.forward = _make_text_model_forward(_ORIGINALS["text_model"])

    LOG.info(f"Applied Mistral5Nemochonk patch (packing={packing})")

    def unpatch():
        if not _ORIGINALS:
            return
        gdp_cls.forward = _ORIGINALS["gated_delta_product"]
        if "text_model" in _ORIGINALS:
            text_model_cls.forward = _ORIGINALS["text_model"]
        _ORIGINALS.clear()

    return unpatch
