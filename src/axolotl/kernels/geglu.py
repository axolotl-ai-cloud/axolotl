"""Module for definition of GEGLU Triton kernels.

See "GLU Variants Improve Transformer" (https://arxiv.org/abs/2002.05202).

Credit to `unsloth` (https://unsloth.ai/) for inspiration for this implementation.
"""

import torch
import triton
import triton.language as tl

from axolotl.kernels.activation_layout import input_strides, strided_offsets
from axolotl.kernels.op_registry import register_kernel_op


@triton.jit
def _gelu_partial(gate, APPROXIMATE: tl.constexpr):
    """GELU(gate) / gate. The tanh form uses 0.5 * (1 + tanh(z)) == sigmoid(2 * z)."""
    if APPROXIMATE:
        inner = 0.7978845608028654 * (gate + 0.044715 * gate * gate * gate)
        partial = tl.sigmoid(2.0 * inner)
    else:
        partial = 0.5 * (tl.math.erf(tl.math.rsqrt(2.0) * gate) + 1.0)
    return partial


@triton.jit
def _geglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    APPROXIMATE: tl.constexpr,
    SHAPE: tl.constexpr = (),
    GATE_STRIDES: tl.constexpr = (),
    UP_STRIDES: tl.constexpr = (),
):
    """GEGLU forward kernel.

    Args:
        gate_ptr: Pointer to gate tensor [*, hidden_dim].
        up_ptr: Pointer to up-projection tensor [*, hidden_dim].
        out_ptr: Pointer to output tensor [*, hidden_dim].
        n_elements: Total number of elements in the input tensors.
        BLOCK_SIZE: Size of thread blocks for parallel computation.
        APPROXIMATE: Use the tanh approximation of GELU instead of the exact erf form.
    """
    block_idx = tl.program_id(0)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(
        gate_ptr + strided_offsets(offsets, SHAPE, GATE_STRIDES), mask=mask, other=0
    ).to(tl.float32)
    up = tl.load(
        up_ptr + strided_offsets(offsets, SHAPE, UP_STRIDES), mask=mask, other=0
    )

    # Compute activation in fp32 then convert back
    gelu_gate = _gelu_partial(gate, APPROXIMATE) * gate
    gelu_gate = gelu_gate.to(up.dtype)
    result = gelu_gate * up

    tl.store(out_ptr + offsets, result, mask=mask)


@register_kernel_op("geglu_fwd")
def geglu_forward(
    gate: torch.Tensor, up: torch.Tensor, approximate: bool = False
) -> torch.Tensor:
    """GEGLU forward pass.

    Args:
        gate: Input gate tensor of shape [..., hidden_dim].
        up: Up-projection tensor of shape [..., hidden_dim].
        approximate: Use the tanh approximation of GELU (`gelu_pytorch_tanh`).

    Returns:
        torch.Tensor: Output tensor of shape [..., hidden_dim].
    """
    if gate.shape != up.shape:
        raise ValueError(
            f"gate and up must have the same shape, got {gate.shape} and {up.shape}"
        )
    n_elements = gate.numel()
    out = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    if n_elements == 0:
        return out

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
    _geglu_fwd_kernel[grid](
        gate_ptr=gate,
        up_ptr=up,
        out_ptr=out,
        SHAPE=gate.shape,
        GATE_STRIDES=input_strides(gate),
        UP_STRIDES=input_strides(up),
        n_elements=n_elements,
        BLOCK_SIZE=1024,
        APPROXIMATE=approximate,
    )
    return out


@triton.jit
def _geglu_bwd_kernel(
    grad_out_ptr,
    gate_ptr,
    up_ptr,
    h_ptr,
    grad_gate_ptr,
    grad_up_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    APPROXIMATE: tl.constexpr,
    SHAPE: tl.constexpr = (),
    GRAD_STRIDES: tl.constexpr = (),
    GATE_STRIDES: tl.constexpr = (),
    UP_STRIDES: tl.constexpr = (),
):
    """GEGLU backward kernel with strided reads and contiguous writes.

    Args:
        grad_out_ptr: Pointer to gradient output tensor [*, hidden_dim].
        gate_ptr: Pointer to gate tensor [*, hidden_dim].
        up_ptr: Pointer to up-projection tensor [*, hidden_dim].
        n_elements: Total number of elements in the input tensors.
        BLOCK_SIZE: Size of thread blocks for parallel computation.

    """
    block_idx = tl.program_id(0)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    grad_out = tl.load(
        grad_out_ptr + strided_offsets(offsets, SHAPE, GRAD_STRIDES), mask=mask, other=0
    )
    gate = tl.load(
        gate_ptr + strided_offsets(offsets, SHAPE, GATE_STRIDES), mask=mask, other=0
    ).to(tl.float32)
    up = tl.load(
        up_ptr + strided_offsets(offsets, SHAPE, UP_STRIDES), mask=mask, other=0
    )

    # Forward pass
    gelu_partial = _gelu_partial(gate, APPROXIMATE)
    gelu_gate = gelu_partial * gate
    gelu_gate = gelu_gate.to(grad_out.dtype)

    # Forward output
    h = gelu_gate * up

    # Compute gradients
    grad_up = grad_out * gelu_gate

    # Compute gate gradient using GELU derivative
    temp = grad_out * up
    if APPROXIMATE:
        dgelu_dgate = gelu_partial + gate * 2.0 * gelu_partial * (
            1.0 - gelu_partial
        ) * 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * gate * gate)
    else:
        t = 0.3989422804014327  # 1/sqrt(2*pi)
        dgelu_dgate = gelu_partial + t * gate * tl.exp(-0.5 * gate * gate)
    grad_gate = temp.to(tl.float32) * dgelu_dgate
    grad_gate = grad_gate.to(grad_out.dtype)

    # Store results
    tl.store(h_ptr + offsets, h, mask=mask)
    tl.store(grad_gate_ptr + offsets, grad_gate, mask=mask)
    tl.store(grad_up_ptr + offsets, grad_up, mask=mask)


@geglu_forward.register_fake
def _(gate, up, approximate=False):
    if gate.shape != up.shape:
        raise ValueError(
            f"gate and up must have the same shape, got {gate.shape} and {up.shape}"
        )
    return torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)


@register_kernel_op("geglu_bwd", mutates_args=("grad_output", "gate", "up"))
def _geglu_bwd_op(
    grad_output: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    approximate: bool = False,
) -> None:
    if not (grad_output.shape == gate.shape == up.shape):
        raise ValueError(
            "grad_output, gate, and up must have the same shape, got "
            f"{grad_output.shape}, {gate.shape}, and {up.shape}"
        )
    if not (
        grad_output.is_contiguous() and gate.is_contiguous() and up.is_contiguous()
    ):
        raise ValueError(
            "grad_output, gate, and up must be contiguous for in-place geglu_bwd"
        )
    n_elements = grad_output.numel()
    if n_elements == 0:
        return

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
    _geglu_bwd_kernel[grid](
        grad_out_ptr=grad_output,
        h_ptr=grad_output,
        grad_gate_ptr=gate,
        grad_up_ptr=up,
        gate_ptr=gate,
        up_ptr=up,
        n_elements=n_elements,
        BLOCK_SIZE=1024,
        APPROXIMATE=approximate,
    )


@_geglu_bwd_op.register_fake
def _(grad_output, gate, up, approximate=False):
    if not (grad_output.shape == gate.shape == up.shape):
        raise ValueError(
            "grad_output, gate, and up must have the same shape, got "
            f"{grad_output.shape}, {gate.shape}, and {up.shape}"
        )
    if not (
        grad_output.is_contiguous() and gate.is_contiguous() and up.is_contiguous()
    ):
        raise ValueError(
            "grad_output, gate, and up must be contiguous for in-place geglu_bwd"
        )
    return None


@register_kernel_op("geglu_bwd_strided")
def _geglu_bwd_strided_op(
    grad_output: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    approximate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (grad_output.shape == gate.shape == up.shape):
        raise ValueError("grad_output, gate, and up must have the same shape")
    h = torch.empty(
        grad_output.shape, dtype=grad_output.dtype, device=grad_output.device
    )
    dg = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    du = torch.empty(up.shape, dtype=up.dtype, device=up.device)
    n_elements = gate.numel()
    if n_elements:
        grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)  # noqa: E731
        _geglu_bwd_kernel[grid](
            grad_out_ptr=grad_output,
            gate_ptr=gate,
            up_ptr=up,
            h_ptr=h,
            grad_gate_ptr=dg,
            grad_up_ptr=du,
            n_elements=n_elements,
            SHAPE=gate.shape,
            GRAD_STRIDES=input_strides(grad_output),
            GATE_STRIDES=input_strides(gate),
            UP_STRIDES=input_strides(up),
            BLOCK_SIZE=1024,
            APPROXIMATE=approximate,
        )
    return h, dg, du


@_geglu_bwd_strided_op.register_fake
def _(grad_output, gate, up, approximate=False):
    if not (grad_output.shape == gate.shape == up.shape):
        raise ValueError("grad_output, gate, and up must have the same shape")
    return tuple(
        torch.empty(t.shape, dtype=t.dtype, device=t.device)
        for t in (grad_output, gate, up)
    )


def geglu_backward(
    grad_output: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    approximate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GEGLU backward pass using in-place operations.

    Args:
        grad_output: Gradient of loss with respect to output, shape `[..., hidden_dim]`.
        gate: Gate tensor from forward pass, shape `[..., hidden_dim]`.
        up: Up-projection tensor from forward pass, shape `[..., hidden_dim]`.
        approximate: Use the tanh approximation of GELU (`gelu_pytorch_tanh`).

    Returns:
        Tuple containing:
            - GEGLU activation output (`h`)
            - Gradient with respect to gate (`grad_gate`)
            - Gradient with respect to up (`grad_up`)

    Note:
        When all inputs are contiguous, they are modified in-place and must not
        overlap each other. Otherwise, inputs are preserved and results are
        written to new contiguous buffers.
    """
    if not (
        grad_output.is_contiguous() and gate.is_contiguous() and up.is_contiguous()
    ):
        return _geglu_bwd_strided_op(grad_output, gate, up, approximate)
    # op mutates in place; return the aliases here — op outputs must not alias inputs
    _geglu_bwd_op(grad_output, gate, up, approximate)
    return grad_output, gate, up
