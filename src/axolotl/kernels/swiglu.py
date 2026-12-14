"""
Module for definition of SwiGLU Triton kernels.

See "GLU Variants Improve Transformer" (https://arxiv.org/abs/2002.05202).

Credit to `unsloth` (https://unsloth.ai/) for inspiration for this implementation.
"""

import torch
import triton
import triton.language as tl

from axolotl.kernels.activation_layout import input_strides, strided_offsets
from axolotl.kernels.op_registry import register_kernel_op


@triton.jit
def _swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    block_size: tl.constexpr,
    SHAPE: tl.constexpr = (),
    GATE_STRIDES: tl.constexpr = (),
    UP_STRIDES: tl.constexpr = (),
):
    """
    SwiGLU forward kernel. The kernel computes activation in fp32 precision for better
    numerical stability, then converts back to original dtype for the final result.

    Args:
        gate_ptr: Pointer to gate tensor `[*, hidden_dim]`.
        up_ptr: Pointer to up-projection tensor `[*, hidden_dim]`.
        out_ptr: Pointer to output tensor `[*, hidden_dim]`.
        n_elements: Total number of elements in the input tensors.
        block_size: Size of thread blocks for parallel computation.
    """
    block_idx = tl.program_id(0)
    offsets = block_idx * block_size + tl.arange(0, block_size)
    mask = offsets < n_elements

    # Load gate in fp32, keep up in original dtype
    gate = tl.load(
        gate_ptr + strided_offsets(offsets, SHAPE, GATE_STRIDES), mask=mask, other=0
    ).to(tl.float32)
    up = tl.load(
        up_ptr + strided_offsets(offsets, SHAPE, UP_STRIDES), mask=mask, other=0
    )

    # Compute activation in fp32 then convert back
    f = gate * tl.sigmoid(gate)
    f = f.to(up.dtype)
    result = f * up

    tl.store(out_ptr + offsets, result, mask=mask)


@triton.jit
def _swiglu_bwd_kernel(
    grad_out_ptr,
    gate_ptr,
    up_ptr,
    h_ptr,
    grad_gate_ptr,
    grad_up_ptr,
    n_elements,
    block_size: tl.constexpr,
    SHAPE: tl.constexpr = (),
    GRAD_STRIDES: tl.constexpr = (),
    GATE_STRIDES: tl.constexpr = (),
    UP_STRIDES: tl.constexpr = (),
):
    """
    SwiGLU backward kernel with strided reads and contiguous writes.

    Args:
        grad_out_ptr: Pointer to gradient output tensor `[*, hidden_dim]`.
        gate_ptr: Pointer to gate tensor `[*, hidden_dim]`.
        up_ptr: Pointer to up-projection tensor `[*, hidden_dim]`.
        n_elements: Total number of elements in the input tensors.
        block_size: Size of thread blocks for parallel computation.

    """
    block_idx = tl.program_id(0)
    offsets = block_idx * block_size + tl.arange(0, block_size)
    mask = offsets < n_elements

    # Load values - only convert gate to fp32
    grad_out = tl.load(
        grad_out_ptr + strided_offsets(offsets, SHAPE, GRAD_STRIDES), mask=mask, other=0
    )
    gate = tl.load(
        gate_ptr + strided_offsets(offsets, SHAPE, GATE_STRIDES), mask=mask, other=0
    ).to(tl.float32)
    up = tl.load(
        up_ptr + strided_offsets(offsets, SHAPE, UP_STRIDES), mask=mask, other=0
    )

    # Compute SiLU and forward output
    sigmoid_gate = tl.sigmoid(gate)
    silu_gate = sigmoid_gate * gate
    silu_gate = silu_gate.to(grad_out.dtype)
    h = silu_gate * up

    # Compute gradients
    grad_up = grad_out * silu_gate  # gradient for up is grad_out * SiLU(gate)

    # Compute gate gradient
    temp = grad_out * up
    grad_gate = temp.to(tl.float32) * sigmoid_gate * (1.0 + gate * (1.0 - sigmoid_gate))
    grad_gate = grad_gate.to(grad_out.dtype)

    # Store results with correct gradient ordering
    tl.store(h_ptr + offsets, h, mask=mask)
    tl.store(grad_gate_ptr + offsets, grad_gate, mask=mask)  # grad wrt gate
    tl.store(grad_up_ptr + offsets, grad_up, mask=mask)  # grad wrt up


@register_kernel_op("swiglu_fwd")
def swiglu_forward(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """
    SwiGLU forward pass. Computes SwiGLU activation: `x * sigmoid(x) * up`, where
    `x` is the gate tensor.

    Args:
        gate: Input gate tensor of shape `[..., hidden_dim]`.
        up: Up-projection tensor of shape `[..., hidden_dim]`.

    Returns:
        Output tensor of shape `[..., hidden_dim]`.
    """
    if gate.shape != up.shape:
        raise ValueError(
            f"gate and up must have the same shape, got {gate.shape} and {up.shape}"
        )
    n_elements = gate.numel()
    out = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    if n_elements == 0:
        return out

    grid = lambda meta: (triton.cdiv(n_elements, meta["block_size"]),)  # noqa: E731
    _swiglu_fwd_kernel[grid](
        gate_ptr=gate,
        up_ptr=up,
        out_ptr=out,
        SHAPE=gate.shape,
        GATE_STRIDES=input_strides(gate),
        UP_STRIDES=input_strides(up),
        n_elements=n_elements,
        block_size=1024,
    )

    return out


@swiglu_forward.register_fake
def _(gate, up):
    if gate.shape != up.shape:
        raise ValueError(
            f"gate and up must have the same shape, got {gate.shape} and {up.shape}"
        )
    return torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)


@register_kernel_op("swiglu_bwd", mutates_args=("grad_output", "gate", "up"))
def _swiglu_bwd_op(
    grad_output: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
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
            "grad_output, gate, and up must be contiguous for in-place swiglu_bwd"
        )
    n_elements = grad_output.numel()
    if n_elements == 0:
        return

    grid = lambda meta: (triton.cdiv(n_elements, meta["block_size"]),)  # noqa: E731
    _swiglu_bwd_kernel[grid](
        grad_out_ptr=grad_output,
        h_ptr=grad_output,
        grad_gate_ptr=gate,
        grad_up_ptr=up,
        gate_ptr=gate,
        up_ptr=up,
        n_elements=n_elements,
        block_size=1024,
    )


@_swiglu_bwd_op.register_fake
def _(grad_output, gate, up):
    if not (grad_output.shape == gate.shape == up.shape):
        raise ValueError(
            "grad_output, gate, and up must have the same shape, got "
            f"{grad_output.shape}, {gate.shape}, and {up.shape}"
        )
    if not (
        grad_output.is_contiguous() and gate.is_contiguous() and up.is_contiguous()
    ):
        raise ValueError(
            "grad_output, gate, and up must be contiguous for in-place swiglu_bwd"
        )
    return None


@register_kernel_op("swiglu_bwd_strided")
def _swiglu_bwd_strided_op(
    grad_output: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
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
        grid = lambda meta: (triton.cdiv(n_elements, meta["block_size"]),)  # noqa: E731
        _swiglu_bwd_kernel[grid](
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
            block_size=1024,
        )
    return h, dg, du


@_swiglu_bwd_strided_op.register_fake
def _(grad_output, gate, up):
    if not (grad_output.shape == gate.shape == up.shape):
        raise ValueError("grad_output, gate, and up must have the same shape")
    return tuple(
        torch.empty(t.shape, dtype=t.dtype, device=t.device)
        for t in (grad_output, gate, up)
    )


def swiglu_backward(
    grad_output: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    SwiGLU backward pass using in-place operations.

    Args:
        grad_output: Gradient of loss with respect to output, shape `[..., hidden_dim]`.
        gate: Gate tensor from forward pass, shape `[..., hidden_dim]`.
        up: Up-projection tensor from forward pass, shape `[..., hidden_dim]`.

    Returns:
        Tuple containing:
            - Forward pass output (`h`)
            - Gradient with respect to gate (`df`)
            - Gradient with respect to up-projection (`de`)

    Note:
        When all inputs are contiguous, they are modified in-place and must not
        overlap each other. Otherwise, inputs are preserved and results are
        written to new contiguous buffers.
    """
    if not (
        grad_output.is_contiguous() and gate.is_contiguous() and up.is_contiguous()
    ):
        return _swiglu_bwd_strided_op(grad_output, gate, up)
    # op mutates in place; return the aliases here — op outputs must not alias inputs
    _swiglu_bwd_op(grad_output, gate, up)
    return grad_output, gate, up
