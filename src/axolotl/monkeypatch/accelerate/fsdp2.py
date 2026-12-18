"""
monkeypatch for accelerate fsdp2 fix when modifying ordereddict during interation, and saving full state dicts
"""

import contextlib
import copy
import functools
import os

import torch
import torch.distributed as dist
from torch import nn

from axolotl.monkeypatch.accelerate.fsdp2_grouping import (
    carve_trainable_dtype,
    output_head_modules,
)
from axolotl.utils.bench import log_gpu_memory_usage
from axolotl.utils.distributed import get_device_type
from axolotl.utils.fp32_norms import get_fp32_norm_patterns, shard_norms_fp32
from axolotl.utils.logging import get_logger
from axolotl.utils.precision.fsdp2 import (
    plan_override_units,
    resolve_policies,
)

LOG = get_logger(__name__)


def _nvfp4_local_tensor_cls(p):
    """Return the NVFP4Tensor class if ``p`` is a DTensor whose local shard is an NVFP4Tensor."""
    try:
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
    except ImportError:
        return None
    lt = getattr(p, "_local_tensor", None)
    return NVFP4Tensor if isinstance(lt, NVFP4Tensor) else None


def _rebuild_nvfp4_like(
    reference, qdata, scale, per_tensor_scale, act_per_tensor_scale=None
):
    """Rebuild an NVFP4 shard without changing its encoding recipe."""
    return type(reference)(
        qdata,
        scale,
        reference.block_size,
        reference.orig_dtype,
        per_tensor_scale=per_tensor_scale,
        act_per_tensor_scale=(
            reference.act_per_tensor_scale
            if act_per_tensor_scale is None
            else act_per_tensor_scale
        ),
        is_swizzled_scales=reference.is_swizzled_scales,
        use_triton_kernel=reference.use_triton_kernel,
        act_quant_kwargs=reference.act_quant_kwargs,
    )


def _restore_non_persistent_buffers(model, original_buffers, accelerator):
    for fqn in sorted(original_buffers):
        original = original_buffers[fqn]
        if accelerator.is_main_process:
            restored = original.to(accelerator.device)
        else:
            restored = torch.empty_like(original, device=accelerator.device)
        dist.broadcast(restored, src=0)

        if "." in fqn:
            parent_fqn, local_buffer_name = fqn.rsplit(".", 1)
            parent_module = model.get_submodule(parent_fqn)
        else:
            local_buffer_name = fqn
            parent_module = model

        parent_module.register_buffer(local_buffer_name, restored, persistent=False)


def _broadcast_nvfp4_param(sharded_meta_param, full_nvfp4, is_main, device, nvfp4_cls):
    """Scatter rank-0's full NVFP4Tensor expert param to each rank's shard.

    ``distribute_tensor`` calls ``c10d.scatter_``, which torchao's NVFP4Tensor doesn't implement.
    Instead scatter the PLAIN component tensors (qdata uint8, scale e4m3, per_tensor_scale fp32 — all
    collective-capable) along the same Shard placement, then rebuild a local NVFP4Tensor shard and
    wrap it back into a DTensor matching the sharded model param."""
    from torch.distributed.tensor import DTensor, distribute_tensor

    mesh = sharded_meta_param.device_mesh
    placements = sharded_meta_param.placements
    local_meta = sharded_meta_param._local_tensor
    e_global = sharded_meta_param.shape[0]

    def _scatter_component(name, ref_local):
        # Direct per-shard scatter: send each rank ONLY its dim-0 (expert-axis) shard. Avoids the
        # full-global placeholder that non-rank0 otherwise allocates (256 experts to receive 32),
        # the generic distribute_tensor path, and its trailing .clone(). Valid for the common
        # Shard(0) + even-division + full-world mesh (GLM-5.2: 256 experts / 8 ranks); falls back to
        # distribute_tensor for anything else (uneven, replicate, sub-group meshes).
        group = mesh.get_group()
        world = dist.get_world_size(group)
        p0 = placements[0] if len(placements) == 1 else None
        # Direct per-shard scatter on the param's mesh group — the full WORLD (pure data-parallel) OR a
        # dp_shard/cp SUBGROUP (EP composition). Source is the group's rank-0 (== the is_main rank set by
        # the caller). Avoids distribute_tensor, which deadlocks scattering from src_data_rank=0 on a
        # sub-mesh. Falls back to distribute_tensor only for non-Shard(0)/uneven placements.
        if (
            p0 is not None
            and getattr(p0, "dim", None) == 0
            and ref_local.shape[0] * world == e_global
        ):
            src_rank = dist.get_process_group_ranks(group)[0]
            local = torch.empty_like(ref_local, device=device)
            chunks = None
            if is_main:
                full = getattr(full_nvfp4, name)
                chunks = [c.contiguous().to(device) for c in full.chunk(world, dim=0)]
            dist.scatter(local, scatter_list=chunks, src=src_rank, group=group)
            del chunks
            return local
        # Fallback: generic distribute_tensor (uneven / replicate / sub-group).
        gshape = (e_global,) + tuple(ref_local.shape[1:])
        if is_main:
            full = getattr(full_nvfp4, name).to(device)
        else:
            full = torch.empty(gshape, device=device, dtype=ref_local.dtype)
        dt = distribute_tensor(full, mesh, placements, src_data_rank=0)
        return dt._local_tensor.clone()

    local_qdata = _scatter_component("qdata", local_meta.qdata)
    local_scale = _scatter_component("scale", local_meta.scale)

    def _local_aux_scale(name):
        ref = getattr(local_meta, name, None)
        if ref is None:
            return None
        if ref.dim() >= 1 and ref.shape[0] == local_meta.qdata.shape[0]:
            return _scatter_component(name, ref)
        group = mesh.get_group()
        src_rank = dist.get_process_group_ranks(group)[0]
        if is_main:
            local = getattr(full_nvfp4, name).to(device)
        else:
            local = torch.empty(ref.shape, device=device, dtype=ref.dtype)
        dist.broadcast(local, src=src_rank, group=group)
        return local

    local_pts = _local_aux_scale("per_tensor_scale")
    local_act_pts = _local_aux_scale("act_per_tensor_scale")
    local_nvfp4 = _rebuild_nvfp4_like(
        local_meta, local_qdata, local_scale, local_pts, local_act_pts
    )
    return DTensor.from_local(local_nvfp4, mesh, placements, run_check=False)


def _ep_expert_from_local(sharded_meta_param, full_local, nvfp4_cls):
    """Build an EP-sharded NVFP4 expert DTensor from THIS rank's already-correct local copy — NO
    collective. shard_expert_weights scattered each rank its ep-group's full ``[E_local]`` NVFP4
    (``full_local``); slice this rank's dp-axis shard (``[E_local // dp]`` at its position in the
    mesh group) and wrap it with ``from_local``. Used instead of a per-subgroup scatter, which
    deadlocks against the interleaved full-mesh non-expert loads (the receiver ranks race ahead of
    the source ranks)."""
    from torch.distributed.tensor import DTensor

    mesh = sharded_meta_param.device_mesh
    placements = sharded_meta_param.placements
    local_meta = sharded_meta_param._local_tensor
    dev = mesh.device_type
    e_dp = local_meta.qdata.shape[0]  # this rank's dp-local expert count
    dp_rank = mesh.get_local_rank(
        mesh.ndim - 1
    )  # the shard dim; outer dims replicate (HSDP)
    s = slice(dp_rank * e_dp, (dp_rank + 1) * e_dp)
    qd = full_local.qdata[s].to(dev)
    sc = full_local.scale[s].to(dev)

    def _local_aux_scale(name):
        value = getattr(full_local, name, None)
        if value is None:
            return None
        if value.dim() >= 1 and value.shape[0] == full_local.qdata.shape[0]:
            return value[s].to(dev)
        return value.to(dev)

    local_pts = _local_aux_scale("per_tensor_scale")
    local_act_pts = _local_aux_scale("act_per_tensor_scale")
    local_nv = _rebuild_nvfp4_like(full_local, qd, sc, local_pts, local_act_pts)
    return DTensor.from_local(local_nv, mesh, placements, run_check=False)


def fsdp2_load_full_state_dict(
    _accelerator, model: torch.nn.Module, full_sd: dict, offload_to_cpu: bool = False
):
    """
    Loads the full state dict (could be only on rank 0) into the sharded model. This is done by broadcasting the
    parameters from rank 0 to all other ranks. This function modifies the model in-place.
    Args:
        accelerator (`Accelerator`): The accelerator instance
        model (`torch.nn.Module`):
            The model to load the state dict into, expected to be on meta device or a VRAM spike can occur
        full_sd (`dict`): The full state dict to load, can only be on rank 0
    """
    LOG.info("Broadcasting full state dict to all ranks...")
    import time

    start_time = time.time()

    # EP-sharded expert params hold RANK-SPECIFIC content (each rank owns experts
    # [r*E_local, (r+1)*E_local)). The default rank0-authoritative load below would broadcast
    # rank 0's shard to every rank, replicating experts[0:E_local] everywhere and silently
    # destroying expert parallelism. shard_expert_weights() already scattered the correct shard
    # to every rank BEFORE the model was moved to meta, so each rank's own `full_sd` entry is
    # already correct — load it locally with no cross-rank broadcast. Match via the `.experts.`
    # infix (excludes `shared_experts`, survives the `_checkpoint_wrapped_module` infix) tied to
    # the propagated DDP-ignore list.
    _ep_ignore = getattr(model, "_ddp_params_and_buffers_to_ignore", None) or []
    _ep_tails = tuple(
        sorted(
            {"." + n.split(".experts.", 1)[1] for n in _ep_ignore if ".experts." in n}
        )
    )

    def _is_ep_expert_param(name: str) -> bool:
        return bool(_ep_tails) and ".experts." in name and name.endswith(_ep_tails)

    # keep_vars: tell params from buffers by type, since named_parameters() keys keep
    # the `_checkpoint_wrapped_module.` segment that state_dict() strips.
    from axolotl.integrations.expert_parallel.nvfp4_lora import is_nvfp4_tensor

    meta_sharded_sd = model.state_dict(keep_vars=True)
    sharded_sd = {}

    for param_name, sharded_meta_param in meta_sharded_sd.items():
        if (
            not sharded_meta_param.is_meta
            and not hasattr(sharded_meta_param, "device_mesh")
            and not sharded_meta_param.requires_grad
            and is_nvfp4_tensor(sharded_meta_param)
        ):
            # kept real through the meta move (nvfp4_lora's rank-local frozen experts)
            sharded_sd[param_name] = sharded_meta_param
            full_sd.pop(param_name, None)
            continue
        nvfp4_cls = _nvfp4_local_tensor_cls(sharded_meta_param)

        # EP-sharded experts as DTensors (pure EP per-rank mesh, or an EP×dp_shard subgroup): every
        # rank of the mesh already holds its ep-group's [E_local] slice in its own full_sd, so shard
        # that locally instead of sourcing from a rank 0 that owns different experts.
        if (
            _is_ep_expert_param(param_name)
            and nvfp4_cls is None
            and hasattr(sharded_meta_param, "device_mesh")
        ):
            from torch.distributed.tensor import distribute_tensor

            device_mesh = sharded_meta_param.device_mesh
            own = full_sd[param_name].to(
                device_mesh.device_type, dtype=sharded_meta_param.dtype
            )
            sharded_param = distribute_tensor(
                own, device_mesh, sharded_meta_param.placements, src_data_rank=None
            )
            if offload_to_cpu:
                sharded_param = sharded_param.cpu()
            sharded_sd[param_name] = nn.Parameter(
                sharded_param, requires_grad=sharded_meta_param.requires_grad
            )
            full_sd[param_name] = None
            continue

        full_tensor = None
        # Skip the dtype cast for NVFP4 (its components are scattered raw, not cast to bf16).
        if _accelerator.is_main_process and nvfp4_cls is None:
            full_tensor = full_sd[param_name]
            full_tensor = full_tensor.to(sharded_meta_param.dtype)

        if nvfp4_cls is not None:
            # NVFP4Tensor params can't go through distribute_tensor (c10d.scatter_ unimplemented on
            # the subclass); scatter their plain qdata/scale/per_tensor_scale components instead.
            device_mesh = sharded_meta_param.device_mesh
            # Source each NVFP4 expert from its OWN mesh-group's rank-0, not the global rank 0. Under
            # EP×dp_shard / EP×cp composition the experts live on a dp_shard SUBGROUP mesh, and
            # shard_expert_weights scattered each rank its ep-group's real slice — so the subgroup's
            # rank-0 holds the data (global rank 0 is outside ep-groups 1..N's subgroups). For full-world
            # params the subgroup rank-0 IS global rank 0, so this reduces to is_main_process.
            if _is_ep_expert_param(param_name):
                # EP-sharded NVFP4 experts: shard_expert_weights already scattered THIS rank its
                # ep-group's full [E_local] NVFP4 into full_sd. Build the DTensor by slicing the dp-axis
                # shard out of that local copy and wrapping it with from_local — NO collective. The
                # per-subgroup scatter (any flavor) deadlocks because it interleaves with the full-mesh
                # non-expert loads, racing the receiver ranks ahead of the source ranks; from_local
                # sidesteps every collective.
                sharded_param = _ep_expert_from_local(
                    sharded_meta_param, full_sd[param_name], nvfp4_cls
                )
            else:
                # Non-EP NVFP4 on the full data-parallel mesh: only rank 0 has data -> scatter from it.
                full_nvfp4 = (
                    full_sd[param_name] if _accelerator.is_main_process else None
                )
                sharded_param = _broadcast_nvfp4_param(
                    sharded_meta_param,
                    full_nvfp4,
                    _accelerator.is_main_process,
                    device_mesh.device_type,
                    nvfp4_cls,
                )
        elif (
            ".experts." in param_name
            and (".lora_A." in param_name or ".lora_B." in param_name)
            and hasattr(sharded_meta_param, "device_mesh")
            and sharded_meta_param.device_mesh.size() < dist.get_world_size()
        ):
            # The routed-expert LoRA adapter lives on the expert mesh (a per-rank mesh under pure EP,
            # the dp_shard/cp subgroup under composition) and holds only THIS ep-group's E_local
            # experts. full_sd normally carries the adapter at that same local shape, drawn on every
            # rank from the seed for ITS experts (reinit_lora_from_seed), so shard each rank's own
            # copy: broadcasting rank 0's would hand every ep-group rank 0's experts. A GLOBAL
            # (all-experts) adapter is instead broadcast whole, then cut to THIS rank's ep-experts
            # + dp_shard slice; that ep slice is expert-aware (lora_B's experts are not contiguous
            # in its flat r*E dim).
            from torch.distributed.tensor import DTensor, distribute_tensor

            from axolotl.integrations.expert_parallel.shard import (
                ep_adapter_load_local_shard,
            )

            mesh = sharded_meta_param.device_mesh
            placements = sharded_meta_param.placements
            dev = mesh.device_type
            is_local = torch.zeros(1, dtype=torch.uint8, device=dev)
            if _accelerator.is_main_process:
                is_local.fill_(
                    int(tuple(full_tensor.shape) == tuple(sharded_meta_param.size()))
                )
            dist.broadcast(is_local, src=0)
            if is_local.item():
                g = full_sd[param_name].to(dev, dtype=sharded_meta_param.dtype)
                sharded_param = distribute_tensor(
                    g, mesh, placements, src_data_rank=None
                )
                if offload_to_cpu:
                    sharded_param = sharded_param.cpu()
                sharded_sd[param_name] = nn.Parameter(
                    sharded_param, requires_grad=sharded_meta_param.requires_grad
                )
                full_sd[param_name] = None
                continue
            # The adapter mesh is a sub-mesh (dp_shard or cp, with dp_replicate under HSDP) of the
            # root mesh; read this rank's ep coordinate from the root rather than deriving it from
            # the group's ranks, which only works when the world is exactly ep x that mesh.
            root = mesh._get_root_mesh() or mesh
            root_names = tuple(root.mesh_dim_names or ())
            if "ep" in root_names:
                ep_size = root["ep"].size()
                ep_coord = root.get_coordinate()[root_names.index("ep")]
            else:
                ep_size = dist.get_world_size() // mesh.size()
                ep_coord = min(mesh.mesh.flatten().tolist()) // mesh.size()
            shard_dim = mesh.ndim - 1
            dp_size = mesh.size(shard_dim)
            dp_rank = mesh.get_local_rank(shard_dim)
            ep_dim = 0 if ".lora_A." in param_name else 1
            gshape = list(sharded_meta_param.size())
            gshape[ep_dim] *= ep_size
            if _accelerator.is_main_process:
                g = full_tensor.to(dev)
            else:
                g = torch.empty(gshape, device=dev, dtype=sharded_meta_param.dtype)
            dist.broadcast(g, src=0)
            local = ep_adapter_load_local_shard(
                g,
                ep_dim,
                model._ep_num_experts_global,
                ep_coord,
                ep_size,
                (placements[shard_dim],),
                dp_size,
                dp_rank,
            )
            sharded_param = DTensor.from_local(local, mesh, placements, run_check=False)
        elif hasattr(sharded_meta_param, "device_mesh"):
            # Generic sharded params (the whole non-EP model, and EP composition's NON-expert weights)
            # live on a FULL mesh that includes global rank 0, so distribute_tensor(src_data_rank=0)
            # broadcasts rank-0's data and shards it correctly — including FSDP's padding for uneven
            # sizes, which a manual chunk + from_local gets wrong (it builds a DTensor with the raw
            # global size and mismatches the model param). EP-composition's rank-0-EXCLUDING subgroup
            # params (experts, and the routed-expert LoRA adapter) are handled by their own branches
            # above, so they never reach here.
            from torch.distributed.tensor import distribute_tensor

            device_mesh = sharded_meta_param.device_mesh
            if _accelerator.is_main_process:
                full_tensor = full_tensor.to(device_mesh.device_type)
            else:
                full_tensor = torch.empty(
                    sharded_meta_param.size(),
                    device=device_mesh.device_type,
                    dtype=sharded_meta_param.dtype,
                )
            sharded_param = distribute_tensor(
                full_tensor,
                device_mesh,
                sharded_meta_param.placements,
                src_data_rank=0,
            )
            # Clone the local shard to allow full_tensor to be freed.
            if (
                sharded_param._local_tensor.untyped_storage().size()
                > sharded_param._local_tensor.nelement()
                * sharded_param._local_tensor.element_size()
            ):
                sharded_param = sharded_param.clone()
        else:
            # Non-sharded parameters
            if _accelerator.is_main_process:
                # NCCL rejects non-contiguous tensors, e.g. an expanded buffer
                sharded_param = full_tensor.to(_accelerator.device).contiguous()
            else:
                # broadcast manually
                sharded_param = torch.empty_like(
                    sharded_meta_param,
                    device=_accelerator.device,
                    dtype=sharded_meta_param.dtype,
                )
            dist.broadcast(sharded_param, src=0)

        # FSDP's offload policy only moves the parameters it manages back to the device in forward
        if offload_to_cpu and hasattr(sharded_meta_param, "device_mesh"):
            sharded_param = sharded_param.cpu()

        if isinstance(sharded_meta_param, nn.Parameter):
            sharded_param = nn.Parameter(
                sharded_param, requires_grad=sharded_meta_param.requires_grad
            )
        sharded_sd[param_name] = sharded_param

        del full_tensor
        full_sd[param_name] = None

    model.load_state_dict(sharded_sd, assign=True, strict=True)
    end_time = time.time()
    LOG.debug(
        f"Time taken to load full state dict: {(end_time - start_time):.2f} seconds"
    )
    log_gpu_memory_usage(LOG, "Memory usage after broadcasting full state dict", 0)
    return model


def patch_peft_param_wrapper_for_fsdp2():
    """Patch PEFT's _LoraParameterProxy.forward for FSDP2 DTensor compatibility.

    PEFT's ParamWrapper applies LoRA via torch.nn.utils.parametrize, which adds
    delta_weight to the base weight W inside _LoraParameterProxy.forward().
    Under FSDP2, W may be a DTensor (from FSDP unshard) while delta_weight is a
    regular Tensor (or vice versa), causing a RuntimeError on mixed types.

    This patch promotes the non-DTensor operand to match the DTensor's spec
    using DTensor.from_local(), which is free for Replicate placement (just
    metadata wrapping, no communication).
    """
    from peft.tuners.lora.layer import _LoraParameterProxy

    if getattr(_LoraParameterProxy, "_axolotl_fsdp2_patched", False):
        return

    _original_forward = _LoraParameterProxy.forward

    # NOTE: Replaces (not wraps) forward; assumes original is just `W + self.delta_weight`.
    def _patched_forward(self, W):
        from torch.distributed.tensor import DTensor

        delta = self.delta_weight
        w_is_dt = isinstance(W, DTensor)
        d_is_dt = isinstance(delta, DTensor)

        with torch.nn.utils.parametrize.cached():
            if w_is_dt == d_is_dt:
                return W + delta
            if w_is_dt:
                return W + DTensor.from_local(delta, W.device_mesh, W.placements)
            return DTensor.from_local(W, delta.device_mesh, delta.placements) + delta

    _LoraParameterProxy.forward = _patched_forward
    _LoraParameterProxy._axolotl_fsdp2_patched = True
    LOG.info("Patched PEFT _LoraParameterProxy.forward for FSDP2 DTensor compatibility")


def _process_lora_module_for_fsdp(module):
    """Align a LoRA layer's base bias dtype with its weight; returns whether it had to."""
    from peft.tuners.lora.layer import ParamWrapper

    if isinstance(module, ParamWrapper):
        return False

    # The adapters themselves stay inside the enclosing decoder-layer unit: FSDP2 only
    # requires one dtype across a unit's *trainable* parameters, so fp32 factors next to
    # frozen bf16/uint8 base weights are fine. See fsdp2_grouping for the mixed case.
    base_layer = getattr(module, "base_layer", None)
    bias = getattr(base_layer, "bias", None)
    if bias is not None and base_layer.weight.dtype != bias.dtype:
        bias.data = bias.data.to(base_layer.weight.dtype)
        return True
    return False


def _expert_param_leaf(name: str) -> str:
    """The expert attribute a parameter name ends in, seen through a parametrization.

    Quantized experts live at ``...parametrizations.gate_up_proj.original``; the move to
    meta re-creates the parameter objects, so identity cannot be relied on and the name
    must be read as the attribute it parametrizes.
    """
    if name.endswith(".original") and ".parametrizations." in name:
        return name.rsplit(".parametrizations.", 1)[1][: -len(".original")]
    return name.rsplit(".", 1)[-1]


def _builds_original_state_dict(staged_nf4: bool, is_main_process: bool) -> bool:
    """Staged NF4 holds the real weights on rank zero only; a peer's state dict would materialize meta."""
    return not staged_nf4 or is_main_process


def _install_requested_native_nvfp4_merge_aware_lora_linears(model) -> int:
    from axolotl.monkeypatch.torchao_nvfp4_fsdp_lora import (
        install_fsdp_native_nvfp4_merge_aware_lora_linears,
    )

    installed = install_fsdp_native_nvfp4_merge_aware_lora_linears(model)
    if not installed:
        LOG.info(
            "No FSDP2-safe native merge-aware LoRA projections were installed; "
            "leaving merge-aware support status unchanged."
        )
    return installed


_CACHE_KWARGS = ("cache", "past_key_values", "past_key_value", "layer_past")


def _drop_cache_kwargs(module, args, kwargs):
    """transformers turns the KV cache off for the layers it checkpoints; under FSDP's
    wrapper the layer runs uncheckpointed, so its forward fills the cache and the
    recompute appends the same keys and values again."""
    if not module.training:
        return None
    dropped = False
    if kwargs.get("use_cache"):
        kwargs["use_cache"] = False
        dropped = True
    for key in _CACHE_KWARGS:
        if kwargs.get(key) is not None:
            kwargs[key] = None
            dropped = True
    return (args, kwargs) if dropped else None


def _activation_checkpoint_wrapper_fn(model: torch.nn.Module | None = None):
    """Non-reentrant ``checkpoint_wrapper`` applying the model's ``activation_checkpointing``
    settings (selective policy, checkpoint kwargs, checkpoint input offload) and the
    registered mandatory SAC saves."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    from axolotl.monkeypatch.selective_checkpointing import (
        build_sac_context_fn,
        has_registered_saves,
        sac_checkpoint_kwargs,
    )
    from axolotl.utils.activation_checkpointing import get_fsdp_checkpointing

    options = get_fsdp_checkpointing(model)
    kwargs = dict(options.checkpoint_kwargs)
    if options.context_fn is not None:
        kwargs.update(sac_checkpoint_kwargs(options.context_fn))
    elif has_registered_saves():
        kwargs.update(sac_checkpoint_kwargs(build_sac_context_fn(save=[])))
    wrap = functools.partial(
        checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT, **kwargs
    )
    from axolotl.monkeypatch.checkpoint_activation_offload import (
        mark_checkpoint_input,
    )

    def wrap_layer(module):
        wrapped = wrap(module)
        wrapped.register_forward_pre_hook(_drop_cache_kwargs, with_kwargs=True)
        if options.offload_inputs:
            wrapped.register_forward_pre_hook(mark_checkpoint_input, with_kwargs=True)
        return wrapped

    return wrap_layer


def _has_checkpoint_wrapper(model: torch.nn.Module) -> bool:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )

    return any(isinstance(m, CheckpointWrapper) for m in model.modules())


def _activation_checkpointing_active(model: torch.nn.Module) -> bool:
    """A CheckpointWrapper already wraps the layers, or HF `gradient_checkpointing_enable`
    already recomputes them from inside their forward; a second checkpoint nests recompute."""
    if _has_checkpoint_wrapper(model):
        return True
    if any(
        getattr(m, "gradient_checkpointing", False) is True for m in model.modules()
    ):
        LOG.warning(
            "FSDP activation checkpointing skipped: transformers' activation "
            "checkpointing already recomputes every layer."
        )
        return True
    return False


def fsdp2_apply_ac(accelerator, model: torch.nn.Module) -> torch.nn.Module:
    """accelerate's per-layer AC pass using axolotl's SAC-aware, non-reentrant wrapper."""
    from accelerate.utils.fsdp_utils import fsdp2_prepare_auto_wrap_policy
    from accelerate.utils.other import get_module_children_bottom_up
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        offload_wrapper,
    )

    from axolotl.utils.activation_checkpointing import get_fsdp_checkpointing

    if _activation_checkpointing_active(model):
        return model
    plugin = accelerator.state.fsdp_plugin
    policy = fsdp2_prepare_auto_wrap_policy(plugin, model)
    wrap = _activation_checkpoint_wrapper_fn(model)
    offload = bool(getattr(plugin, "activation_checkpointing_offload", False))
    every_n_layers = get_fsdp_checkpointing(model).every_n_layers
    layers = [
        (name, layer)
        for name, layer in get_module_children_bottom_up(model, return_fqns=True)[:-1]
        if policy(layer)
    ]
    # every_n_layers counts layers in forward order, as transformers' checkpointing does
    position = {id(module): i for i, module in enumerate(model.modules())}
    layers.sort(key=lambda item: position[id(item[1])])
    for index, (name, layer) in enumerate(layers):
        if index % every_n_layers:
            continue
        wrapped = wrap(layer)
        if offload:
            wrapped = offload_wrapper(wrapped)
        model.set_submodule(name, wrapped)
    return model


def _checkpointed_layers_to_skip(
    model: torch.nn.Module, policy
) -> dict[torch.nn.Module, torch.nn.Module]:
    """Layers whose activation-checkpoint wrapper gets the FSDP unit instead, so FSDP's
    hooks stay outside the checkpointed (and compiled) region, mapped to that wrapper.
    A layer also registered elsewhere keeps its own unit."""
    references: dict[torch.nn.Module, int] = {}
    for parent in model.modules():
        for child in parent._modules.values():
            if child is not None:
                references[child] = references.get(child, 0) + 1
    return {
        module._checkpoint_wrapped_module: module
        for module in model.modules()
        if hasattr(module, "_checkpoint_wrapped_module")
        and policy(module)
        and references.get(module._checkpoint_wrapped_module) == 1
    }


def _outermost_wrapper(
    module: torch.nn.Module, wrappers: dict[torch.nn.Module, torch.nn.Module]
) -> torch.nn.Module:
    """The wrapper that takes ``module``'s FSDP unit, through nested wrappers such as
    activation offload around activation checkpointing."""
    while module in wrappers:
        module = wrappers[module]
    return module


def _root_fully_shard_kwargs(model: torch.nn.Module, fsdp2_kwargs: dict) -> dict:
    """Leave ``reshard_after_forward`` to torch for a trained root, which keeps it gathered
    after forward: backward starts with the root (embedding, head, final norm), so
    resharding it costs an all-gather that cannot overlap compute. A frozen model never
    runs backward and would only hold the gathered root between forwards."""
    if not any(param.requires_grad for param in model.parameters()):
        return fsdp2_kwargs
    return {k: v for k, v in fsdp2_kwargs.items() if k != "reshard_after_forward"}


def fsdp2_prepare_model(accelerator, model: torch.nn.Module) -> torch.nn.Module:
    """Prepares the model for FSDP2 in-place. Also returns the model to avoid misuse of the original model.

    Args:
        accelerator (`Accelerator`): The accelerator instance
        model (`torch.nn.Module`): The model to prepare

    Returns:
        `torch.nn.Module`: Prepared model
    """
    from accelerate.utils import get_module_children_bottom_up, is_compiled_module
    from accelerate.utils.fsdp_utils import fsdp2_prepare_auto_wrap_policy
    from accelerate.utils.modeling import get_non_persistent_buffers
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    from torch.distributed.fsdp import (
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        fully_shard,
    )

    is_type_fsdp = isinstance(model, FSDPModule) or (
        is_compiled_module(model) and isinstance(model._orig_mod, FSDPModule)
    )
    if is_type_fsdp:
        return model

    fsdp2_plugin = accelerator.state.fsdp_plugin

    from axolotl.monkeypatch.accelerate.fsdp2_quantized import model_has_nvfp4_params

    if getattr(model, "_axolotl_native_nvfp4_metadata_requested", False):
        from axolotl.monkeypatch.torchao_nvfp4_merge_persistence import (
            prepare_sharded_native_metadata,
        )

        prepare_sharded_native_metadata(model)

    if model_has_nvfp4_params(model):
        from axolotl.integrations.kernels.libs.scattermoe_lora.nvfp4_fsdp import (
            normalize_dense_nvfp4_scales,
            patch_nvfp4_fsdp,
        )
        from axolotl.monkeypatch.accelerate.fsdp2_quantized import (
            patch_fsdp2_traceable_wrapper_param_move,
        )

        normalize_dense_nvfp4_scales(model)
        patch_nvfp4_fsdp()
        patch_fsdp2_traceable_wrapper_param_move()

    staged_nf4 = getattr(model, "_axolotl_staged_nf4", False)
    original_sd = (
        model.state_dict()
        if _builds_original_state_dict(staged_nf4, accelerator.is_main_process)
        else {}
    )

    from torch.distributed.fsdp.wrap import (
        size_based_auto_wrap_policy,
        transformer_auto_wrap_policy,
    )

    # We need the `auto_wrap_policy` original type to create a custom poilicy function for sharding
    # This is because `fully_shard` doesn't support old auto wrap policies, rather we have to imitate the behaviour
    if fsdp2_plugin.auto_wrap_policy is transformer_auto_wrap_policy:
        pass  # auto_wrap_policy_type = "transformer"
    elif fsdp2_plugin.auto_wrap_policy is size_based_auto_wrap_policy:
        pass  # auto_wrap_policy_type = "size"

    # We set `auto_wrap_policy` to `functools.partial` to avoid creating it again
    fsdp2_plugin.set_auto_wrap_policy(model)

    # No activation checkpointing here: `_prepare_fsdp2` applies it to the trained model
    # before calling this, and TRL's `prepare_fsdp` (patched to this) only prepares
    # frozen reference, teacher and reward models.

    mesh = getattr(accelerator.state, "device_mesh", None)

    # Disable memory pinning if requested
    offload_to_cpu = isinstance(fsdp2_plugin.cpu_offload, CPUOffloadPolicy)
    if (
        offload_to_cpu
        and os.environ.get("FSDP_CPU_OFFLOAD_PIN_MEMORY", "").lower() == "false"
    ):
        fsdp2_plugin.cpu_offload.pin_memory = False

    fsdp2_kwargs = {
        "reshard_after_forward": fsdp2_plugin.reshard_after_forward,
        "offload_policy": fsdp2_plugin.cpu_offload,
        # `fully_shard` doesn't accept `None` in case of `MixedPrecisionPolicy`
        "mp_policy": fsdp2_plugin.mixed_precision_policy or MixedPrecisionPolicy(),
        "mesh": (
            mesh[tuple(accelerator.state.parallelism_config.fsdp_dim_names)]
            if mesh is not None
            else None
        ),
    }
    precision = resolve_policies(
        getattr(model, "_axolotl_fsdp2_mp_policy", None),
        fsdp2_kwargs["mp_policy"],
        lora_fp32_gradients=getattr(model, "_axolotl_lora_fp32_gradients", False),
    )
    if precision is not None:
        fsdp2_kwargs["mp_policy"], precision_overrides, root_policy = precision
        # on the model, not the shared plugin: models prepared later keep their own policy
        model._axolotl_fsdp2_default_mp_policy = fsdp2_kwargs["mp_policy"]
    elif getattr(model, "_axolotl_lora_fp32_gradients", False):
        from axolotl.utils.lora_precision import lora_fsdp2_precision_policy

        fsdp2_kwargs["mp_policy"] = lora_fsdp2_precision_policy(
            fsdp2_kwargs["mp_policy"]
        )
    model_has_params4bit = False
    for _, param in model.named_parameters():
        # this is a temporary fix whereby loading models with bnb params cannot be moved from
        # GPU to a meta device due with FSDP2 because torch operations don't return the original class type
        # bypassing the move to meta will still cause the VRAM spike, but at least it still will load
        if param.__class__.__name__ == "Params4bit":
            model_has_params4bit = True
            break

    ep_local_state: dict = {}
    if fsdp2_plugin.cpu_ram_efficient_loading and not model_has_params4bit:
        # Context: `fully_shard` moves the model to GPU if it was on CPU, however it can also be on `meta` and then it stays there even after `fully_shard`
        # For this reason, we need to move the model to `meta` device, as then sharding happens on `meta` device
        # If we kept the model on CPU (`cpu_ram_efficient_loading` has model be on CPU on all ranks, though non-main ranks only have `torch.emtpy`), `fully_shard` would move it to GPU
        # Afterwards, when we call `fsdp2_load_full_state_dict`, us creating the state_dict would result into briefly having two copies of model state_dict on the GPU -> VRAM spike

        # We need to keep the original non-persistent buffers, as those MAY not be in the state_dict, resulting in them staying on meta device
        # Also, these buffers aren't getting sharded by default
        # We get the FQNs of all non-persistent buffers, to re-register them after
        non_persistent_buffer_fqns = get_non_persistent_buffers(
            model, recurse=True, fqns=True
        )
        original_non_persistent_buffers = copy.deepcopy(
            {
                k: v
                for k, v in model.named_buffers(remove_duplicate=False)
                if k in non_persistent_buffer_fqns
            }
        )
        # expert-parallel expert slices are rank-local and never in rank zero's state dict
        if staged_nf4:
            from axolotl.monkeypatch.accelerate.fsdp2_nf4 import (
                expert_parallel_local_state,
            )

            ep_local_state = expert_parallel_local_state(model)
        # The frozen NVFP4 experts of nvfp4_lora are this rank's EP slice outside FSDP: no
        # broadcast refills them, so they skip the meta round trip.
        from axolotl.integrations.expert_parallel.nvfp4_lora import (
            detach_frozen_experts,
            reattach_frozen_experts,
        )

        kept_experts = detach_frozen_experts(model)
        # We move the model to meta device, as then sharding happens on meta device
        model = model.to(torch.device("meta"))
        reattach_frozen_experts(kept_experts)
        # We need to re-tie the weights, not exactly sure why, but if we don't do this, reference to `lm_head/embed_tokens` stay hanging -> more VRAM usage
        # We assume `transformers` models have a `tie_weights` method if they support it
        if hasattr(model, "tie_weights"):
            model.tie_weights()

    is_peft_model = isinstance(model, PeftModel)

    # Patch PEFT's _LoraParameterProxy for DTensor compatibility if any
    # ParamWrapper modules exist (used for target_parameters / 3D expert params).
    if is_peft_model:
        from peft.tuners.lora.layer import ParamWrapper

        if any(isinstance(m, ParamWrapper) for m in model.modules()):
            patch_peft_param_wrapper_for_fsdp2()

    # EP+FSDP: pre-wrap experts on `dp_shard` before the outer auto-wrap so
    # the walker skips them. See `expert_parallel/README.md`.
    # EP composition shards the experts on the non-ep axis so they don't sit replicated per rank. With
    # dp_shard that's the data axis; with pure EP×cp (no dp_shard) the cp ranks of an ep-group hold the
    # SAME experts (cp shards the sequence, not the experts), so FSDP-shard them on cp and let the MoE
    # forward all-gather — otherwise each rank keeps its full ep-group slice (e.g. 64 experts at ep=4)
    # and OOMs on the first forward's all-gather.
    from axolotl.integrations.expert_parallel.plugin import expert_shard_axis

    _ep_shard_axis = expert_shard_axis(
        getattr(mesh, "mesh_dim_names", None) if mesh is not None else None
    )
    if _ep_shard_axis is not None:
        from axolotl.integrations.expert_parallel.shard import _detect_experts_modules

        # The EP plugin's fallback path leaves the experts unsharded; FSDP them normally then.
        if not any(
            getattr(m, "num_experts_global", None) is not None
            and m.num_local_experts < m.num_experts_global
            for _n, m in _detect_experts_modules(model)
        ):
            _ep_shard_axis = None
    if _ep_shard_axis is not None:
        from axolotl.integrations.expert_parallel.plugin import ExpertParallelPlugin
        from axolotl.integrations.expert_parallel.shard import shard_expert_lora

        # Realign target_parameters expert LoRA with the EP-sharded weights before
        # FSDP wraps the experts (PEFT sized it for the global expert count). Stash the
        # exact ep group so the save path gathers across the same axis (re-resolving at
        # save time can pick up a stale/size-1 mesh).
        model._ep_lora_group = mesh["ep"].get_group()
        shard_expert_lora(model, mesh["ep"].size())
        from axolotl.integrations.expert_parallel.plugin import expert_fsdp_mesh

        ExpertParallelPlugin.fully_shard_experts(
            model, expert_fsdp_mesh(mesh), fsdp2_kwargs
        )
    elif getattr(model, "_ddp_params_and_buffers_to_ignore", None):
        # EP with no shard axis (pure EP, or dp_replicate x ep): shard_expert_weights scattered each
        # rank its real [E_local] slice, but there is no dp_shard/cp axis to FSDP them onto. Left to
        # the outer fully_shard they would be re-sharded across the ep ranks and replicated from
        # rank 0, destroying EP.
        from axolotl.integrations.expert_parallel.plugin import (
            ExpertParallelPlugin,
            per_rank_expert_mesh,
        )
        from axolotl.integrations.expert_parallel.shard import (
            _detect_experts_modules,
            shard_expert_lora,
        )

        ep_ignored_ids = {id(p) for p in getattr(model, "_ep_ignored_params", [])}
        ep_ignored = {
            p
            for n, p in model.named_parameters()
            if id(p) in ep_ignored_ids
            or (
                ".experts." in n
                and ".shared_experts." not in n
                and _expert_param_leaf(n)
                in (
                    "gate_up_proj",
                    "up_proj",
                    "down_proj",
                    "gate_up_proj_bias",
                    "up_proj_bias",
                    "down_proj_bias",
                )
            )
        }
        if ep_ignored:
            # Every param must be a DTensor (foreach/fused optimizers and clip reject a
            # Tensor/DTensor mix), so wrap the experts — and the expert-LoRA wrappers, which the
            # outer decoder-layer unit would otherwise shard ACROSS ep ranks — on a per-rank
            # (size-1) dp_shard mesh: the all-gather is a no-op and each rank keeps its own slice.
            # Under dp_replicate x ep that mesh keeps dp_replicate as the outer dim, so the
            # replicas' expert grads all-reduce like any other HSDP param.
            device_type = (
                mesh.device_type
                if mesh is not None
                else (
                    torch.accelerator.current_accelerator() or torch.device("cuda")
                ).type
            )
            expert_mesh = per_rank_expert_mesh(mesh, device_type)
            root = expert_mesh._get_root_mesh()
            model._ep_lora_group = (
                mesh["ep"].get_group()
                if mesh is not None and "ep" in (mesh.mesh_dim_names or ())
                else dist.group.WORLD
            )
            shard_expert_lora(model, root["ep"].size())
            ExpertParallelPlugin.fully_shard_experts(model, expert_mesh, fsdp2_kwargs)
            LOG.info(
                f"expert_parallel: wrapped {len(list(_detect_experts_modules(model)))} "
                f"Experts module(s) on a per-rank mesh {tuple(root.mesh_dim_names)}="
                f"{tuple(root.shape)}."
            )

    nf4_unwrapped_children = set()
    if staged_nf4 and is_peft_model:
        for module in model.modules():
            if isinstance(module, ParamWrapper):
                # ParamWrapper reads adapter weights directly, without invoking their forward hooks.
                nf4_unwrapped_children.update(list(module.modules())[1:])

    from axolotl.utils.lora_tying import tied_lora_no_wrap_modules

    tied_no_wrap = tied_lora_no_wrap_modules(model)
    head_no_wrap = output_head_modules(model)
    # Modules the loop leaves unwrapped read their parameters directly; a unit of their own
    # would never gather them, so the dtype carve-out must not create one either.
    no_carve = set(nf4_unwrapped_children) | set(tied_no_wrap) | head_no_wrap
    auto_wrap_policy = fsdp2_prepare_auto_wrap_policy(fsdp2_plugin, model)
    log_bias_dtype_mismatch = False
    fp32_norm_patterns = get_fp32_norm_patterns(model)
    if fp32_norm_patterns:
        shard_norms_fp32(
            model,
            patterns=fp32_norm_patterns,
            fully_shard_kwargs=fsdp2_kwargs,
        )

    # Pre-quantized / mixed-dtype models (e.g. an NVFP4 checkpoint loaded for LoRA) carry
    # non-float Parameters and keep-fp32 modules that the generic FSDP2 path can't shard
    # uniformly. Engage the quantized capability path ONLY when such params exist; pure-bf16
    # models take the original generic path unchanged. The nonfloat ``nn.Parameter.__new__``
    # patch is process-global and is restored via the context manager's ``finally`` (an
    # exception in ``fully_shard`` can no longer leave it patched).
    from axolotl.monkeypatch.accelerate.fsdp2_quantized import (
        cast_residual_fp32,
        model_has_float_logical_quantized_params,
        model_has_nonfloat_params,
        nonfloat_param_guard,
        shard_fp32_modules,
    )
    from axolotl.monkeypatch.fsdp2_qlora import apply_init_dtype_attrs_patch

    # Apply the quantized dtype/cast/sharding policy ONLY for float-logical torchao subclasses
    # (NVFP4Tensor/Float8Tensor/MXTensor) — the pre-quantized checkpoint case this path is for.
    # Plain bnb Params4bit QLoRA is excluded so cast_residual_fp32 does not downcast its fp32 LoRA.
    # The nn.Parameter.__new__ guard is separate: it is needed for ANY plain non-float param (uint8
    # packed, which includes bnb Params4bit) and stays gated on that.
    _quantized = model_has_float_logical_quantized_params(model)
    _needs_nonfloat_guard = model_has_nonfloat_params(model)
    if _needs_nonfloat_guard:
        # PatchManager applies this for fsdp2 + 4/8-bit configs; direct callers of
        # this function (tests, probes) would otherwise see FSDP2 cast packed bytes
        apply_init_dtype_attrs_patch()
    _guard = (
        nonfloat_param_guard(model)
        if _needs_nonfloat_guard
        else contextlib.nullcontext()
    )
    from axolotl.utils.nf4_loading import nf4_phase

    phase = nf4_phase("NF4 FSDP2 wrapping") if staged_nf4 else contextlib.nullcontext()
    with _guard, phase:
        if _quantized:
            # keep-fp32 modules (registered by model adapters, e.g. DSV4 mHC) get their own
            # fp32 shard group; remaining plain fp32 (PEFT LoRA) is cast to the compute dtype.
            shard_fp32_modules(model, fsdp2_kwargs)
            cast_residual_fp32(model)

        override_units: dict = {}
        root_kwargs = fsdp2_kwargs
        if precision is not None:
            override_units = plan_override_units(
                model,
                precision_overrides,
                head=head_no_wrap,
                direct_read=set(nf4_unwrapped_children) | set(tied_no_wrap),
            )
            root_kwargs = {**fsdp2_kwargs, "mp_policy": root_policy}
        checkpointed_layers = (
            _checkpointed_layers_to_skip(model, auto_wrap_policy)
            if auto_wrap_policy is not None
            else {}
        )
        # the wrapper takes the layer's unit, so it takes the layer's override too
        override_units = {
            _outermost_wrapper(module, checkpointed_layers): policy
            for module, policy in override_units.items()
        }

        if auto_wrap_policy is not None or override_units:
            for module in get_module_children_bottom_up(model)[:-1]:
                if (
                    module in checkpointed_layers
                    or module in nf4_unwrapped_children
                    or module in tied_no_wrap
                    or module in head_no_wrap
                ):
                    continue
                if isinstance(
                    module,
                    (nn.ModuleList, nn.ModuleDict, nn.ParameterList, nn.ParameterDict),
                ):
                    continue
                if is_peft_model and isinstance(module, LoraLayer):
                    log_bias_dtype_mismatch |= _process_lora_module_for_fsdp(module)
                unit_policy = override_units.get(module)
                if (
                    unit_policy is not None
                    or (auto_wrap_policy is not None and auto_wrap_policy(module))
                ) and not isinstance(module, FSDPModule):
                    carve_trainable_dtype(module, fsdp2_kwargs, pinned=no_carve)
                    if unit_policy is None:
                        fully_shard(module, **fsdp2_kwargs)
                    else:
                        fully_shard(
                            module, **{**fsdp2_kwargs, "mp_policy": unit_policy}
                        )

        carve_trainable_dtype(model, fsdp2_kwargs, pinned=no_carve)
        fully_shard(model, **_root_fully_shard_kwargs(model, root_kwargs))

    if log_bias_dtype_mismatch:
        LOG.warning(
            "Bias dtype mismatch detected in LoRA base linear layer. Bias parameters have been cast to weight dtype."
        )

    if fsdp2_plugin.cpu_ram_efficient_loading:
        if staged_nf4:
            from axolotl.monkeypatch.accelerate.fsdp2_nf4 import load_staged_nf4_state

            load_staged_nf4_state(
                accelerator,
                model,
                original_sd,
                offload_to_cpu=offload_to_cpu,
                local_state=ep_local_state,
            )
        else:
            fsdp2_load_full_state_dict(
                accelerator, model, original_sd, offload_to_cpu=offload_to_cpu
            )

    if fsdp2_plugin.cpu_ram_efficient_loading and not model_has_params4bit:
        # We re-register the buffers, as they may not be in the state_dict
        _restore_non_persistent_buffers(
            model, original_non_persistent_buffers, accelerator
        )

        # We need to tie the weights again, as call to `load_full_state_dict` breaks the tie
        # Needs to be called both here and above
        # removing this call makes the have slightly different loss
        # removing the call above leads to extra memory usage as explained in the comment above
        if hasattr(model, "tie_weights"):
            model.tie_weights()

    if getattr(model, "_axolotl_native_nvfp4_merge_aware_requested", False):
        _install_requested_native_nvfp4_merge_aware_lora_linears(model)

    if (
        getattr(model, "_axolotl_native_nvfp4_dynamic_input_gradients_requested", None)
        == "FSDP"
    ):
        from axolotl.monkeypatch.torchao_nvfp4_dynamic_ste import (
            install_fsdp_native_nvfp4_dynamic_input_stes,
        )

        install_fsdp_native_nvfp4_dynamic_input_stes(model)
        if not getattr(model, "_axolotl_native_nvfp4_dynamic_input_gradients", False):
            model._axolotl_merge_aware_unsupported = True
            LOG.warning(
                "NVFP4 MERGE WARNING: dynamic native NVFP4 input-gradient coverage "
                "is incomplete after FSDP2 wrapping; continuing without merged-NVFP4 "
                "parity guarantee."
            )

    return model


def patch_tied_keys_for_meta_device():
    """Patch _adjust_tied_keys_with_tied_pointers to skip meta tensors.

    Meta tensors all share data_ptr()==0, causing every parameter to be incorrectly
    grouped as "tied". Skipping them is safe since they have no real storage.
    """
    from collections import defaultdict

    from transformers import PreTrainedModel

    # recent transformers replaced data_ptr tie detection (_adjust_tied_keys_with_tied_pointers) with
    # config-driven get_expanded_tied_weights_keys; absent on the pinned version, so bail (nothing to patch).
    if not hasattr(PreTrainedModel, "_adjust_tied_keys_with_tied_pointers"):
        return

    def _patched_adjust_tied_keys_with_tied_pointers(self, missing_keys):
        param_pointers = defaultdict(list)
        for param_name, param_value in self.state_dict().items():
            if param_value.is_meta:
                continue
            param_pointers[param_value.data_ptr()].append(param_name)

        tied_param_names = [
            names
            for names in param_pointers.values()
            if len(names) > 1
            and not any(name in self.all_tied_weights_keys.keys() for name in names)
            and not all(name in missing_keys for name in names)
        ]

        tied_weights_keys_by_pointers = {
            param_name: group[0]
            for group in tied_param_names
            for param_name in group[1:]
        }
        self.all_tied_weights_keys.update(tied_weights_keys_by_pointers)

    PreTrainedModel._adjust_tied_keys_with_tied_pointers = (
        _patched_adjust_tied_keys_with_tied_pointers
    )


def patch_initialize_missing_keys_for_fsdp():
    """Patch _initialize_missing_keys to skip re-initialization on FSDP non-rank-0.

    When using cpu_ram_efficient_loading, non-rank-0 processes load weights on
    meta device and move them to CPU as empty tensors. Without this patch,
    initialize_weights() re-initializes ALL parameters (via guarded init
    functions), which is slow and uses extra RAM per process.

    The fix marks all params/buffers with _is_hf_initialized=True before calling
    the original method, so guarded init functions (init.normal_, init.zeros_,
    etc.) become no-ops on non-rank-0 processes. The real weights arrive later
    via FSDP broadcast from rank 0.

    Upstream fix: https://github.com/huggingface/transformers/pull/44473
    Remove this patch once transformers includes the fix in a stable release.
    """
    from transformers import PreTrainedModel
    from transformers.modeling_utils import is_fsdp_enabled, is_local_dist_rank_0

    if getattr(PreTrainedModel._initialize_missing_keys, "_axolotl_patched", False):
        return

    _original_initialize_missing_keys = PreTrainedModel._initialize_missing_keys

    def _patched_initialize_missing_keys(self, is_quantized: bool) -> None:
        if is_fsdp_enabled() and not is_local_dist_rank_0():
            for key in self.state_dict():
                try:
                    param_or_buffer = self.get_parameter_or_buffer(key)
                    param_or_buffer._is_hf_initialized = True
                except AttributeError:
                    pass  # may happen when handling pre-quantized weights
            self._is_hf_initialized = True

        _original_initialize_missing_keys(self, is_quantized)

    PreTrainedModel._initialize_missing_keys = _patched_initialize_missing_keys
    PreTrainedModel._initialize_missing_keys._axolotl_patched = True


def patch_move_missing_keys_meta_for_fsdp():
    """Stop transformers materializing the FULL model on every non-rank-0 rank during load.

    ``_move_missing_keys_from_meta_to_device`` has a branch ``is_fsdp_enabled() and not
    is_local_dist_rank_0() and not is_quantized`` that moves EVERY meta parameter to real CPU
    storage (``torch.zeros_like(param, device="cpu")``). For an unrecognized-quantizer checkpoint
    (NVFP4-modelopt → ``is_quantized=False``) on a large model, that puts the whole model on each
    non-rank-0 rank → ``world_size``× CPU RAM → OOM. axolotl's ``fsdp2_prepare_model`` immediately
    does ``model.to("meta")`` then broadcasts rank 0's weights, so the materialized params are
    pure waste. Keep params on meta (FSDP fills them); only buffers — computed in ``__init__`` and
    not broadcast — get real CPU storage.

    Caller MUST restrict this to frozen-base (adapter) runs: leaving base params on meta on
    non-rank-0 deadlocks the FSDP2 optimizer-state all-gather at checkpoint save for a FULL
    fine-tune (rank-0 real DTensors vs non-rank-0 meta). LoRA/qLoRA carry no base optimizer state,
    so the gather never touches these params.

    Trainable params created after the load (the adapters) must NOT stay on meta on non-rank-0:
    each rank draws its own expert-parallel adapter into them; see
    ``axolotl.loaders.utils.materialize_trainable_meta_params``."""
    from transformers import PreTrainedModel
    from transformers.integrations import (
        is_deepspeed_zero3_enabled,
        is_fsdp_enabled,
    )
    from transformers.modeling_utils import (
        _load_parameter_into_model,
        get_device,
        is_local_dist_rank_0,
    )

    if getattr(
        PreTrainedModel._move_missing_keys_from_meta_to_device,
        "_axolotl_patched",
        False,
    ):
        return

    def _patched_move_missing_keys(
        self, missing_keys, device_map, device_mesh, hf_quantizer
    ):
        is_quantized = hf_quantizer is not None
        if is_deepspeed_zero3_enabled() and not is_quantized:
            return

        if is_fsdp_enabled() and not is_local_dist_rank_0() and not is_quantized:
            # Params: leave on meta — FSDP broadcasts rank 0's real weights into them. (Upstream
            # materialized them all to cpu zeros here, OOMing large models.) Buffers still need real
            # storage, but they are small.
            for key, buffer in self.named_buffers():
                if buffer.is_meta:
                    value = torch.zeros_like(buffer, device="cpu")
                    _load_parameter_into_model(self, key, value)
            return

        for key in missing_keys - self.all_tied_weights_keys.keys():
            param = self.get_parameter_or_buffer(key)
            param_device = get_device(device_map, key, valid_torch_device=True)
            value = torch.empty_like(param, device=param_device)
            if device_mesh is not None:
                from transformers.modeling_utils import shard_and_distribute_module

                shard_and_distribute_module(
                    self,
                    value,
                    param,
                    key,
                    None,
                    False,
                    device_mesh.get_local_rank(),
                    device_mesh,
                )
            else:
                _load_parameter_into_model(self, key, value)
        for key, buffer in self.named_non_persistent_buffers():
            buffer_device = get_device(device_map, key, valid_torch_device=True)
            value = torch.empty_like(buffer, device=buffer_device)
            _load_parameter_into_model(self, key, value)

    PreTrainedModel._move_missing_keys_from_meta_to_device = _patched_move_missing_keys
    PreTrainedModel._move_missing_keys_from_meta_to_device._axolotl_patched = True
    LOG.info(
        "Patched transformers _move_missing_keys_from_meta_to_device: non-rank-0 params stay "
        "on meta (FSDP broadcast fills them) instead of full-model CPU materialization"
    )


def patch_accelerate_fsdp2():
    import accelerate

    accelerate.accelerator.fsdp2_prepare_model = fsdp2_prepare_model
    accelerate.accelerator.fsdp2_apply_ac = fsdp2_apply_ac
