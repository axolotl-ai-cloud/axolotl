"""
utils to get GPU info for the current environment
"""

import os
from importlib.metadata import version

import torch
from accelerate.utils.environment import (
    check_cuda_p2p_ib_support as accelerate_check_cuda_p2p_ib_support,
)
from packaging.version import Version, parse
from transformers.utils import is_torch_bf16_gpu_available

from axolotl.utils.logging import get_logger
from axolotl.utils.precision.fsdp2 import fsdp2_uses_half_params

LOG = get_logger(__name__)


def check_cuda_p2p_ib_support():
    if not accelerate_check_cuda_p2p_ib_support():
        return False
    if not check_cuda_p2p_support():
        return False
    return True


def check_cuda_p2p_support() -> bool:
    try:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError:
        return True

    if world_size > 1:
        node_world_size = int(os.environ.get("NODE_WORLD_SIZE", "8"))
        local_other_rank = (local_rank // node_world_size) * node_world_size
        local_other_rank += 1 if (local_rank % node_world_size) == 0 else 0
        try:
            can_p2p = torch.cuda.can_device_access_peer(local_rank, local_other_rank)
        except AssertionError as exc:
            # some sort of logic error in indexing processes, assume p2p is fine for now
            LOG.warning(exc)
            return True
        return can_p2p

    return True


def is_bf16_natively_supported() -> bool:
    """`is_torch_bf16_gpu_available`, but on CUDA count only native bf16 (Ampere+).

    `torch.cuda.is_bf16_supported()` also counts emulated bf16 by default, which is
    True on Turing/Volta GPUs (e.g. T4) where bf16 runs far slower than fp16.
    """
    if torch.cuda.is_available():
        return torch.cuda.is_bf16_supported(including_emulation=False)
    return is_torch_bf16_gpu_available()


def fp16_fallback_conflict(cfg) -> str | None:
    """The explicit setting that rules out the `bf16: auto` fp16 fallback, if any.

    Without native bf16, `bf16: auto` falls back to fp16 AMP, plus `float32: true`
    for full fine-tunes. When that would contradict the config, `auto` keeps
    emulated bf16 instead.
    """
    if cfg.bfloat16:
        return "`bfloat16: true`"
    if cfg.float16:
        return None
    if cfg.fp16 is False:
        if cfg.cut_cross_entropy:
            return "`cut_cross_entropy: true` with `fp16: false`"
        return None
    if cfg.adapter:
        if (
            cfg.adapter in ("lora", "qlora")
            and cfg.peft_autocast_adapter_dtype is False
            and not cfg.lora_fp32_gradients
        ):
            return "`peft_autocast_adapter_dtype: false` without FP32 LoRA gradients"
        return None
    if cfg.float32 is False:
        return "`float32: false`"
    if cfg.cut_cross_entropy and not fsdp2_uses_half_params(
        cfg.fsdp_config, autocast=True
    ):
        return "`cut_cross_entropy: true` without half-precision FSDP2 parameters"
    return None


def get_package_version(package: str) -> Version:
    version_str = version(package)
    return parse(version_str)


def is_package_version_ge(package: str, version_: str) -> bool:
    package_version = get_package_version(package)
    return package_version >= parse(version_)
