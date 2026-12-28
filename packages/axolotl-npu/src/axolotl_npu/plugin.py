"""Axolotl plugin entry point for Ascend NPU hosts."""

from __future__ import annotations

import logging

from axolotl.integrations.base import BasePlugin

from . import config as npu_config, device as npu_device, patches as npu_patches
from ._util import cfg_get

LOG = logging.getLogger(__name__)


def is_npu_active() -> bool:
    return npu_device.is_npu_active()


def validate_device_family():
    return npu_device.validate_device_family()


def validate_npu_config(cfg):
    return npu_config.validate_npu_config(cfg)


def install_patches(cfg=None):
    return npu_patches.install_patches(cfg)


class NpuPlugin(BasePlugin):
    """Enable Ascend NPU support via config gating and process-local patches."""

    def register(self, cfg: dict):
        if not is_npu_active():
            return
        if not validate_device_family():
            return
        validate_npu_config(cfg)
        install_patches(cfg)

    def on_config_validation_error(self, cfg: dict):
        # Only restore wrappers installed by this plugin that are still owned by
        # this plugin; foreign plugin/user overrides are preserved by
        # ``uninstall_patches``.
        if not npu_patches.has_installed_patches():
            return
        LOG.debug(
            "axolotl-npu observed a config validation error; restoring "
            "plugin-owned patches"
        )
        if not npu_patches.uninstall_patches():
            LOG.warning(
                "axolotl-npu could not restore all plugin-owned patches after a "
                "config validation error: %s",
                npu_patches.get_uninstall_failures(),
            )

    def get_input_args(self) -> str | None:
        """Expose ``inference`` only on hosts where the NPU plugin is active.

        On CUDA/CPU hosts the upstream schema stays untouched (no plugin
        fields are injected); upstream ``merge_input_args`` treats ``None`` as
        an empty contribution.
        """
        if not is_npu_active():
            return None
        return "axolotl_npu.args.NpuArgs"

    def get_training_args(self, cfg) -> dict | None:
        if is_npu_active() and cfg_get(cfg, "optimizer") == "adamw_torch_fused":
            return {"optim": "adamw_torch_npu_fused"}
        return None
