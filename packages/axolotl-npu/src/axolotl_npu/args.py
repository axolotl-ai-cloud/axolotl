"""Pydantic input-argument mixin contributed by the Ascend NPU plugin.

``BasePlugin.get_input_args()`` is the supported extension point used by
``axolotl.integrations.config.merge_input_args()``. Returning the dotted path
of :class:`NpuArgs` from :meth:`axolotl_npu.plugin.NpuPlugin.get_input_args`
makes the dynamically merged ``AxolotlInputConfig`` /
``AxolotlConfigWCapabilities`` schema declare ``inference`` so Pydantic keeps
the field instead of dropping it as an unknown extra.

Default is ``False`` (training). ``axolotl inference`` calls
``load_cfg(config, inference=True)`` and the CLI flag survives validation;
YAML configs that declare ``inference: true`` also keep it under
``strict: true``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class NpuArgs(BaseModel):
    """Configuration fields contributed by the ``axolotl-npu`` plugin."""

    inference: bool = Field(
        default=False,
        json_schema_extra={
            "description": (
                "Whether the configuration is loaded for inference. "
                "Defaults to false (training)."
            )
        },
    )
