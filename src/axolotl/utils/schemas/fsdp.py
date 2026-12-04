"""
FSDP Configuration Schema
"""

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


class FSDP2PolicyFields(BaseModel):
    """FSDP2 MixedPrecisionPolicy fields; unset fields keep the run's value."""

    model_config = ConfigDict(extra="forbid")

    param_dtype: Literal["float32", "bfloat16", "float16", "native"] | None = Field(
        default=None,
        description="Dtype parameters are all-gathered and computed in. `native` keeps each parameter's own dtype.",
    )
    reduce_dtype: Literal["float32", "bfloat16", "float16", "native"] | None = Field(
        default=None,
        description="Dtype gradients are reduce-scattered in. `native` uses param_dtype.",
    )
    output_dtype: Literal["float32", "bfloat16", "float16", "native"] | None = Field(
        default=None,
        description="Dtype the unit's forward outputs are cast to. `native` leaves them as computed.",
    )
    cast_forward_inputs: bool | None = Field(
        default=None,
        description="Cast the unit's floating-point forward inputs to param_dtype.",
    )


class FSDP2PolicyOverride(FSDP2PolicyFields):
    """Policy for selected modules; unset fields inherit from the default policy."""

    modules: list[str] | None = Field(
        default=None,
        description=(
            "fnmatch patterns on fully qualified module names as the FSDP2 wrap sees them "
            "(`_checkpoint_wrapped_module.` removed; `*` also matches dots). `$root` "
            "selects the root unit, which holds the LM head, embeddings and final norm."
        ),
    )
    classes: list[str] | None = Field(
        default=None,
        description="Class-name patterns, matched like fp32_norm_classes.",
    )

    @model_validator(mode="after")
    def check_override(self):
        if not (self.modules or self.classes):
            raise ValueError(
                "mixed_precision_policy override needs `modules` and/or `classes`"
            )
        if all(getattr(self, key) is None for key in FSDP2PolicyFields.model_fields):
            raise ValueError(
                "mixed_precision_policy override needs at least one of "
                f"{list(FSDP2PolicyFields.model_fields)}"
            )
        return self


class FSDP2MixedPrecisionPolicy(FSDP2PolicyFields):
    """Default FSDP2 policy for every unit plus per-module overrides."""

    output_dtype: Literal["float32", "bfloat16", "float16", "native"] | None = Field(
        default=None,
        description=(
            "Dtype the model's output is cast to: applies to the root unit only. Inner "
            "units' outputs change only through overrides. `native` leaves it as computed."
        ),
    )
    overrides: list[FSDP2PolicyOverride] | None = Field(
        default=None,
        description=(
            "Per-module policies, first match wins. A matched module becomes its own "
            "FSDP2 unit. The LM head cannot be selected (it stays in the root unit; use "
            "`$root`), nor modules already sharded by fp32_norms or expert parallelism."
        ),
    )


class FSDPConfig(BaseModel):
    """
    FSDP Configuration Schema
    """

    fsdp_version: int | None = Field(
        validation_alias=AliasChoices("fsdp_version", "version"),
        default=None,
        json_schema_extra={"description": "FSDP version"},
    )
    activation_checkpointing: bool | None = Field(
        default=None,
        description="Deprecated: use `activation_checkpointing: {implementation: fsdp}`.",
    )
    offload_params: bool | None = Field(
        default=None,
        description="Offload parameters to CPU to reduce GPU memory usage",
    )
    cpu_ram_efficient_loading: bool | None = Field(
        default=None,
        description="Enable CPU RAM efficient loading to reduce memory usage during model loading",
    )
    cpu_offload_pin_memory: bool | None = Field(
        default=None,
        description="Disabling this enables swap memory usage for resource-constrained setups when offload_params is enabled.",
    )
    state_dict_type: (
        Literal["FULL_STATE_DICT", "LOCAL_STATE_DICT", "SHARDED_STATE_DICT"] | None
    ) = Field(
        default=None,
        description="Type of state dict to use for saving/loading checkpoints",
    )
    final_state_dict_type: (
        Literal["FULL_STATE_DICT", "LOCAL_STATE_DICT", "SHARDED_STATE_DICT"] | None
    ) = Field(
        default=None,
        description="Final state dict type to use after training completion",
    )

    auto_wrap_policy: Literal["TRANSFORMER_BASED_WRAP", "SIZE_BASED_WRAP"] | None = (
        Field(
            default=None,
            description="Policy for automatically wrapping modules with FSDP",
        )
    )
    transformer_layer_cls_to_wrap: str | None = Field(
        default=None,
        description="Class name of transformer layers to wrap (e.g., 'LlamaDecoderLayer')",
    )

    min_num_params: int | None = Field(
        default=None,
        ge=1,
        description="Minimum parameter count a module must have to be wrapped under the SIZE_BASED_WRAP policy",
    )

    reshard_after_forward: bool | None = Field(
        default=None,
        description="Reshard parameters after forward pass to save memory",
    )
    mixed_precision_policy: str | FSDP2MixedPrecisionPolicy | None = Field(
        default=None,
        description=(
            "FSDP2 mixed-precision policy as a mapping of param_dtype, reduce_dtype, "
            "output_dtype, cast_forward_inputs and overrides; unset fields keep the "
            "policy derived from bf16/fp16. output_dtype applies to the model output "
            "(root unit) only. A string value is accepted but has no effect."
        ),
    )

    @model_validator(mode="after")
    def validate_size_based_wrap(self):
        if self.auto_wrap_policy == "SIZE_BASED_WRAP" and self.min_num_params is None:
            raise ValueError(
                "fsdp_config.min_num_params is required when auto_wrap_policy is SIZE_BASED_WRAP"
            )
        return self
