"""Utilities for axolotl.loaders module"""

import contextlib
import importlib
from typing import Callable, Iterable, Type

import torch
import transformers
from transformers import AutoConfig, PretrainedConfig, PreTrainedModel

from axolotl.utils.dict import DictDefault
from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)


def get_module_class_from_name(
    module: torch.nn.Module, name: str
) -> Type[torch.nn.Module] | None:
    """Gets a class from a module by its name. Copied from `accelerate.utils.dataclasses`
    (https://github.com/huggingface/accelerate/blob/main/src/accelerate/utils/dataclasses.py#L2805).

    Args:
        module: The module to get the class from.
        name: The name of the class.

    Returns:
        The class type of the matching module, or `None` if no match is found.
    """
    modules_children = list(module.children())
    if module.__class__.__name__ == name:
        return module.__class__

    if len(modules_children) == 0:
        return None

    for child_module in modules_children:
        module_class = get_module_class_from_name(child_module, name)
        if module_class is not None:
            return module_class

    return None


def check_model_config(cfg: DictDefault, model_config: PretrainedConfig):
    """Validates and adjusts model config based on `axolotl` config.

    This function performs several important checks and adjustments:
        - Disables model caching for better memory efficiency
        - Handles multimodal model-specific configurations
        - Validates quantization settings
        - Ensures proper LoRA configuration when using adapters with new tokens

    Args:
        cfg: Dictionary mapping `axolotl` config keys to values.
        model_config: The model's configuration object from `transformers`.

    Raises:
        ValueError: If a multimodal model lacks text configuration, if GPTQ settings
            are inconsistent, or if LoRA `modules_to_save` is improperly configured
            with new tokens.
    """
    if hasattr(model_config, "use_cache"):
        model_config.use_cache = False

    if cfg.is_multimodal:
        # For multimodal configs, use_cache is set in the text_config
        if hasattr(model_config, "get_text_config"):
            text_config = model_config.get_text_config()
            if hasattr(text_config, "use_cache"):
                text_config.use_cache = False
        else:
            raise ValueError(
                "No text config found for multimodal model. Please raise an Issue with model details."
            )

        # Check if image_size is not set and load image size from model config if available
        if (
            cfg.image_size is None
            and hasattr(model_config, "vision_config")
            and hasattr(model_config.vision_config, "image_size")
        ):
            image_size = model_config.vision_config.image_size
            if isinstance(image_size, list):
                cfg.image_size = tuple(image_size)
            else:
                cfg.image_size = image_size
            LOG.debug(f"Loaded image size: {cfg.image_size} from model config")

    quant_config_exists = (
        hasattr(model_config, "quantization_config")
        and model_config.quantization_config
    )

    # Detect compressed-tensors config
    is_compressed_tensors_config = (
        quant_config_exists
        and model_config.quantization_config.get("quant_method") == "compressed-tensors"
    )

    if is_compressed_tensors_config:
        if model_config.quantization_config.get("config_groups"):
            LOG.warning(
                "Found `config_groups` in a compressed-tensors config. "
                "QAT integration with llmcompressor is not tested."
            )
        # Skip further quant checks for compressed-tensors
        return

    quant_config_method_is_gptq = (
        quant_config_exists
        and "quant_method" in model_config.quantization_config
        and model_config.quantization_config["quant_method"] == "gptq"
    )

    if cfg.gptq and not quant_config_method_is_gptq:
        raise ValueError(
            "model_config.quantization_config is not set or quant_method is not set to gptq. "
            "Please make sure to point to a GPTQ model."
        )

    lora_modules_to_save = get_linear_embedding_layers(model_config.model_type)
    if (
        cfg.adapter
        and cfg.tokens
        and (
            not cfg.lora_modules_to_save
            or not all(x in cfg.lora_modules_to_save for x in lora_modules_to_save)
        )
    ):
        lora_modules_to_save_joined = ", ".join(
            map(lambda x: f"`{x}`", lora_modules_to_save)
        )
        raise ValueError(
            "`lora_modules_to_save` not properly set when adding new tokens. "
            f"Please include [{lora_modules_to_save_joined}] in `lora_modules_to_save`."
        )

    if (
        cfg.tensor_parallel_size
        and cfg.tensor_parallel_size > 1
        and hasattr(model_config, "tie_word_embeddings")
        and model_config.tie_word_embeddings
    ):
        raise ValueError(
            "Tensor parallelism is incompatible with models configured with `tie_word_embeddings` enabled. "
            "Please use a model without `tie_word_embeddings`, or disable tensor parallelism."
        )


def _resolve_config_class(name: str) -> type:
    """A transformers config class name, or a dotted ``module.Class`` import path."""
    if "." not in name:
        return getattr(transformers, name)
    module_name, _, class_name = name.rpartition(".")
    return getattr(importlib.import_module(module_name), class_name)


def modelopt_hf_quant_config(model_name: str, config_kwargs: dict) -> dict | None:
    """The ``quantization_config`` a modelopt export records only in ``hf_quant_config.json``.

    Older modelopt exports (e.g. ``nvidia/Qwen3-235B-A22B-NVFP4``, modelopt 0.33) leave
    ``config.json`` without ``quantization_config``; newer ones write the same metadata in
    both files. Without it the checkpoint's packed weights load against an unquantized skeleton
    and fail with size mismatches."""
    import json

    from transformers.utils import cached_file

    try:
        path = cached_file(
            model_name,
            "hf_quant_config.json",
            revision=config_kwargs.get("revision"),
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
    except (OSError, ValueError):
        return None
    if not path:
        return None
    with open(path, encoding="utf-8") as handle:
        exported = json.load(handle)
    quantization = exported.get("quantization") or {}
    producer = exported.get("producer") or {}
    if producer.get("name") != "modelopt" or not quantization.get("quant_algo"):
        return None
    group_size = quantization.get("group_size", 16)
    if quantization["quant_algo"] == "NVFP4":
        spec = {
            "dynamic": False,
            "num_bits": 4,
            "type": "float",
            "group_size": group_size,
        }
        groups = {
            "group_0": {
                "input_activations": dict(spec),
                "weights": dict(spec),
                "targets": ["Linear"],
            }
        }
    else:
        groups = {}
    config = {
        "config_groups": groups,
        "ignore": list(quantization.get("exclude_modules") or []),
        "quant_algo": quantization["quant_algo"],
        "producer": producer,
        "quant_method": "modelopt",
    }
    if quantization.get("kv_cache_quant_algo") == "FP8":
        config["kv_cache_scheme"] = {"dynamic": False, "num_bits": 8, "type": "float"}
    LOG.info(
        "%s: config.json has no quantization_config; using modelopt %s metadata from "
        "hf_quant_config.json",
        model_name,
        quantization["quant_algo"],
    )
    return config


def load_model_config(cfg: DictDefault) -> PretrainedConfig:
    """Loads and configures a model configuration from HuggingFace or local sources.

    This function determines the appropriate model config source, loads it, applies any
    necessary overrides, and validates it for compatibility with the `axolotl` config.

    If `cfg.cls_model_config` is set, a custom config class from transformers will be
    used instead of `AutoConfig` (e.g., 'LlamaConfig', 'MistralConfig').

    Args:
        cfg: Dictionary mapping `axolotl` config keys to values.

    Returns:
        A configured model configuration object (`AutoConfig` instance), or a simple
            dictionary configuration for special cases like Mamba models.

    Raises:
        ValueError: If configuration loading fails for reasons other than special cases
            that are handled (e.g., Mamba models).
    """
    model_config_name = cfg.base_model_config or cfg.base_model
    if not model_config_name and cfg.tokenizer_config:
        model_config_name = cfg.tokenizer_config
    trust_remote_code = cfg.trust_remote_code is True
    config_kwargs = {}
    if cfg.revision_of_model:
        config_kwargs["revision"] = cfg.revision_of_model
    if cfg.num_labels:
        # num_labels is used to initialize classifier models
        config_kwargs["num_labels"] = cfg.num_labels

    config_cls = AutoConfig
    if cfg.cls_model_config:
        config_cls = _resolve_config_class(cfg.cls_model_config)

    model_config = config_cls.from_pretrained(
        model_config_name,
        trust_remote_code=trust_remote_code,
        **config_kwargs,
    )

    # FLA registers colliding model types when imported for its attention kernels.
    native_mamba_configs = {
        "mamba": "MambaConfig",
        "mamba2": "Mamba2Config",
        "falcon_mamba": "FalconMambaConfig",
    }
    if (
        config_cls is AutoConfig
        and type(model_config).__module__.startswith("fla.")
        and model_config.model_type in native_mamba_configs
    ):
        native_config = getattr(
            transformers, native_mamba_configs[model_config.model_type]
        )
        model_config = native_config.from_pretrained(
            model_config_name,
            trust_remote_code=trust_remote_code,
            **config_kwargs,
        )

    if getattr(model_config, "quantization_config", None) is None:
        # the sidecar describes the weights, which base_model_config may not ship
        for source in dict.fromkeys((cfg.base_model, model_config_name)):
            if not source:
                continue
            quantization_config = modelopt_hf_quant_config(source, config_kwargs)
            if quantization_config is not None:
                model_config.quantization_config = quantization_config
                break

    if cfg.overrides_of_model_config:
        for key, val in cfg.overrides_of_model_config.items():
            setattr(model_config, key, val)

    check_model_config(cfg, model_config)

    return model_config


def ensure_dtype(
    model: PreTrainedModel,
    dtype: torch.dtype = torch.bfloat16,
    keep: Callable[[str], bool] | None = None,
):
    """Ensures all modules in the model, except those named by ``keep``, are converted to
    the specified data type."""
    for name, module in model.named_modules():
        if keep is not None and keep(name):
            continue
        weight_mismatch = False
        with contextlib.suppress(AttributeError):
            weight_mismatch = module.weight.dtype != dtype

        bias_mismatch = False
        with contextlib.suppress(AttributeError):
            bias_mismatch = module.bias.dtype != dtype

        if weight_mismatch:
            LOG.debug(
                f"Converting module {name}.weight: {module.weight.dtype} -> {dtype}"
            )
        if bias_mismatch:
            LOG.debug(f"Converting module {name}.bias: {module.bias.dtype} -> {dtype}")
        if weight_mismatch or bias_mismatch:
            if keep is None:
                module.to(dtype)
            else:
                _to_dtype_except(module, name, dtype, keep)


def _to_dtype_except(
    module: torch.nn.Module,
    prefix: str,
    dtype: torch.dtype,
    keep: Callable[[str], bool],
):
    # module.to() would recurse into kept children, e.g. a LoRA wrapper's lora_A/lora_B
    for name, submodule in module.named_modules(prefix=prefix):
        if keep(name):
            continue
        for param in submodule.parameters(recurse=False):
            if param.is_floating_point():
                param.data = param.data.to(dtype)
        for buffer_name, buffer in submodule.named_buffers(recurse=False):
            if buffer.is_floating_point():
                setattr(submodule, buffer_name, buffer.to(dtype))


def _cpu_storage_like(tensor: torch.Tensor) -> torch.Tensor | None:
    """Real CPU storage matching a plain tensor's shape/dtype, or ``None`` for an opaque subclass."""
    if type(tensor) not in (torch.Tensor, torch.nn.Parameter):
        return None
    try:
        return torch.zeros_like(tensor, device="cpu")
    except (NotImplementedError, RuntimeError):
        # some dtypes (e.g. float4_e2m1fn_x2) have no CPU fill kernel
        return torch.empty_like(tensor, device="cpu")


def materialize_trainable_meta_params(model: torch.nn.Module) -> list[str]:
    """Gives meta-device trainable params real CPU storage, so every rank can hold its own
    adapter draw: expert parallelism shards each rank's own expert adapter, not rank 0's."""
    from torch.distributed.tensor import DTensor

    replacements: dict[int, torch.nn.Parameter] = {}
    materialized: list[str] = []
    skipped: list[str] = []

    for name, param in model.named_parameters():
        if not (param.requires_grad and param.is_meta):
            continue

        if isinstance(param, DTensor):
            cpu_local = _cpu_storage_like(param._local_tensor)
            storage = (
                None
                if cpu_local is None
                else DTensor.from_local(
                    cpu_local,
                    param.device_mesh,
                    param.placements,
                    run_check=False,
                    shape=param.shape,
                    stride=param.stride(),
                )
            )
            kind = f"DTensor over {type(param._local_tensor).__name__}"
        else:
            storage = _cpu_storage_like(param)
            kind = type(param).__name__

        if storage is None:
            skipped.append(f"{name} ({kind})")
            continue
        replacements[id(param)] = torch.nn.Parameter(storage)
        materialized.append(name)

    # only non-rank-0 has anything to do here, where LOG's main-process default drops every line
    if skipped:
        LOG.warning(
            f"{len(skipped)} trainable params are on meta and cannot be materialized on "
            f"CPU; this rank cannot hold its own values for them: {skipped[:5]}",
            main_process_only=False,
        )

    if not materialized:
        return materialized

    # meta -> cpu is not a compatible shallow copy, so `.data =` raises and the object is swapped
    for module in model.modules():
        for attr, param in module._parameters.items():
            if param is not None and id(param) in replacements:
                module._parameters[attr] = replacements[id(param)]

    LOG.info(
        f"materialized {len(materialized)} trainable meta params on CPU",
        main_process_only=False,
    )

    return materialized


def host_resident_no_placement_params(
    model: torch.nn.Module,
) -> dict[str, torch.nn.Parameter]:
    """The model's ``_no_placement_params`` that currently live in host RAM, by name."""
    suffixes = getattr(model, "_no_placement_params", None) or []
    return {
        name: param
        for name, param in model.named_parameters()
        if param.device.type == "cpu"
        and any(name.endswith(suffix) for suffix in suffixes)
    }


def to_device_except(
    model: torch.nn.Module,
    device: torch.device | str,
    keep: Iterable[torch.nn.Parameter],
) -> None:
    """``model.to(device)`` that leaves the ``keep`` parameters where they are."""
    keep_ids = {id(param) for param in keep}
    # Module._apply skips None entries, and nulling the slot keeps parameter order intact
    held: list[tuple[torch.nn.Module, str, torch.nn.Parameter]] = []
    try:
        for module in model.modules():
            for attr, param in module._parameters.items():
                if param is not None and id(param) in keep_ids:
                    held.append((module, attr, param))
        for module, attr, _ in held:
            module._parameters[attr] = None
        model.to(device)
    finally:
        for module, attr, param in held:
            module._parameters[attr] = param


def get_linear_embedding_layers(model_type: str) -> list[str]:
    """Returns layer names of linear embeddings needed for LoRA based on model type."""
    if model_type == "gpt_neox":
        return ["embed_in", "lm_head"]
    if model_type == "falcon":
        return ["word_embeddings", "lm_head"]
    if model_type == "nemotron_h":
        return ["embeddings", "lm_head"]
    if model_type == "bailing_hybrid":
        return ["word_embeddings", "lm_head"]
    if model_type == "cohere_asr":
        return ["embed_tokens", "proj_out"]
    if model_type == "cohere_asr_v2":
        return ["embed_tokens", "proj_out"]
    return ["embed_tokens", "lm_head"]
