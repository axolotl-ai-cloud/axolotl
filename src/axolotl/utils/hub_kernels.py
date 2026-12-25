"""Hub kernels Axolotl loads, and the ones a given config needs.

The pins Axolotl owns default to the constants here, and the load sites read them
through ``kernel_pin``. The ``hub_kernel_pins`` config field and the
``axolotl.hub_kernel_pins`` entry-point group replace a default. Pins that
transformers owns are read from transformers when asked for, so an offline bundle
built from this module holds the same refs the runtime resolves.

Selection has two stages. ``select_ops`` decides which kernel ops a validated
config uses and which implementation each one runs. ``op_artifacts`` maps one op
to the Hub repos and refs that implementation loads.

Importing this module stays cheap: transformers, kernels and torch are imported
inside the functions that need them.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Any, Collection, Iterable, Mapping

KERNELS_PLUGIN = "axolotl.integrations.kernels.KernelsPlugin"

GPU_ALIASES = {
    "ampere": "sm_80",
    "ada": "sm_89",
    "hopper": "sm_90",
    "blackwell": "sm_100",
    "blackwell-rtx": "sm_120",
}


@dataclass(frozen=True)
class HubKernel:
    """A kernel repo pinned to a major version (branch ``vN``) or a revision."""

    repo_id: str
    version: int | None = None
    revision: str | None = None

    def __post_init__(self):
        if (self.version is None) == (self.revision is None):
            raise ValueError(f"{self.repo_id}: set exactly one of version and revision")

    @property
    def ref(self) -> str:
        """The git ref ``kernels`` resolves this pin through."""
        return self.revision if self.revision is not None else f"v{self.version}"

    @property
    def load_kwargs(self) -> dict[str, Any]:
        if self.revision is not None:
            return {"revision": self.revision}
        return {"version": self.version}


@dataclass(frozen=True)
class KernelOp:
    """An op the config uses, the implementation the load path applies for it,
    and the implementations it can switch to on the target."""

    op: str
    impl: str
    allowed: tuple[str, ...] = ()
    # what the config asked for, when its validation loads that kernel too
    requested: str | None = None


@dataclass(frozen=True)
class KernelRequest:
    kernel: HubKernel
    reason: str
    op: str | None = None
    # False when the runtime falls back if the target has no build of the kernel
    required: bool = True


@dataclass(frozen=True)
class ModelFacts:
    """What selection needs to know about the base model's architecture."""

    model_type: str | None = None
    compatible_flash_implementations: tuple[str, ...] | None = None
    has_causal_conv: bool = False


# transformers maps sonic-moe to version 4, which faults in the B200 training backward
SONIC_MOE = HubKernel("kernels-community/sonic-moe", revision="ep-support")
DEEP_GEMM = HubKernel("kernels-community/deep-gemm", revision="v2")
CAUSAL_CONV1D = HubKernel("kernels-community/causal-conv1d", version=2)
FLA_MAMBA_SSM = HubKernel("kernels-community/mamba-ssm", version=4)
TREE_ATTENTION_FALLBACK = HubKernel("kernels-community/flash-attn2", version=3)
# TRL's `_flash_attn`: FA3 has no Blackwell kernels, so compute capability 10+ gets FA4
TRL_TREE_ATTENTION = HubKernel("kernels-community/flash-attn3", version=1)
TRL_TREE_ATTENTION_SM100 = HubKernel("kernels-community/flash-attn4", version=1)

# the distribution transformers uses in place of the Hub kernel when it is installed
FLASH_ATTENTION_PACKAGES = {
    "flash_attention_2": "flash-attn",
    "flash_attention_3": "flash-attn-3",
    "flash_attention_4": "flash-attn-4",
}
# the flash requests config validation loads on the target
VALIDATED_FLASH_ATTENTION = ("flash_attention_2", "flash_attention_3")

PIN_ENTRY_POINT_GROUP = "axolotl.hub_kernel_pins"

# Only the kernels Axolotl loads itself: TRL and transformers resolve their own refs,
# so replacing those here would change the bundle and not what training loads.
DEFAULT_PINS: dict[str, HubKernel] = {
    "sonic-moe": SONIC_MOE,
    "deep-gemm": DEEP_GEMM,
    "causal-conv1d": CAUSAL_CONV1D,
    "mamba-ssm": FLA_MAMBA_SSM,
    "tree-attention-fallback": TREE_ATTENTION_FALLBACK,
}

_config_pins: dict[str, HubKernel] = {}


def parse_pin(value: Any) -> HubKernel:
    """A pin from ``org/name@ref`` or a ``repo_id`` + ``version``/``revision`` mapping."""
    if isinstance(value, HubKernel):
        return value
    if isinstance(value, Mapping):
        try:
            return HubKernel(**value)
        except TypeError as err:
            raise ValueError(
                f"{dict(value)!r}: use repo_id with version or revision"
            ) from err
    if isinstance(value, str):
        repo_id, _, ref = (part.strip() for part in value.partition("@"))
        if "/" in repo_id and ref:
            return HubKernel(repo_id, revision=ref)
    raise ValueError(
        f"{value!r}: use 'org/name@ref' or a mapping of repo_id with version or revision"
    )


def parse_pins(pins: Mapping[str, Any] | None, source: str) -> dict[str, HubKernel]:
    """Validate replacement pins by name; ``source`` names them in errors."""
    parsed = {}
    for name, value in (pins or {}).items():
        if name not in DEFAULT_PINS:
            raise ValueError(
                f"{source}: unknown hub kernel pin {name!r}; "
                f"known pins: {', '.join(DEFAULT_PINS)}"
            )
        try:
            parsed[name] = parse_pin(value)
        except ValueError as err:
            raise ValueError(f"{source}: {name}: {err}") from err
    return parsed


@functools.cache
def _entry_point_pins() -> dict[str, HubKernel]:
    from importlib.metadata import entry_points

    pins: dict[str, HubKernel] = {}
    for point in entry_points(group=PIN_ENTRY_POINT_GROUP):
        source = f"entry point {point.value}"
        (pin,) = parse_pins({point.name: point.load()}, source).values()
        if pins.setdefault(point.name, pin) != pin:
            raise ValueError(
                f"{source}: {point.name} is already pinned to "
                f"{pins[point.name].repo_id}@{pins[point.name].ref} by another package"
            )
    return pins


def set_config_pins(pins: Mapping[str, Any] | None) -> None:
    """Replace the process's config-level pins with a config's ``hub_kernel_pins``."""
    parsed = parse_pins(pins, "hub_kernel_pins")
    _config_pins.clear()
    _config_pins.update(parsed)


def kernel_pin(name: str) -> HubKernel:
    """The pin a load site uses: the config's, else an entry point's, else the default."""
    if name in _config_pins:
        return _config_pins[name]
    return _entry_point_pins().get(name, DEFAULT_PINS[name])


def pin_is_replaced(name: str) -> bool:
    return kernel_pin(name) != DEFAULT_PINS[name]


def pin_load_kwargs(name: str) -> dict[str, Any]:
    """``kernels.get_kernel`` arguments for the pin ``name``.

    A replaced pin is a repo the user or an installed package chose, so it is put on
    the trust allowlist: kernels refuses a publisher the Hub does not mark as trusted.
    """
    pin = kernel_pin(name)
    kwargs = dict(pin.load_kwargs)
    if pin_is_replaced(name):
        kwargs["trust_remote_code"] = [pin.repo_id]
    return kwargs


def _tree_attention_kernel(impl: str) -> HubKernel | None:
    if impl == "flash_attention_2":
        return kernel_pin("tree-attention-fallback")
    return {
        "flash_attention_3": TRL_TREE_ATTENTION,
        "flash_attention_4": TRL_TREE_ATTENTION_SM100,
    }.get(impl)


def parse_target_gpu(value: str | None) -> str | None:
    """A declared GPU as a compute capability in the ``sm_90`` form.

    Accepts ``sm90``, ``sm_90``, ``9.0`` and the generation names in
    ``GPU_ALIASES``.
    """
    if not value or not value.strip():
        return None
    value = value.strip().lower()
    if value in GPU_ALIASES:
        return GPU_ALIASES[value]
    match = re.fullmatch(r"sm_?(\d+)(\d)", value) or re.fullmatch(r"(\d+)\.(\d)", value)
    if not match:
        raise ValueError(
            f"unknown GPU {value!r}: use smNN (sm80, sm90, sm100, sm120), a compute "
            f"capability such as 9.0, or one of {', '.join(GPU_ALIASES)}"
        )
    return f"sm_{int(match.group(1))}{match.group(2)}"


def capability_tuple(compute_capability: str | None) -> tuple[int, int] | None:
    """``sm_90`` as ``(9, 0)``, for comparisons."""
    if compute_capability is None:
        return None
    match = re.fullmatch(r"sm_(\d+)(\d)", compute_capability)
    if not match:
        raise ValueError(f"not a compute capability: {compute_capability!r}")
    return int(match.group(1)), int(match.group(2))


def model_facts(model_type: str | None) -> ModelFacts:
    """Read the facts off transformers' modeling module for ``model_type``."""
    if not model_type:
        return ModelFacts()
    import importlib

    try:
        module = importlib.import_module(
            f"transformers.models.{model_type}.modeling_{model_type}"
        )
    except ImportError:
        return ModelFacts(model_type=model_type)
    from transformers import PreTrainedModel

    compatible = None
    for value in vars(module).values():
        if (
            isinstance(value, type)
            and issubclass(value, PreTrainedModel)
            and value.__module__ == module.__name__
            and vars(value).get("_compatible_flash_implementations") is not None
        ):
            compatible = tuple(vars(value)["_compatible_flash_implementations"])
            break
    return ModelFacts(
        model_type=model_type,
        compatible_flash_implementations=compatible,
        has_causal_conv=hasattr(module, "causal_conv1d_fn")
        or hasattr(module, "causal_conv1d_update"),
    )


def effective_attention(
    attn_implementation: str | None, model: ModelFacts, device: str = "cuda"
) -> str | None:
    """``attn_implementation`` after transformers' model-declared flash rewrite.

    A flash request the model does not list becomes the model's first listed
    implementation that ships builds for ``device``.
    """
    compatible = model.compatible_flash_implementations
    if not attn_implementation or compatible is None:
        return attn_implementation
    if attn_implementation in compatible:
        return attn_implementation
    from transformers.modeling_flash_attention_utils import (
        FLASH_ATTN_KERNEL_DEVICES,
        FLASH_ATTN_KERNEL_FALLBACK,
    )
    from transformers.utils.generic import is_flash_attention_requested

    if not is_flash_attention_requested(
        requested_attention_implementation=attn_implementation
    ):
        return attn_implementation
    supported = [
        impl
        for impl in compatible
        if device
        in FLASH_ATTN_KERNEL_DEVICES.get(
            FLASH_ATTN_KERNEL_FALLBACK.get(impl, impl), (device,)
        )
    ]
    return (supported or list(compatible))[0]


def attention_kernel(attn_implementation: str | None) -> HubKernel | None:
    """The hub kernel transformers loads for ``attn_implementation``, if any."""
    if not attn_implementation:
        return None
    from transformers.integrations.hub_kernels import (
        get_attn_kernel_version,
        is_kernel,
    )
    from transformers.modeling_flash_attention_utils import (
        FLASH_ATTN_KERNEL_FALLBACK,
    )

    name = attn_implementation.split("|")[-1]
    name = FLASH_ATTN_KERNEL_FALLBACK.get(name, name)
    if not is_kernel(name):
        return None
    repo_id, _, revision = name.split(":")[0].strip().partition("@")
    repo_id, revision = repo_id.strip(), revision.strip()
    if revision:
        return HubKernel(repo_id, revision=revision)
    return HubKernel(repo_id, version=get_attn_kernel_version(repo_id))


def lazy_kernels() -> dict[str, HubKernel]:
    """transformers' named kernels (``lazy_load_kernel``) as Axolotl loads them."""
    from transformers.integrations.hub_kernels import _HUB_KERNEL_MAPPING

    kernels = {}
    for name, entry in _HUB_KERNEL_MAPPING.items():
        revision = entry.get("revision")
        version = entry.get("version")
        if revision is None and version is None:
            version = 1
        kernels[name] = HubKernel(
            entry["repo_id"],
            version=None if revision is not None else int(version),
            revision=None if revision is None else str(revision),
        )
    kernels["sonic-moe"] = kernel_pin("sonic-moe")
    return kernels


def kernelize_kernels(
    device: str = "cuda", capability: str | None = None
) -> list[HubKernel]:
    """Every repo ``use_kernels`` can swap a layer to on ``device``.

    With a ``capability``, entries for other compute capabilities are left out.
    """
    from kernels import LayerRepository
    from transformers.integrations.hub_kernels import get_kernel_mapping_transformers

    from axolotl.monkeypatch.kernelize_fixes import _with_compatible_kernel_versions

    found: dict[HubKernel, None] = {}

    def visit(node):
        if isinstance(node, dict):
            for value in node.values():
                visit(value)
        elif isinstance(node, LayerRepository):
            found[
                HubKernel(
                    node._repo_id,
                    version=None if node._revision is not None else node._version,
                    revision=node._revision,
                )
            ] = None

    known = capability_tuple(capability)
    encoded = None if known is None else known[0] * 10 + known[1]

    def matches(key) -> bool:
        # a key is a device name, or a kernels Device narrowed to a capability range
        if getattr(key, "type", key) != device:
            return False
        properties = getattr(key, "properties", None)
        low = getattr(properties, "min_capability", None)
        high = getattr(properties, "max_capability", None)
        return encoded is None or (
            (low is None or low <= encoded) and (high is None or encoded <= high)
        )

    mapping = _with_compatible_kernel_versions(get_kernel_mapping_transformers())
    for devices in mapping.values():
        for key, node in devices.items():
            if matches(key):
                visit(node)
    return list(found)


def _tree_attention_op(capability: str | None) -> KernelOp:
    """Async GRPO tree attention: TRL's pick for the GPU, then Axolotl's fallback."""
    known = capability_tuple(capability)
    if known is None:
        return KernelOp(
            "tree_attention",
            "flash_attention_3",
            ("flash_attention_4", "flash_attention_2"),
        )
    impl = "flash_attention_4" if known[0] >= 10 else "flash_attention_3"
    return KernelOp("tree_attention", impl, ("flash_attention_2",))


def _uses_kernels_plugin(cfg: Mapping[str, Any]) -> bool:
    # plugins may also be named in the entry-point `module:Class` form
    return any(
        str(plugin).replace(":", ".").rsplit(".", 1)[-1]
        == KERNELS_PLUGIN.rsplit(".", 1)[-1]
        for plugin in cfg.get("plugins") or []
    )


def _uses_async_grpo(cfg: Mapping[str, Any]) -> bool:
    """Only TRL's AsyncGRPOTrainer loads tree attention. GRPO, GDPO and
    structured EBFT run on it with ``trl.async_prefetch``."""
    rl = cfg.get("rl")
    if rl == "ebft":
        mode = (cfg.get("ebft") or {}).get("mode") or "structured"
        on_async_trainer = mode == "structured"
    else:
        on_async_trainer = rl in ("grpo", "gdpo")
    return on_async_trainer and bool((cfg.get("trl") or {}).get("async_prefetch"))


def select_ops(
    cfg: Mapping[str, Any],
    *,
    model: ModelFacts | None = None,
    capability: str | None = None,
    packages: Collection[str] = (),
) -> list[KernelOp]:
    """The kernel ops a validated config uses on a GPU of ``capability``.

    ``capability`` is in the ``sm_90`` form. With ``None`` the hardware is not
    declared, and a GPU-specific op lists every generation's implementation.
    ``packages`` holds the normalized names of the target's distributions.
    """
    model = model or ModelFacts()
    known = capability_tuple(capability)
    ops: list[KernelOp] = []

    # validation stores the `model_kwargs` alias as `overrides_of_model_kwargs`;
    # the loader lets top-level settings override it
    model_kwargs = cfg.get("overrides_of_model_kwargs") or cfg.get("model_kwargs") or {}
    requested = cfg.get("attn_implementation")
    nested = model_kwargs.get("attn_implementation")
    # transformers also takes a mapping of sub-config name to implementation
    candidates = (
        [requested]
        if requested
        else list(nested.values())
        if isinstance(nested, Mapping)
        else [nested]
    )
    # config validation loads the requested flash kernel before transformers rewrites it
    validated = (
        requested in VALIDATED_FLASH_ATTENTION
        and FLASH_ATTENTION_PACKAGES[requested] not in packages
    )
    for candidate in dict.fromkeys(c for c in candidates if isinstance(c, str)):
        attn = effective_attention(candidate, model)
        if attn:
            ops.append(
                KernelOp(
                    "attention",
                    attn,
                    requested=requested if validated and attn != requested else None,
                )
            )

    if _uses_async_grpo(cfg):
        ops.append(_tree_attention_op(capability))

    plugin = _uses_kernels_plugin(cfg)
    experts = cfg.get("experts_implementation")
    if plugin and cfg.get("use_sonicmoe"):
        ops.append(KernelOp("experts", "sonicmoe"))
    elif experts in ("sonicmoe", "deepgemm"):
        # transformers loads these without the plugin
        ops.append(KernelOp("experts", experts))
    elif plugin and cfg.get("use_scattermoe"):
        ops.append(KernelOp("experts", "scattermoe"))
    if plugin:
        # the grouped fp8xfp4 GEMM asserts SM100 at call time; other GPUs run Marlin
        if known is None or known[0] == 10:
            ops.append(KernelOp("expert_gemm_nvfp4", "deepgemm", ("marlin",)))
        else:
            ops.append(KernelOp("expert_gemm_nvfp4", "marlin"))
        # the blockwise fp8xfp8 grouped GEMM runs on Hopper and Blackwell
        if known is None or known[0] in (9, 10):
            ops.append(KernelOp("expert_gemm_fp8", "deepgemm", ("triton",)))
        else:
            ops.append(KernelOp("expert_gemm_fp8", "triton"))

    # validation stores the `model_config` alias as `overrides_of_model_config`
    model_config = cfg.get("overrides_of_model_config") or cfg.get("model_config")
    fla_mamba = (model_config or {}).get("mamba_backend") == "fla"
    if cfg.get("use_kernels") or model_kwargs.get("use_kernels"):
        ops.append(KernelOp("layer_kernelize", "transformers"))
    # the causal-conv patch steps aside only for the top-level `use_kernels`
    if not cfg.get("use_kernels") and (model.has_causal_conv or fla_mamba):
        ops.append(KernelOp("causal_conv", "hub"))
    if fla_mamba:
        ops.append(KernelOp("ssm_scan", "fla"))

    return ops


def op_artifacts(
    op: KernelOp,
    *,
    model: ModelFacts | None = None,
    capability: str | None = None,
    packages: Collection[str] = (),
) -> list[KernelRequest]:
    """The Hub repos and refs ``op`` loads on a GPU of ``capability``.

    ``packages`` holds the normalized names of the target's distributions.
    """
    model = model or ModelFacts()
    known = capability_tuple(capability)

    def request(kernel: HubKernel, reason: str, required: bool) -> KernelRequest:
        return KernelRequest(kernel, reason, op=op.op, required=required)

    if op.op == "attention":
        impl = effective_attention(op.impl, model)
        # transformers takes the installed package over the Hub kernel
        packaged = FLASH_ATTENTION_PACKAGES.get(impl or "") in packages
        return [
            request(kernel, reason, True)
            for kernel, reason in (
                (
                    None if packaged else attention_kernel(impl),
                    f"attn_implementation: {impl}",
                ),
                (
                    attention_kernel(op.requested),
                    f"attn_implementation: {op.requested} config validation",
                ),
            )
            if kernel is not None
        ]

    if op.op == "tree_attention":
        return [
            request(kernel, "async GRPO tree attention", False)
            for impl in (op.impl, *op.allowed)
            if (kernel := _tree_attention_kernel(impl)) is not None
        ]

    if op.op == "experts":
        if op.impl == "sonicmoe":
            return [request(kernel_pin("sonic-moe"), "sonicmoe experts", True)]
        if op.impl == "deepgemm":
            return [request(lazy_kernels()["deep-gemm"], "deepgemm experts", True)]
        return []

    if op.op in ("expert_gemm_nvfp4", "expert_gemm_fp8"):
        majors = (10,) if op.op == "expert_gemm_nvfp4" else (9, 10)
        if op.impl != "deepgemm" or (known is not None and known[0] not in majors):
            return []
        precision = "NVFP4" if op.op == "expert_gemm_nvfp4" else "FP8"
        return [
            request(
                kernel_pin("deep-gemm"),
                f"kernels plugin: grouped {precision} experts",
                False,
            )
        ]

    if op.op == "layer_kernelize":
        return [
            request(kernel, "use_kernels layer mapping", False)
            for kernel in kernelize_kernels(capability=capability)
        ]

    if op.op == "causal_conv":
        return [
            request(
                kernel_pin("causal-conv1d"), f"{model.model_type} causal conv", False
            )
        ]

    if op.op == "ssm_scan":
        return [
            request(kernel, "model_config.mamba_backend: fla", True)
            for kernel in (kernel_pin("mamba-ssm"), kernel_pin("causal-conv1d"))
        ]

    raise ValueError(f"unknown kernel op {op.op!r}")


def config_kernels(
    cfg: Mapping[str, Any],
    *,
    model: ModelFacts | None = None,
    capability: str | None = None,
    packages: Collection[str] = (),
) -> list[KernelRequest]:
    """The hub kernels a validated config can load on a GPU of ``capability``."""
    return merge_requests(
        artifact
        for op in select_ops(cfg, model=model, capability=capability, packages=packages)
        for artifact in op_artifacts(
            op, model=model, capability=capability, packages=packages
        )
    )


def all_kernels(capability: str | None = None) -> list[KernelRequest]:
    """Every hub kernel Axolotl or its pinned transformers can load on CUDA."""
    from transformers.modeling_flash_attention_utils import (
        FLASH_ATTN_KERNEL_FALLBACK,
    )

    requests = [
        KernelRequest(
            kernel, f"attn_implementation: {name}", op="attention", required=False
        )
        for name in FLASH_ATTN_KERNEL_FALLBACK
        if (kernel := attention_kernel(name)) is not None
    ]
    requests.extend(op_artifacts(_tree_attention_op(capability), capability=capability))
    requests.extend(
        KernelRequest(kernel, f"transformers kernel: {name}", required=False)
        for name, kernel in lazy_kernels().items()
    )
    requests.extend(
        KernelRequest(kernel_pin(name), "Axolotl kernel", op=op, required=False)
        for name, op in (
            ("deep-gemm", "expert_gemm_nvfp4"),
            ("causal-conv1d", "causal_conv"),
            ("mamba-ssm", "ssm_scan"),
        )
    )
    requests.extend(
        KernelRequest(
            kernel, "use_kernels layer mapping", op="layer_kernelize", required=False
        )
        for kernel in kernelize_kernels(capability=capability)
    )
    return merge_requests(requests)


def merge_requests(requests: Iterable[KernelRequest]) -> list[KernelRequest]:
    """One request per repo and ref; required if any of its reasons is."""
    merged: dict[tuple[str, str], KernelRequest] = {}
    for request in requests:
        key = (request.kernel.repo_id, request.kernel.ref)
        seen = merged.get(key)
        if seen is None:
            merged[key] = request
            continue
        reasons = seen.reason.split("; ")
        if request.reason not in reasons:
            reasons.append(request.reason)
        merged[key] = KernelRequest(
            seen.kernel,
            "; ".join(reasons),
            op=seen.op if seen.op is not None else request.op,
            required=seen.required or request.required,
        )
    return list(merged.values())
