#!/usr/bin/env python
"""Plan and check the Hub kernels of an air-gap bundle. See docs/airgapped.qmd.

    kernel_plan.py plan  --config cfg.yml --kernels auto --arch x86_64 \
        --torch-backend cu130 --python-version 3.14 --requirements pins.txt \
        [--gpu sm90] [--world-size 8] [--strict] \
        --out kernels.plan.json [--deps-out kernel-deps.in]
    kernel_plan.py check kernels.plan.json [--config cfg.yml] [--permissive]

``plan`` runs on the online staging host. It picks the kernels the validated
config needs and, for each one, the build variant of the *target*, which is
described by the arguments rather than read from the machine the script runs on.
``check`` runs on the offline target and resolves every planned kernel from the
local cache.

``kernels.plan.json`` is a lock: the config says which repo and ref to load, and
the plan records the commit that ref pointed to and the variant the target loads.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
VERSIONED_PACKAGES = ("axolotl", "transformers", "trl", "kernels", "huggingface_hub")
KERNEL_ALIASES = {
    "fa2": "flash_attention_2",
    "fa3": "kernels-community/flash-attn3",
    "fa4": "flash_attention_4",
}


class PlanError(Exception):
    pass


@dataclass(frozen=True)
class Target:
    """The declared target: the platform picks a build variant, the GPU picks kernels."""

    arch: str
    cuda: str
    torch: str
    python: str
    tvm_ffi: str | None = None
    compute_capability: str | None = None
    world_size: int | None = None

    def as_json(self) -> dict:
        return {
            "compute_capability": self.compute_capability,
            "source": "declared" if self.compute_capability else "deferred",
            "world_size": self.world_size,
            "platform": {
                "arch": self.arch,
                "cuda": self.cuda,
                "torch": self.torch,
                "python": self.python,
                "tvm_ffi": self.tvm_ffi,
            },
        }


@dataclass(frozen=True)
class VariantInfo:
    python_depends: list[str] = field(default_factory=list)
    kernel_depends: list[Any] = field(default_factory=list)
    archs: list[str] | None = None


def parse_torch_backend(value: str) -> str:
    match = re.fullmatch(r"cu(\d+)(\d)", value)
    if not match:
        raise PlanError(f"only CUDA torch backends are supported, got {value!r}")
    return f"{match.group(1)}.{match.group(2)}"


def read_pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text().splitlines():
        match = re.match(r"^([A-Za-z0-9._-]+)(?:\[[^\]]*\])?==([^\s;+]+)", line)
        if match:
            pins[re.sub(r"[-_.]+", "-", match.group(1)).lower()] = match.group(2)
    return pins


def _minor(version: str) -> str:
    return ".".join(version.split(".")[:2])


def build_target(
    *,
    arch: str,
    torch_backend: str,
    python_version: str,
    pins: dict[str, str],
    gpu: str | None,
    world_size: int | None = None,
) -> Target:
    from axolotl.utils.hub_kernels import parse_target_gpu

    if "torch" not in pins:
        raise PlanError("the requirements file does not pin torch")
    try:
        compute_capability = parse_target_gpu(gpu)
    except ValueError as err:
        raise PlanError(str(err)) from err
    tvm_ffi = pins.get("apache-tvm-ffi")
    return Target(
        arch=arch,
        cuda=parse_torch_backend(torch_backend),
        torch=_minor(pins["torch"]),
        python=_minor(python_version),
        tvm_ffi=_minor(tvm_ffi) if tvm_ffi else None,
        compute_capability=compute_capability,
        world_size=world_size,
    )


def target_capabilities(
    target: Target, torch_version: str, config_world_size: int | None = None
) -> tuple[dict, dict]:
    """``validate_config`` capabilities for the declared target, in the shape
    ``axolotl.cli.config.gpu_capabilities`` probes on a GPU host.

    An undeclared GPU is assumed to support every precision, so validation does
    not reject a config for hardware nobody named. The rank count is the declared
    world size, else the config's ``world_size``, else one.
    """
    from axolotl.utils.hub_kernels import capability_tuple

    known = capability_tuple(target.compute_capability)
    capabilities = {
        "bf16": known is None or known >= (8, 0),
        "fp8": known is None or known >= (9, 0),
        "tf32": known is None or known >= (8, 0),
        "n_gpu": int(target.world_size or config_world_size or 1),
        "compute_capability": target.compute_capability,
    }
    return capabilities, {"torch_version": torch_version}


@contextlib.contextmanager
def scratch_kernels_cache():
    """Keep kernels that validation fetches for *this* host out of the bundle."""
    previous = os.environ.get("KERNELS_CACHE")
    with tempfile.TemporaryDirectory(prefix="kernel-plan-validate-") as scratch:
        os.environ["KERNELS_CACHE"] = scratch
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("KERNELS_CACHE", None)
            else:
                os.environ["KERNELS_CACHE"] = previous


def validated_config(path: Path, target: Target, torch_version: str) -> dict:
    """The config as training would see it, validated against the target."""
    import yaml

    from axolotl.utils.config import prepare_plugins, validate_config
    from axolotl.utils.dict import DictDefault
    from axolotl.utils.schemas.validation import skip_host_flash_attn_probe

    cfg = DictDefault(yaml.safe_load(path.read_text()) or {})
    cfg.axolotl_config_path = str(path)
    capabilities, env_capabilities = target_capabilities(
        target, torch_version, cfg.get("world_size")
    )
    try:
        with scratch_kernels_cache(), skip_host_flash_attn_probe():
            prepare_plugins(cfg)
            return validate_config(cfg, capabilities, env_capabilities)
    except Exception as err:  # noqa: BLE001
        raise PlanError(
            f"{path} does not validate for the target: {type(err).__name__}: {err}"
        ) from err


def choose_variant(names: Iterable[str], target: Target) -> tuple[str | None, str]:
    """The variant ``kernels`` would load on ``target``, and its decision trace."""
    from kernels._internals.backends import CUDA
    from kernels._internals.variants import (
        _resolve_variant_for_system,
        parse_variant,
        variants_trace_str,
    )
    from packaging.version import Version

    variants = []
    for name in names:
        try:
            variants.append(parse_variant(name))
        except ValueError:
            continue
    accepted, trace = _resolve_variant_for_system(
        variants,
        CUDA(version=Version(target.cuda)),
        target.arch,
        "linux",
        Version(target.torch),
        True,
        Version(target.tvm_ffi) if target.tvm_ffi else None,
        python_version=Version(target.python),
    )
    return (accepted[0].variant_str if accepted else None), variants_trace_str(trace)


def supports_capability(
    archs: list[str] | None, compute_capability: str | None
) -> bool:
    if not archs or compute_capability is None:
        return True
    from kernels._internals.archs import _supports_cuda_capability

    from axolotl.utils.hub_kernels import capability_tuple

    return _supports_cuda_capability(archs, capability_tuple(compute_capability))


def pip_requirements(names: Iterable[str], target: Target) -> list[str]:
    """Kernel ``python-depends`` names as pip requirements for a CUDA target."""
    import kernels

    table_path = Path(kernels.__file__).parent / "_internals" / "python_depends.json"
    table = json.loads(table_path.read_text())
    known = {**table.get("general", {}), **table.get("backends", {}).get("cuda", {})}
    cuda_major = int(target.cuda.split(".")[0])
    requirements = []
    for name in names:
        packages = [dep["pkg"] for dep in known.get(name, {}).get("python", [])]
        for package in packages or [name]:
            # the bare distribution resolves the CUDA 12 libraries
            if package == "nvidia-cutlass-dsl" and cuda_major >= 13:
                package = f"{package}[cu{cuda_major}]"
            requirements.append(package)
    return requirements


class Hub:
    """The Hub lookups ``plan`` needs. They leave the bundle's cache untouched."""

    def __init__(self):
        from kernels._internals.hf_hub import _get_hf_api

        self.api = _get_hf_api()
        self._scratch = tempfile.TemporaryDirectory(prefix="kernel-plan-")

    def commit(self, kernel) -> str:
        if re.fullmatch(r"[0-9a-f]{40}", kernel.ref):
            return kernel.ref
        refs = self.api.list_repo_refs(kernel.repo_id, repo_type="kernel")
        # kernels resolves `version=N` from the branch vN alone
        candidates = (
            refs.branches
            if kernel.version is not None
            else (*refs.branches, *refs.tags)
        )
        for ref in candidates:
            if ref.name == kernel.ref:
                return ref.target_commit
        kind = "branch" if kernel.version is not None else "branch or tag"
        raise PlanError(f"{kernel.repo_id} has no {kind} {kernel.ref!r}")

    def variants(self, repo_id: str, commit: str) -> list[str]:
        from huggingface_hub.hf_api import RepoFolder

        tree = self.api.list_repo_tree(
            repo_id, path_in_repo="build", repo_type="kernel", revision=commit
        )
        return sorted(
            item.path.split("/")[-1] for item in tree if isinstance(item, RepoFolder)
        )

    def info(self, repo_id: str, commit: str, variant: str) -> VariantInfo:
        from kernels import Metadata

        path = self.api.hf_hub_download(
            repo_id,
            f"build/{variant}/metadata.json",
            repo_type="kernel",
            revision=commit,
            cache_dir=self._scratch.name,
        )
        metadata = Metadata.read_from_file(path)
        return VariantInfo(
            python_depends=list(metadata.python_depends),
            kernel_depends=list(metadata.kernel_depends),
            archs=metadata.backend.archs,
        )


def _dependency_request(dependency, parent):
    from kernels._rust import KernelVersion

    from axolotl.utils.hub_kernels import HubKernel, KernelRequest

    version = dependency.version
    if isinstance(version, KernelVersion.Version):
        kernel = HubKernel(dependency.repo_id, version=version.version)
    else:
        kernel = HubKernel(dependency.repo_id, revision=version.revision)
    return KernelRequest(
        kernel,
        f"dependency of {parent.kernel.repo_id}",
        op=parent.op,
        required=parent.required,
    )


def select_requests(
    selectors: list[str], cfg, model, compute_capability, packages: Iterable[str] = ()
):
    """Expand ``KERNELS`` tokens: auto, all, none, aliases, or ``org/name[@ref]``."""
    from axolotl.utils.hub_kernels import (
        KernelRequest,
        all_kernels,
        attention_kernel,
        config_kernels,
        merge_requests,
    )

    requests = []
    for selector in selectors:
        if selector == "none":
            continue
        if selector == "auto":
            requests += config_kernels(
                cfg,
                model=model,
                capability=compute_capability,
                packages=frozenset(packages),
            )
        elif selector == "all":
            requests += all_kernels(compute_capability)
        else:
            kernel = attention_kernel(KERNEL_ALIASES.get(selector, selector))
            if kernel is None:
                raise PlanError(
                    f"unknown kernel {selector!r}: use auto, all, none, "
                    f"{', '.join(KERNEL_ALIASES)}, or org/name[@ref]"
                )
            requests.append(KernelRequest(kernel, f"KERNELS={selector}"))
    return merge_requests(requests)


def build_plan(requests, target: Target, hub) -> dict:
    """Resolve each request and its kernel dependencies for ``target``.

    A repo and ref can be reached more than once: as an optional kernel and again
    as the dependency of a required one. It is resolved once, and a later
    required request upgrades the first result and everything below it.
    """
    kernels: list[dict] = []
    skipped: list[dict] = []
    errors: list[dict] = []
    resolved: dict[tuple[str, str], dict] = {}
    queue = list(requests)
    while queue:
        request = queue.pop(0)
        kernel = request.kernel
        key = (kernel.repo_id, kernel.ref)
        state = resolved.get(key)
        if state is not None:
            if request.required and not state["required"]:
                state["required"] = True
                entry = state["entry"]
                entry["reason"] = f"{entry['reason']}; {request.reason}"
                if state["rejected"]:
                    skipped.remove(entry)
                    errors.append(entry)
                else:
                    entry["required"] = True
                    queue += [
                        _dependency_request(dep, request) for dep in state["depends"]
                    ]
            continue

        def reject(why, request=request, key=key):
            entry = {
                "repo_id": request.kernel.repo_id,
                "ref": request.kernel.ref,
                "op": request.op,
                "reason": request.reason,
                "why": why,
            }
            (errors if request.required else skipped).append(entry)
            resolved[key] = {
                "required": request.required,
                "rejected": True,
                "entry": entry,
                "depends": [],
            }

        try:
            commit = hub.commit(kernel)
            names = hub.variants(kernel.repo_id, commit)
        except Exception as err:  # noqa: BLE001
            reject(f"{type(err).__name__}: {err}")
            continue
        variant, trace = choose_variant(names, target)
        if variant is None:
            reject("no build variant for the target:\n" + trace)
            continue
        try:
            info = hub.info(kernel.repo_id, commit, variant)
        except Exception as err:  # noqa: BLE001
            reject(f"metadata of the {variant} build: {type(err).__name__}: {err}")
            continue
        if not supports_capability(info.archs, target.compute_capability):
            reject(
                f"the {variant} build supports compute capabilities "
                f"{', '.join(info.archs or [])}, not {target.compute_capability}"
            )
            continue
        entry = {
            "repo_id": kernel.repo_id,
            "ref": kernel.ref,
            "commit": commit,
            "variant": variant,
            "include": f"build/{variant}/*",
            "load": kernel.load_kwargs,
            "op": request.op,
            "required": request.required,
            "reason": request.reason,
            "python_depends": pip_requirements(info.python_depends, target),
        }
        kernels.append(entry)
        resolved[key] = {
            "required": request.required,
            "rejected": False,
            "entry": entry,
            "depends": list(info.kernel_depends),
        }
        queue += [_dependency_request(dep, request) for dep in info.kernel_depends]

    return {
        "target": target.as_json(),
        "kernels": kernels,
        "skipped": skipped,
        "errors": errors,
        "python_depends": sorted(
            {dep for kernel in kernels for dep in kernel["python_depends"]}
        ),
    }


def base_model_type(cfg) -> tuple[str | None, str | None]:
    """The base model's ``model_type`` and, when it is unknown, why.

    A ``config.json`` that cannot be read fails the plan: model-declared kernels
    would be silently replaced by generic ones.
    """
    name = cfg.get("base_model_config") or cfg.get("base_model")
    if not name:
        return None, "the config names no base model"
    try:
        local = Path(name) / "config.json"
        if local.is_file():
            path = str(local)
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                name, "config.json", revision=cfg.get("revision_of_model")
            )
        model_type = json.loads(Path(path).read_text()).get("model_type")
    except Exception as err:  # noqa: BLE001
        raise PlanError(
            f"cannot read the config.json of {name} to choose its model's kernels: "
            f"{type(err).__name__}: {err}. Check Hub access and retry"
        ) from err
    if not model_type:
        return None, f"{name}'s config.json has no model_type"
    return model_type, None


def discover_model(cfg) -> tuple[Any, dict]:
    """The model facts selection uses, and a record of how complete they are.

    Without them a model-declared flash kernel or a causal conv kernel can be
    missing from the plan, so the plan says when discovery fell short.
    """
    import importlib

    from axolotl.utils.hub_kernels import ModelFacts, model_facts

    model_type, why = base_model_type(cfg)
    if model_type is not None:
        module = f"transformers.models.{model_type}.modeling_{model_type}"
        # model_facts reads this module and returns no facts when it cannot
        try:
            importlib.import_module(module)
        except Exception as err:  # noqa: BLE001
            why = f"cannot import {module}: {type(err).__name__}: {err}"
    record = {"model_type": model_type, "complete": why is None, "why": why}
    facts = model_facts(model_type) if why is None else ModelFacts(model_type)
    return facts, record


def config_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _distribution(requirement: str) -> str:
    name = re.split(r"[\[<>=!~; ]", requirement.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def resolved_dependencies(
    requirements: Iterable[str], pins: dict[str, str]
) -> dict[str, str | None]:
    """The version the target's pins hold each kernel dependency at, if any yet."""
    return {
        _distribution(requirement): pins.get(_distribution(requirement))
        for requirement in requirements
    }


def dependency_problem(requirement: str, resolved: str | None) -> str | None:
    """Why the installed distribution does not satisfy a kernel dependency."""
    from packaging.requirements import InvalidRequirement, Requirement

    name = _distribution(requirement)
    try:
        installed = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "is not installed"
    try:
        specifier = Requirement(requirement).specifier
    except InvalidRequirement:
        specifier = None
    if specifier and not specifier.contains(installed, prereleases=True):
        return f"is {installed}"
    if resolved is not None and installed != resolved:
        return f"is {installed}, the bundle resolved {resolved}"
    return None


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in VERSIONED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def cmd_plan(args) -> int:
    config = Path(args.config)
    pins = read_pins(Path(args.requirements))
    target = build_target(
        arch=args.arch,
        torch_backend=args.torch_backend,
        python_version=args.python_version,
        pins=pins,
        gpu=args.gpu,
        world_size=args.world_size,
    )
    selectors = args.kernels.replace(",", " ").split()
    if "all" in selectors and target.compute_capability is None:
        print(
            "warning: KERNELS=all without TARGET_GPU bundles the kernels of every "
            "GPU generation",
            file=sys.stderr,
        )
    cfg: Any = {}
    model = None
    discovery = None
    if "auto" in selectors:
        from axolotl.utils.hub_kernels import set_config_pins

        cfg = validated_config(config, target, pins["torch"])
        set_config_pins(cfg.get("hub_kernel_pins"))
        model, discovery = discover_model(cfg)
    requests = select_requests(selectors, cfg, model, target.compute_capability, pins)
    plan = {
        "schema_version": SCHEMA_VERSION,
        "config_sha256": config_sha256(config),
        "versions": package_versions(),
        "model": discovery,
        **build_plan(requests, target, Hub()),
    }
    plan["python_depends_resolved"] = resolved_dependencies(
        plan["python_depends"], pins
    )
    incomplete = None if discovery is None or discovery["complete"] else discovery

    Path(args.out).write_text(json.dumps(plan, indent=2) + "\n")
    if args.deps_out:
        Path(args.deps_out).write_text(
            "".join(f"{dep}\n" for dep in plan["python_depends"])
        )
    for kernel in plan["kernels"]:
        print(
            f"kernel  {kernel['repo_id']}@{kernel['ref']}  {kernel['variant']}  "
            f"({kernel['reason']})",
            file=sys.stderr,
        )
    for entry in plan["skipped"]:
        print(
            f"skipped {entry['repo_id']}@{entry['ref']}  ({entry['reason']}): "
            f"{entry['why'].splitlines()[0]}",
            file=sys.stderr,
        )
    for entry in plan["errors"]:
        print(
            f"error: {entry['repo_id']}@{entry['ref']} ({entry['reason']}): "
            f"{entry['why']}",
            file=sys.stderr,
        )
    if incomplete is not None:
        print(
            f"{'error' if args.strict else 'warning'}: model facts are incomplete, "
            f"so model-specific kernels may be missing: {incomplete['why']}",
            file=sys.stderr,
        )
    return 1 if plan["errors"] or (incomplete is not None and args.strict) else 0


def cmd_check(args) -> int:
    """Resolve every planned kernel offline and compare it with the lock.

    A difference from the lock (commit, variant, package version) fails unless
    ``--permissive`` asks only whether each kernel is available.
    """
    from kernels import get_kernel, install_kernel

    plan = json.loads(Path(args.plan).read_text())
    failures = 0
    for entry in plan.get("errors") or []:
        failures += 1
        print(
            f"FAIL {entry['repo_id']}@{entry['ref']} ({entry['reason']}) "
            f"was not planned: {entry['why']}"
        )

    def differs(message: str) -> None:
        nonlocal failures
        if args.permissive:
            print(f"warn {message}")
        else:
            failures += 1
            print(f"FAIL {message}")

    if plan.get("schema_version") != SCHEMA_VERSION:
        differs(
            f"plan schema_version {plan.get('schema_version')!r}, "
            f"this script reads {SCHEMA_VERSION}"
        )
    if args.config and config_sha256(Path(args.config)) != plan.get("config_sha256"):
        differs(
            f"{args.config} differs from the config this plan was built for; "
            "the kernels it needs may have changed"
        )
    installed = package_versions()
    for name, planned in (plan.get("versions") or {}).items():
        if planned is not None and installed.get(name) != planned:
            differs(
                f"{name} is {installed.get(name)}, the plan was built with {planned}"
            )

    for kernel in plan["kernels"]:
        label = f"{kernel['repo_id']}@{kernel['ref']}"
        try:
            path = Path(
                install_kernel(
                    kernel["repo_id"], local_files_only=True, **kernel["load"]
                )
            )
        except Exception as err:  # noqa: BLE001
            failures += 1
            print(f"FAIL {label}: {type(err).__name__}: {err}")
            continue
        # <cache>/snapshots/<commit>/build/<variant>
        commit = path.parent.parent.name
        problems = []
        if path.name != kernel["variant"]:
            problems.append(f"variant {path.name}, planned {kernel['variant']}")
        if kernel.get("commit") and commit != kernel["commit"]:
            problems.append(f"commit {commit}, planned {kernel['commit']}")
        # install_kernel skips the checks get_kernel runs at load time (minimum
        # kernels version, dependencies, GPU arch). The repo is trusted as the
        # load sites trust a replaced pin; its dependencies are not.
        try:
            get_kernel(
                kernel["repo_id"],
                trust_remote_code=[kernel["repo_id"]],
                **kernel["load"],
            )
        except Exception as err:  # noqa: BLE001
            message = f"{label}: does not load: {type(err).__name__}: {err}"
            if kernel.get("required", True):
                failures += 1
                print(f"FAIL {message}")
            else:
                print(f"warn {message} (optional, the runtime falls back)")
            continue
        if problems:
            differs(f"{label}: {'; '.join(problems)}")
        else:
            print(f"ok   {label}: {kernel['variant']} at {commit[:12]}")
    resolved = plan.get("python_depends_resolved") or {}
    for requirement in plan.get("python_depends", []):
        problem = dependency_problem(
            requirement, resolved.get(_distribution(requirement))
        )
        if problem is None:
            continue
        message = f"kernel dependency {requirement} {problem}"
        if problem == "is not installed":
            failures += 1
            print(f"FAIL {message}")
        else:
            differs(message)
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="choose kernels and target variants")
    plan.add_argument("--config", required=True)
    plan.add_argument("--kernels", default="auto")
    plan.add_argument("--arch", required=True, choices=["x86_64", "aarch64"])
    plan.add_argument("--torch-backend", required=True)
    plan.add_argument("--python-version", required=True)
    plan.add_argument("--requirements", required=True)
    plan.add_argument("--gpu")
    plan.add_argument(
        "--world-size",
        type=int,
        help="training ranks on the target (default: the config's world_size, else 1)",
    )
    plan.add_argument(
        "--strict",
        action="store_true",
        help="fail when the base model's kernel facts are incomplete",
    )
    plan.add_argument("--out", required=True)
    plan.add_argument("--deps-out")
    plan.set_defaults(func=cmd_plan)

    check = commands.add_parser("check", help="resolve planned kernels offline")
    check.add_argument("plan")
    check.add_argument("--config", help="compare its hash with the planned config's")
    check.add_argument(
        "--permissive",
        action="store_true",
        help="only require each kernel to resolve; report lock differences as warnings",
    )
    check.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except PlanError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
