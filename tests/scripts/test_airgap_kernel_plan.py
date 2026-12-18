"""Unit tests for scripts/airgap/kernel_plan.py."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("kernels")

from axolotl.utils.hub_kernels import (  # noqa: E402
    HubKernel,
    KernelRequest,
    ModelFacts,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "airgap" / "kernel_plan.py"
_spec = importlib.util.spec_from_file_location("airgap_kernel_plan", SCRIPT)
assert _spec is not None and _spec.loader is not None
mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mod
_spec.loader.exec_module(mod)

VARIANTS = [
    "torch-stable-abi210-cu126-x86_64-linux",
    "torch-stable-abi210-cu130-aarch64-linux",
    "torch-stable-abi210-cu130-x86_64-linux",
    "torch-stable-abi210-cu132-x86_64-linux",
    "torch213-cxx11-cu130-x86_64-linux",
    "torch214-cxx11-cu130-x86_64-linux",
    "not-a-variant",
]


def _target(**overrides):
    values = {"arch": "x86_64", "cuda": "13.0", "torch": "2.14", "python": "3.14"}
    return mod.Target(**{**values, **overrides})


class FakeHub:
    def __init__(self, repos):
        self.repos = repos

    def commit(self, kernel):
        if kernel.repo_id not in self.repos:
            raise FileNotFoundError(kernel.repo_id)
        return f"commit-of-{kernel.ref}"

    def variants(self, repo_id, commit):
        return list(self.repos[repo_id])

    def info(self, repo_id, commit, variant):
        return self.repos[repo_id][variant]


def test_parse_torch_backend():
    assert mod.parse_torch_backend("cu130") == "13.0"
    assert mod.parse_torch_backend("cu128") == "12.8"
    with pytest.raises(mod.PlanError, match="CUDA"):
        mod.parse_torch_backend("cpu")


def test_build_target_reads_the_pins(tmp_path):
    pins = tmp_path / "requirements.txt"
    pins.write_text(
        "torch==2.14.0+cu130\nApache_TVM-FFI==0.1.9\nnvidia-cutlass-dsl[cu13]==4.5\n"
    )
    target = mod.build_target(
        arch="aarch64",
        torch_backend="cu130",
        python_version="3.14",
        pins=mod.read_pins(pins),
        gpu="blackwell",
    )
    assert target == mod.Target(
        arch="aarch64",
        cuda="13.0",
        torch="2.14",
        python="3.14",
        tvm_ffi="0.1",
        compute_capability="sm_100",
    )
    assert target.as_json() == {
        "compute_capability": "sm_100",
        "source": "declared",
        "world_size": None,
        "platform": {
            "arch": "aarch64",
            "cuda": "13.0",
            "torch": "2.14",
            "python": "3.14",
            "tvm_ffi": "0.1",
        },
    }


def test_undeclared_gpu_is_deferred():
    target = _target()
    assert target.as_json()["compute_capability"] is None
    assert target.as_json()["source"] == "deferred"


def test_build_target_rejects_an_unknown_gpu():
    with pytest.raises(mod.PlanError, match="unknown GPU"):
        mod.build_target(
            arch="x86_64",
            torch_backend="cu130",
            python_version="3.14",
            pins={"torch": "2.14.0"},
            gpu="h100",
        )


@pytest.mark.parametrize(
    "gpu, bf16, fp8",
    [
        ("sm_75", False, False),
        ("sm_80", True, False),
        ("sm_90", True, True),
        (None, True, True),
    ],
)
def test_target_capabilities(gpu, bf16, fp8):
    capabilities, env = mod.target_capabilities(
        _target(compute_capability=gpu), "2.14.0"
    )
    assert capabilities == {
        "bf16": bf16,
        "fp8": fp8,
        "tf32": bf16,
        "n_gpu": 1,
        "compute_capability": gpu,
    }
    assert env == {"torch_version": "2.14.0"}


@pytest.mark.parametrize(
    "declared, in_config, expected",
    [(None, None, 1), (None, 4, 4), (2, None, 2), (2, 4, 2)],
)
def test_target_capabilities_world_size(declared, in_config, expected):
    capabilities, _ = mod.target_capabilities(
        _target(world_size=declared), "2.14.0", in_config
    )
    assert capabilities["n_gpu"] == expected


def test_scratch_kernels_cache_restores_the_environment(monkeypatch):
    monkeypatch.setenv("KERNELS_CACHE", "/bundle/hf/hub")
    with mod.scratch_kernels_cache():
        scratch = os.environ["KERNELS_CACHE"]
        assert scratch != "/bundle/hf/hub" and Path(scratch).is_dir()
    assert os.environ["KERNELS_CACHE"] == "/bundle/hf/hub"
    assert not Path(scratch).exists()

    monkeypatch.delenv("KERNELS_CACHE")
    with mod.scratch_kernels_cache():
        assert "KERNELS_CACHE" in os.environ
    assert "KERNELS_CACHE" not in os.environ


def test_validated_config_normalizes_like_training(tmp_path):
    """Validation registers plugins process-wide, so it runs in its own process."""
    base = textwrap.dedent(
        """
        base_model: org/model
        datasets:
          - path: org/dataset
            type: alpaca
        output_dir: ./out
        learning_rate: 0.0001
        micro_batch_size: 1
        gradient_accumulation_steps: 1
        num_epochs: 1
        """
    )
    (tmp_path / "legacy.yml").write_text(base + "flash_attention: true\n")
    # 3 samples a step only fill groups of 2 generations across 2 ranks
    (tmp_path / "grpo.yml").write_text(
        base.replace("micro_batch_size: 1", "micro_batch_size: 3")
        + "rl: grpo\nworld_size: 2\ntrl:\n  num_generations: 2\n"
    )
    (tmp_path / "sonic.yml").write_text(
        base
        + "plugins:\n  - axolotl.integrations.kernels.KernelsPlugin\n"
        + "expert_backend: sonicmoe\n"
    )
    code = textwrap.dedent(
        f"""
        import importlib.util, json, sys
        from pathlib import Path
        spec = importlib.util.spec_from_file_location("kernel_plan", {str(SCRIPT)!r})
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        from axolotl.utils.hub_kernels import select_ops
        target = mod.Target(
            arch="x86_64", cuda="13.0", torch="2.14", python="3.14",
            compute_capability="sm_90",
        )
        out = {{}}
        for name in ("legacy", "sonic"):
            cfg = mod.validated_config(Path(sys.argv[1]) / f"{{name}}.yml", target, "2.14.0")
            out[name] = [[op.op, op.impl] for op in select_ops(cfg, capability="sm_90")]
        grpo = Path(sys.argv[1]) / "grpo.yml"
        for world_size in (None, 2, 1):
            ranks = mod.Target(
                arch="x86_64", cuda="13.0", torch="2.14", python="3.14",
                compute_capability="sm_90", world_size=world_size,
            )
            try:
                mod.validated_config(grpo, ranks, "2.14.0")
                out[f"grpo-{{world_size}}"] = "valid"
            except mod.PlanError:
                out[f"grpo-{{world_size}}"] = "rejected"
        print("OPS=" + json.dumps(out))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    (line,) = [ln for ln in result.stdout.splitlines() if ln.startswith("OPS=")]
    ops = json.loads(line.removeprefix("OPS="))
    assert ops["legacy"] == [["attention", "flash_attention_2"]]
    assert ops["grpo-None"] == "valid"
    assert ops["grpo-2"] == "valid"
    assert ops["grpo-1"] == "rejected"
    assert ops["sonic"] == [
        ["experts", "sonicmoe"],
        ["expert_gemm_nvfp4", "marlin"],
        ["expert_gemm_fp8", "deepgemm"],
        ["layer_kernelize", "transformers"],
    ]


def test_validated_config_reports_an_invalid_config(tmp_path):
    path = tmp_path / "cfg.yml"
    path.write_text("base_model: org/model\nattn_implementation: fa2\n")
    with pytest.raises(mod.PlanError, match="does not validate"):
        mod.validated_config(path, _target(), "2.14.0")


def test_build_target_needs_a_torch_pin():
    with pytest.raises(mod.PlanError, match="torch"):
        mod.build_target(
            arch="x86_64", torch_backend="cu130", python_version="3.14", pins={}, gpu=""
        )


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, "torch-stable-abi210-cu130-x86_64-linux"),
        ({"arch": "aarch64"}, "torch-stable-abi210-cu130-aarch64-linux"),
        ({"cuda": "13.2"}, "torch-stable-abi210-cu132-x86_64-linux"),
        ({"cuda": "12.8"}, "torch-stable-abi210-cu126-x86_64-linux"),
        ({"cuda": "11.8"}, None),
    ],
)
def test_choose_variant_is_for_the_target(overrides, expected):
    variant, trace = mod.choose_variant(VARIANTS, _target(**overrides))
    assert variant == expected
    assert "linux" in trace


def test_choose_variant_matches_the_torch_minor():
    names = ["torch213-cxx11-cu130-x86_64-linux", "torch214-cxx11-cu130-x86_64-linux"]
    assert mod.choose_variant(names, _target())[0] == names[1]
    assert mod.choose_variant(names, _target(torch="2.13"))[0] == names[0]
    assert mod.choose_variant(names, _target(torch="2.15"))[0] is None


def test_supports_capability():
    assert mod.supports_capability(["9.0a", "10.0a"], "sm_100")
    assert not mod.supports_capability(["9.0a"], "sm_100")
    assert mod.supports_capability(None, "sm_100")
    assert mod.supports_capability(["9.0a"], None)


def test_pip_requirements_select_the_cuda_libraries():
    names = ["nvidia-cutlass-dsl", "tvm-ffi", "einops", "unlisted"]
    assert mod.pip_requirements(names, _target()) == [
        "nvidia-cutlass-dsl[cu13]",
        "apache-tvm-ffi",
        "einops",
        "unlisted",
    ]
    assert mod.pip_requirements(names[:1], _target(cuda="12.8")) == [
        "nvidia-cutlass-dsl"
    ]


def test_select_requests_expands_aliases_and_paths():
    from axolotl.utils.hub_kernels import attention_kernel

    requests = mod.select_requests(
        ["none", "fa2", "fa3", "org/name@branch", "fa2"], {}, None, None
    )
    assert [request.kernel for request in requests] == [
        attention_kernel("flash_attention_2"),
        attention_kernel("kernels-community/flash-attn3"),
        HubKernel("org/name", revision="branch"),
    ]
    assert all(request.required for request in requests)
    assert all(request.op is None for request in requests)


def test_select_requests_auto_reads_the_config():
    cfg = {"rl": "grpo", "trl": {"async_prefetch": True}}
    requests = mod.select_requests(["auto"], cfg, None, "sm_100")
    assert {request.kernel.repo_id for request in requests} == {
        "kernels-community/flash-attn4",
        "kernels-community/flash-attn2",
    }
    assert {request.op for request in requests} == {"tree_attention"}


def test_select_requests_auto_uses_the_model_facts():
    facts = ModelFacts(
        "gpt_oss",
        compatible_flash_implementations=("kernels-community/vllm-flash-attn3",),
    )
    cfg = {"attn_implementation": "flash_attention_2"}
    requests = mod.select_requests(["auto"], cfg, facts, None)
    assert [request.kernel.repo_id for request in requests] == [
        "kernels-community/vllm-flash-attn3",
        "kernels-community/flash-attn2",
    ]
    pinned = mod.select_requests(["auto"], cfg, facts, None, {"flash-attn": "2.8.3"})
    assert [request.kernel.repo_id for request in pinned] == [
        "kernels-community/vllm-flash-attn3"
    ]


def test_select_requests_rejects_unknown():
    with pytest.raises(mod.PlanError, match="unknown kernel"):
        mod.select_requests(["fa9"], {}, None, None)


def test_build_plan():
    from kernels._rust import KernelDependency, KernelVersion

    variant = "torch-stable-abi210-cu130-x86_64-linux"
    hub = FakeHub(
        {
            "org/main": {
                variant: mod.VariantInfo(
                    python_depends=["nvidia-cutlass-dsl"],
                    kernel_depends=[
                        KernelDependency("org/dep", KernelVersion.Version(2))
                    ],
                    archs=["9.0", "10.0"],
                )
            },
            "org/dep": {variant: mod.VariantInfo(python_depends=["einops"])},
            "org/hopper-only": {variant: mod.VariantInfo(archs=["9.0a"])},
            "org/other-arch": {
                "torch-stable-abi210-cu130-aarch64-linux": mod.VariantInfo()
            },
        }
    )
    requests = [
        KernelRequest(
            HubKernel("org/main", revision="ep-support"), "config", "experts"
        ),
        KernelRequest(HubKernel("org/hopper-only", version=1), "config", None, False),
        KernelRequest(HubKernel("org/other-arch", version=1), "config", None, False),
        KernelRequest(HubKernel("org/missing", version=1), "config", None, False),
    ]
    plan = mod.build_plan(requests, _target(compute_capability="sm_100"), hub)
    assert plan["target"]["compute_capability"] == "sm_100"

    assert plan["errors"] == []
    assert plan["kernels"] == [
        {
            "repo_id": "org/main",
            "ref": "ep-support",
            "commit": "commit-of-ep-support",
            "variant": variant,
            "include": f"build/{variant}/*",
            "load": {"revision": "ep-support"},
            "op": "experts",
            "required": True,
            "reason": "config",
            "python_depends": ["nvidia-cutlass-dsl[cu13]"],
        },
        {
            "repo_id": "org/dep",
            "ref": "v2",
            "commit": "commit-of-v2",
            "variant": variant,
            "include": f"build/{variant}/*",
            "load": {"version": 2},
            "op": "experts",
            "required": True,
            "reason": "dependency of org/main",
            "python_depends": ["einops"],
        },
    ]
    assert plan["python_depends"] == ["einops", "nvidia-cutlass-dsl[cu13]"]
    skipped = {entry["repo_id"]: entry["why"] for entry in plan["skipped"]}
    assert set(skipped) == {"org/hopper-only", "org/other-arch", "org/missing"}
    assert "9.0a" in skipped["org/hopper-only"]
    assert "no build variant" in skipped["org/other-arch"]
    assert "FileNotFoundError" in skipped["org/missing"]


def test_build_plan_rejects_unreadable_metadata():
    variant = "torch-stable-abi210-cu130-x86_64-linux"

    class MetadataFails(FakeHub):
        def info(self, repo_id, commit, variant):
            if repo_id.endswith("broken"):
                raise ValueError("metadata.json: invalid JSON")
            return super().info(repo_id, commit, variant)

    hub = MetadataFails(
        {
            "org/ok": {variant: mod.VariantInfo()},
            "org/optional-broken": {variant: mod.VariantInfo()},
            "org/required-broken": {variant: mod.VariantInfo()},
        }
    )
    requests = [
        KernelRequest(HubKernel("org/optional-broken", version=1), "all", None, False),
        KernelRequest(HubKernel("org/ok", version=1), "config"),
    ]
    plan = mod.build_plan(requests, _target(), hub)
    assert [kernel["repo_id"] for kernel in plan["kernels"]] == ["org/ok"]
    assert plan["errors"] == []
    (skipped,) = plan["skipped"]
    assert skipped["repo_id"] == "org/optional-broken"
    assert "ValueError: metadata.json: invalid JSON" in skipped["why"]

    requests = [KernelRequest(HubKernel("org/required-broken", version=1), "config")]
    plan = mod.build_plan(requests, _target(), hub)
    assert plan["kernels"] == [] and plan["skipped"] == []
    (error,) = plan["errors"]
    assert error["repo_id"] == "org/required-broken"
    assert "invalid JSON" in error["why"]


def test_build_plan_fails_a_required_kernel():
    requests = [KernelRequest(HubKernel("org/missing", version=1), "config")]
    plan = mod.build_plan(requests, _target(), FakeHub({}))
    assert plan["kernels"] == []
    assert [entry["repo_id"] for entry in plan["errors"]] == ["org/missing"]


def test_required_dependency_of_a_skipped_optional_kernel_is_an_error():
    from kernels._rust import KernelDependency, KernelVersion

    variant = "torch-stable-abi210-cu130-x86_64-linux"
    dependency = KernelDependency("org/dep", KernelVersion.Version(1))
    hub = FakeHub(
        {"org/parent": {variant: mod.VariantInfo(kernel_depends=[dependency])}}
    )
    requests = [
        KernelRequest(HubKernel("org/dep", version=1), "optional use", None, False),
        KernelRequest(HubKernel("org/parent", version=1), "config", "experts"),
    ]
    plan = mod.build_plan(requests, _target(), hub)

    assert [kernel["repo_id"] for kernel in plan["kernels"]] == ["org/parent"]
    assert plan["skipped"] == []
    (error,) = plan["errors"]
    assert error["repo_id"] == "org/dep"
    assert error["reason"] == "optional use; dependency of org/parent"


def test_required_request_upgrades_an_optional_kernel_and_its_dependencies():
    from kernels._rust import KernelDependency, KernelVersion

    variant = "torch-stable-abi210-cu130-x86_64-linux"
    leaf = KernelDependency("org/leaf", KernelVersion.Version(1))
    middle = KernelDependency("org/middle", KernelVersion.Version(1))
    hub = FakeHub(
        {
            "org/middle": {variant: mod.VariantInfo(kernel_depends=[leaf])},
            "org/parent": {variant: mod.VariantInfo(kernel_depends=[middle])},
        }
    )
    requests = [
        KernelRequest(HubKernel("org/middle", version=1), "optional use", None, False),
        KernelRequest(HubKernel("org/parent", version=1), "config", "experts"),
    ]
    plan = mod.build_plan(requests, _target(), hub)

    required = {kernel["repo_id"]: kernel["required"] for kernel in plan["kernels"]}
    assert required == {"org/middle": True, "org/parent": True}
    assert plan["skipped"] == []
    # org/leaf was skipped while only an optional kernel needed it
    assert [error["repo_id"] for error in plan["errors"]] == ["org/leaf"]


def test_plan_command_applies_the_config_pins(tmp_path, monkeypatch):
    from axolotl.utils import hub_kernels

    variant = "torch-stable-abi210-cu130-x86_64-linux"
    hub = FakeHub({"me/sonic-moe": {variant: mod.VariantInfo()}})
    monkeypatch.setattr(mod, "Hub", lambda: hub)
    (tmp_path / "cfg.yml").write_text("base_model: org/model\n")
    (tmp_path / "pins.txt").write_text("torch==2.14.0+cu130\n")
    cfg = {
        "plugins": ["axolotl.integrations.kernels.KernelsPlugin"],
        "use_sonicmoe": True,
        "hub_kernel_pins": {"sonic-moe": "me/sonic-moe@fix"},
    }
    monkeypatch.setattr(mod, "validated_config", lambda *_: cfg)
    monkeypatch.setattr(mod, "discover_model", lambda cfg: (None, None))
    argv = [
        "plan",
        *("--config", str(tmp_path / "cfg.yml")),
        *("--kernels", "auto"),
        *("--arch", "x86_64"),
        *("--torch-backend", "cu130"),
        *("--python-version", "3.14.4"),
        *("--requirements", str(tmp_path / "pins.txt")),
        *("--gpu", "hopper"),
        *("--out", str(tmp_path / "plan.json")),
    ]
    try:
        assert mod.main(argv) == 0
    finally:
        hub_kernels.set_config_pins(None)
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert [(k["repo_id"], k["ref"]) for k in plan["kernels"]] == [
        ("me/sonic-moe", "fix")
    ]


def test_plan_command_writes_plan_and_deps(tmp_path, monkeypatch, capsys):
    variant = "torch-stable-abi210-cu130-x86_64-linux"
    hub = FakeHub({"org/name": {variant: mod.VariantInfo(python_depends=["einops"])}})
    monkeypatch.setattr(mod, "Hub", lambda: hub)
    (tmp_path / "cfg.yml").write_text("base_model: org/model\n")
    (tmp_path / "pins.txt").write_text("torch==2.14.0+cu130\neinops==0.8.1\n")
    argv = [
        "plan",
        *("--config", str(tmp_path / "cfg.yml")),
        *("--kernels", "auto,org/name@main"),
        *("--arch", "x86_64"),
        *("--torch-backend", "cu130"),
        *("--python-version", "3.14.4"),
        *("--requirements", str(tmp_path / "pins.txt")),
        *("--out", str(tmp_path / "plan.json")),
        *("--deps-out", str(tmp_path / "deps.in")),
    ]
    discovery = {"model_type": None, "complete": True, "why": None}
    monkeypatch.setattr(mod, "discover_model", lambda cfg: (None, discovery))
    validated = []
    monkeypatch.setattr(
        mod,
        "validated_config",
        lambda path, target, torch: validated.append((path.name, torch)) or {},
    )

    assert mod.main(argv) == 0
    assert validated == [("cfg.yml", "2.14.0")]
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert list(plan)[:5] == [
        "schema_version",
        "config_sha256",
        "versions",
        "model",
        "target",
    ]
    assert plan["model"] == discovery
    assert plan["schema_version"] == 1
    assert (
        plan["config_sha256"] == hashlib.sha256(b"base_model: org/model\n").hexdigest()
    )
    assert set(plan["versions"]) == {
        "axolotl",
        "transformers",
        "trl",
        "kernels",
        "huggingface_hub",
    }
    assert plan["versions"]["kernels"]
    assert plan["target"] == {
        "compute_capability": None,
        "source": "deferred",
        "world_size": None,
        "platform": {
            "arch": "x86_64",
            "cuda": "13.0",
            "torch": "2.14",
            "python": "3.14",
            "tvm_ffi": None,
        },
    }
    (kernel,) = plan["kernels"]
    assert kernel["repo_id"] == "org/name"
    assert kernel["op"] is None and kernel["required"] is True
    assert (tmp_path / "deps.in").read_text() == "einops\n"
    assert plan["python_depends_resolved"] == {"einops": "0.8.1"}
    assert "org/name@main" in capsys.readouterr().err

    discovery.update(complete=False, why="cannot import transformers.models.x")
    assert mod.main(argv) == 0
    assert "warning: model facts are incomplete" in capsys.readouterr().err
    assert mod.main([*argv, "--strict"]) == 1
    assert "error: model facts are incomplete" in capsys.readouterr().err
    discovery.update(complete=True, why=None)

    hub.repos.clear()
    assert mod.main(argv) == 1


def test_discover_model_records_what_it_could_not_read(tmp_path, monkeypatch):
    def write(model_type):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
        return {"base_model": str(tmp_path)}

    facts, record = mod.discover_model(write("gpt_oss"))
    assert record == {"model_type": "gpt_oss", "complete": True, "why": None}
    assert facts.compatible_flash_implementations

    facts, record = mod.discover_model(write("custom_remote_code"))
    assert facts == ModelFacts(model_type="custom_remote_code")
    assert not record["complete"] and "cannot import" in record["why"]

    (tmp_path / "config.json").unlink()
    import huggingface_hub

    def unreachable(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unreachable)
    with pytest.raises(mod.PlanError, match="org/unreachable-model.*retry"):
        mod.discover_model({"base_model": "org/unreachable-model"})

    (tmp_path / "config.json").write_text("{}")
    facts, record = mod.discover_model({"base_model": str(tmp_path)})
    assert facts == ModelFacts()
    assert not record["complete"] and "has no model_type" in record["why"]

    _, record = mod.discover_model({})
    assert record["why"] == "the config names no base model"


def test_plan_command_fails_when_the_model_config_cannot_be_read(
    tmp_path, monkeypatch, capsys
):
    import huggingface_hub

    def unreachable(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unreachable)
    monkeypatch.setattr(mod, "Hub", lambda: FakeHub({}))
    monkeypatch.setattr(
        mod,
        "validated_config",
        lambda *_: {
            "base_model": "org/unreachable-model",
            "attn_implementation": "flash_attention_2",
        },
    )
    (tmp_path / "cfg.yml").write_text("base_model: org/unreachable-model\n")
    (tmp_path / "pins.txt").write_text("torch==2.14.0+cu130\n")
    argv = [
        "plan",
        *("--config", str(tmp_path / "cfg.yml")),
        *("--arch", "x86_64"),
        *("--torch-backend", "cu130"),
        *("--python-version", "3.14.4"),
        *("--requirements", str(tmp_path / "pins.txt")),
        *("--out", str(tmp_path / "plan.json")),
    ]

    assert mod.main(argv) == 2
    err = capsys.readouterr().err
    assert "error: cannot read the config.json of org/unreachable-model" in err
    assert "retry" in err
    assert not (tmp_path / "plan.json").exists()


@pytest.mark.parametrize("error", [ImportError, RuntimeError])
def test_discover_model_reports_a_modeling_module_that_fails_to_import(
    tmp_path, monkeypatch, error
):
    import importlib

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt_oss"}))
    real_import = importlib.import_module

    def broken(name, *args, **kwargs):
        if name.endswith("modeling_gpt_oss"):
            raise error("libsomething.so: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", broken)
    facts, record = mod.discover_model({"base_model": str(tmp_path)})

    assert facts == ModelFacts(model_type="gpt_oss")
    assert not record["complete"]
    assert "libsomething.so" in record["why"]


def test_hub_commit_resolves_a_version_from_branches_only():
    from types import SimpleNamespace

    def ref(name, commit):
        return SimpleNamespace(name=name, target_commit=commit)

    hub = mod.Hub.__new__(mod.Hub)
    hub.api = SimpleNamespace(
        list_repo_refs=lambda repo_id, repo_type: SimpleNamespace(
            branches=[ref("v1", "a" * 40)], tags=[ref("v2", "b" * 40)]
        )
    )
    assert hub.commit(HubKernel("org/k", version=1)) == "a" * 40
    assert hub.commit(HubKernel("org/k", revision="v2")) == "b" * 40
    with pytest.raises(mod.PlanError, match="no branch 'v2'"):
        hub.commit(HubKernel("org/k", version=2))


def test_resolved_dependencies_read_the_target_pins():
    pins = {"nvidia-cutlass-dsl": "4.5.0", "apache-tvm-ffi": "0.1.9"}
    requirements = ["nvidia-cutlass-dsl[cu13]", "apache-tvm-ffi", "einops"]
    assert mod.resolved_dependencies(requirements, pins) == {
        "nvidia-cutlass-dsl": "4.5.0",
        "apache-tvm-ffi": "0.1.9",
        "einops": None,
    }


def test_dependency_problem():
    import importlib.metadata

    installed = importlib.metadata.version("pytest")
    assert mod.dependency_problem("pytest", None) is None
    assert mod.dependency_problem("pytest", installed) is None
    assert mod.dependency_problem(f"pytest[extra]=={installed}", installed) is None
    assert mod.dependency_problem("pytest==0.0.1", None) == f"is {installed}"
    assert (
        mod.dependency_problem("pytest", "0.0.1")
        == f"is {installed}, the bundle resolved 0.0.1"
    )
    assert mod.dependency_problem("surely-not-installed[cu13]", None) == (
        "is not installed"
    )


def _check_fixture(tmp_path, monkeypatch, *, commit="c0ffee", variant="v"):
    import kernels

    config = tmp_path / "config.yaml"
    config.write_text("base_model: org/model\n")
    plan = {
        "schema_version": 1,
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "versions": mod.package_versions(),
        "kernels": [
            {
                "repo_id": "org/ok",
                "ref": "v2",
                "commit": "c0ffee",
                "variant": "v",
                "load": {"version": 2},
            }
        ],
        "python_depends": ["pytest"],
    }
    calls = []

    def install_kernel(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        if repo_id == "org/gone":
            raise FileNotFoundError("Cannot find a local snapshot")
        return tmp_path / "snapshots" / commit / "build" / variant

    def get_kernel(repo_id, **kwargs):
        if repo_id.startswith("org/broken"):
            raise ImportError("requires kernels>=9.9.9")

    monkeypatch.setattr(kernels, "install_kernel", install_kernel)
    monkeypatch.setattr(kernels, "get_kernel", get_kernel)
    path = tmp_path / "plan.json"
    return plan, path, config, calls


def test_check_passes_a_bundle_that_matches_the_lock(tmp_path, monkeypatch, capsys):
    plan, path, config, calls = _check_fixture(tmp_path, monkeypatch)
    path.write_text(json.dumps(plan))

    assert mod.main(["check", str(path), "--config", str(config)]) == 0
    assert calls == [("org/ok", {"local_files_only": True, "version": 2})]
    out = capsys.readouterr().out
    assert "ok   org/ok@v2: v at c0ffee" in out
    assert "FAIL" not in out and "warn" not in out


def test_check_fails_missing_kernels_and_dependencies(tmp_path, monkeypatch, capsys):
    plan, path, _, calls = _check_fixture(tmp_path, monkeypatch)
    plan["kernels"].append(
        {
            "repo_id": "org/gone",
            "ref": "main",
            "commit": "c0ffee",
            "variant": "v",
            "load": {"revision": "main"},
        }
    )
    plan["python_depends"].append("surely-not-installed[cu13]")
    path.write_text(json.dumps(plan))

    for flags in ([], ["--permissive"]):
        assert mod.main(["check", str(path), *flags]) == 1
        out = capsys.readouterr().out
        assert "FAIL org/gone@main" in out
        assert "surely-not-installed[cu13] is not installed" in out
    assert calls[1] == ("org/gone", {"local_files_only": True, "revision": "main"})


def test_check_loads_each_kernel(tmp_path, monkeypatch, capsys):
    plan, path, _, _ = _check_fixture(tmp_path, monkeypatch)
    broken = {**plan["kernels"][0], "variant": "v", "commit": "c0ffee"}
    plan["kernels"] = [
        {**broken, "repo_id": "org/broken-required"},
        {**broken, "repo_id": "org/broken-optional", "required": False},
    ]
    path.write_text(json.dumps(plan))

    assert mod.main(["check", str(path), "--permissive"]) == 1
    out = capsys.readouterr().out
    assert "FAIL org/broken-required@v2: does not load" in out
    assert "warn org/broken-optional@v2: does not load" in out


@pytest.mark.parametrize(
    "drift, message",
    [
        ({"commit": "deadbeef"}, "commit deadbeef, planned c0ffee"),
        ({"variant": "other"}, "variant other, planned v"),
        ({"versions": {"kernels": "0.0.1"}}, "the plan was built with 0.0.1"),
        ({"config": "base_model: org/other\n"}, "differs from the config"),
        ({"schema_version": 2}, "schema_version 2"),
        ({"depends": ["pytest==0.0.1"]}, "kernel dependency pytest==0.0.1 is"),
        ({"resolved": {"pytest": "0.0.1"}}, "the bundle resolved 0.0.1"),
    ],
)
def test_check_enforces_the_lock(tmp_path, monkeypatch, capsys, drift, message):
    plan, path, config, _ = _check_fixture(
        tmp_path,
        monkeypatch,
        commit=drift.get("commit", "c0ffee"),
        variant=drift.get("variant", "v"),
    )
    plan["versions"].update(drift.get("versions", {}))
    plan["schema_version"] = drift.get("schema_version", 1)
    plan["python_depends"] = drift.get("depends", plan["python_depends"])
    plan["python_depends_resolved"] = drift.get("resolved", {})
    if "config" in drift:
        config.write_text(drift["config"])
    path.write_text(json.dumps(plan))
    argv = ["check", str(path), "--config", str(config)]

    assert mod.main(argv) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and message in out

    assert mod.main([*argv, "--permissive"]) == 0
    out = capsys.readouterr().out
    assert "warn" in out and message in out and "FAIL" not in out


def test_check_fails_a_plan_with_errors(tmp_path, monkeypatch, capsys):
    plan, path, _, _ = _check_fixture(tmp_path, monkeypatch)
    plan["errors"] = [
        {
            "repo_id": "org/required",
            "ref": "v1",
            "op": "attention",
            "reason": "config",
            "why": "FileNotFoundError: org/required",
        }
    ]
    path.write_text(json.dumps(plan))
    for flags in ([], ["--permissive"]):
        assert mod.main(["check", str(path), *flags]) == 1
        out = capsys.readouterr().out
        assert "FAIL org/required@v1 (config) was not planned" in out
        assert "FileNotFoundError: org/required" in out


def test_check_passes_an_empty_plan(tmp_path, monkeypatch):
    plan, path, _, calls = _check_fixture(tmp_path, monkeypatch)
    plan.update(kernels=[], errors=[], python_depends=[])
    path.write_text(json.dumps(plan))
    assert mod.main(["check", str(path)]) == 0
    assert calls == []


def test_validated_config_skips_the_host_flash_attn_probe(tmp_path, monkeypatch):
    import axolotl.utils.config as config
    from axolotl.utils.schemas import validation

    seen = []
    monkeypatch.setattr(config, "prepare_plugins", lambda cfg: None)
    monkeypatch.setattr(
        config,
        "validate_config",
        lambda cfg, *_: (
            seen.append(validation._SKIP_HOST_FLASH_ATTN_PROBE.get()) or cfg
        ),
    )
    path = tmp_path / "cfg.yml"
    path.write_text("base_model: org/model\n")
    mod.validated_config(path, _target(), "2.14.0")
    assert seen == [True]
    assert validation._SKIP_HOST_FLASH_ATTN_PROBE.get() is False


def test_host_flash_attn_probe_switch(min_base_cfg, monkeypatch):
    from unittest.mock import Mock

    import transformers.utils

    from axolotl.utils.config import validate_config
    from axolotl.utils.dict import DictDefault
    from axolotl.utils.schemas.validation import skip_host_flash_attn_probe

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    checker = Mock(return_value=True)
    monkeypatch.setattr(transformers.utils, "is_flash_attn_2_available", checker)
    cfg = min_base_cfg | DictDefault(attn_implementation="flash_attention_2")

    with skip_host_flash_attn_probe():
        validated = validate_config(cfg)
    assert validated.attn_implementation == "flash_attention_2"
    checker.assert_not_called()

    validate_config(cfg)
    checker.assert_called_once_with(kernels_fallback_ok=True)
