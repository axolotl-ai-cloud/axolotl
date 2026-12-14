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
    assert ops["sonic"] == [
        ["experts", "sonicmoe"],
        ["expert_gemm_nvfp4", "marlin"],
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
    requests = mod.select_requests(["auto"], {"rl": "grpo"}, None, "sm_100")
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
    (request,) = mod.select_requests(["auto"], cfg, facts, None)
    assert request.kernel.repo_id == "kernels-community/vllm-flash-attn3"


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


def test_build_plan_fails_a_required_kernel():
    requests = [KernelRequest(HubKernel("org/missing", version=1), "config")]
    plan = mod.build_plan(requests, _target(), FakeHub({}))
    assert plan["kernels"] == []
    assert [entry["repo_id"] for entry in plan["errors"]] == ["org/missing"]


def test_plan_command_writes_plan_and_deps(tmp_path, monkeypatch, capsys):
    variant = "torch-stable-abi210-cu130-x86_64-linux"
    hub = FakeHub({"org/name": {variant: mod.VariantInfo(python_depends=["einops"])}})
    monkeypatch.setattr(mod, "Hub", lambda: hub)
    (tmp_path / "cfg.yml").write_text("base_model: org/model\n")
    (tmp_path / "pins.txt").write_text("torch==2.14.0+cu130\n")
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
    monkeypatch.setattr(mod, "base_model_type", lambda cfg: None)
    validated = []
    monkeypatch.setattr(
        mod,
        "validated_config",
        lambda path, target, torch: validated.append((path.name, torch)) or {},
    )

    assert mod.main(argv) == 0
    assert validated == [("cfg.yml", "2.14.0")]
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert list(plan)[:4] == ["schema_version", "config_sha256", "versions", "target"]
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
    assert "org/name@main" in capsys.readouterr().err

    hub.repos.clear()
    assert mod.main(argv) == 1


def test_check_command(tmp_path, monkeypatch, capsys):
    import kernels

    config = tmp_path / "config.yaml"
    config.write_text("base_model: org/model\n")
    plan = {
        "schema_version": 1,
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "kernels": [
            {"repo_id": "org/ok", "ref": "v2", "variant": "v", "load": {"version": 2}},
            {
                "repo_id": "org/gone",
                "ref": "main",
                "variant": "v",
                "load": {"revision": "main"},
            },
        ],
        "python_depends": ["pytest", "surely-not-installed[cu13]"],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    calls = []

    def install_kernel(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        if repo_id == "org/gone":
            raise FileNotFoundError("Cannot find a local snapshot")
        return tmp_path / "build" / "v"

    monkeypatch.setattr(kernels, "install_kernel", install_kernel)

    assert mod.main(["check", str(path)]) == 1
    assert calls == [
        ("org/ok", {"local_files_only": True, "version": 2}),
        ("org/gone", {"local_files_only": True, "revision": "main"}),
    ]
    out = capsys.readouterr().out
    assert "ok   org/ok@v2: v" in out
    assert "FAIL org/gone@main" in out
    assert "surely-not-installed[cu13] is not installed" in out
    assert "pytest" not in out.replace("surely", "")
    assert "warning" not in out

    assert mod.main(["check", str(path), "--config", str(config)]) == 1
    assert "warning" not in capsys.readouterr().out
    config.write_text("base_model: org/other\n")
    assert mod.main(["check", str(path), "--config", str(config)]) == 1
    assert "differs from the config this plan was built for" in capsys.readouterr().out
