"""Tests for scripts/record_cli.py (evidence-only CLI wrapper)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess  # nosec B404  # test-only argv execution
import sys
import time
from pathlib import Path
from typing import Any

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "packages"
    / "axolotl-npu"
    / "scripts"
    / "record_cli.py"
)

ALLOWED_ENV_KEYS = {
    "ASCEND_RT_VISIBLE_DEVICES",
    "AXOLOTL_DO_NOT_TRACK",
    "AXOLOTL_NPU_DISABLE",
    "AXOLOTL_NPU_ENABLE_UNVALIDATED",
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "VIRTUAL_ENV",
    "PATH",
    "HF_HOME",
    "HF_DATASETS_CACHE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_CACHE",
    "TRANSFORMERS_OFFLINE",
    "TMPDIR",
    "PYTHONPATH",
}


def run_record_cli(
    args: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    python_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603  # fixed argv, no shell
        [sys.executable, *(python_args or []), str(SCRIPT), *args],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_fake_distribution(
    site_dir: Path,
    wheel_dir: Path,
    *,
    distribution_name: str,
    package_name: str,
    version: str,
    files: dict[str, str],
) -> dict:
    wheel_path = wheel_dir / f"{package_name}-{version}-py3-none-any.whl"
    wheel_bytes = f"fake wheel for {distribution_name} {version}".encode()
    wheel_path.write_bytes(wheel_bytes)
    wheel_sha256 = hashlib.sha256(wheel_bytes).hexdigest()

    package_dir = site_dir / package_name
    expected_hashes: dict[str, str] = {}
    record_lines: list[str] = []
    for rel_path, content in files.items():
        target = package_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        record_rel = f"{package_name}/{rel_path}"
        record_lines.append(f"{record_rel},,")
        expected_hashes[record_rel] = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

    dist_info = site_dir / f"{package_name}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {distribution_name}\nVersion: {version}\n",
        encoding="utf-8",
    )
    (dist_info / "direct_url.json").write_text(
        json.dumps(
            {
                "url": wheel_path.as_uri(),
                "archive_info": {
                    "hash": f"sha256={wheel_sha256}",
                    "hashes": {"sha256": wheel_sha256},
                },
            }
        ),
        encoding="utf-8",
    )
    (dist_info / "RECORD").write_text("\n".join(record_lines) + "\n", encoding="utf-8")
    return {
        "wheel_path": wheel_path,
        "wheel_sha256": wheel_sha256,
        "file_hashes": expected_hashes,
    }


def test_success_records_complete_evidence(tmp_path: Path) -> None:
    out = tmp_path / "evidence"
    command = [
        sys.executable,
        "-c",
        "import sys; print('hello-out'); print('hello-err', file=sys.stderr)",
    ]
    proc = run_record_cli(["--out", str(out), "--", *command], cwd=tmp_path)

    assert proc.returncode == 0, proc.stderr
    assert "hello-out" in proc.stdout
    assert "hello-err" in proc.stderr

    command_json = out / "command.json"
    command_txt = out / "command.txt"
    stdout_log = out / "stdout.log"
    stderr_log = out / "stderr.log"
    for path in (command_json, command_txt, stdout_log, stderr_log):
        assert path.is_file(), path

    assert "hello-out" in stdout_log.read_text(encoding="utf-8")
    assert "hello-err" in stderr_log.read_text(encoding="utf-8")

    data = load_json(command_json)
    required_fields = {
        "argv",
        "command_line",
        "cwd",
        "timeout_seconds",
        "expected_git_clean",
        "started_at",
        "ended_at",
        "duration_seconds",
        "exit_code",
        "wrapper_exit_code",
        "timed_out",
        "launch_error",
        "success",
        "status",
        "failure_reasons",
        "warnings",
        "stdin",
        "env",
        "which_axolotl",
        "axolotl_beside_python",
        "python_executable",
        "python_version",
        "pip_version",
        "pip_show",
        "pip_freeze",
        "installed_provenance",
        "npu_smi",
        "git",
        "artifacts",
    }
    assert required_fields.issubset(data.keys())
    assert set(("distributions", "errors")).issubset(
        data["installed_provenance"].keys()
    )
    assert set(("axolotl", "axolotl-npu")).issubset(
        data["installed_provenance"]["distributions"].keys()
    )
    assert data["argv"] == command
    assert Path(data["cwd"]).resolve() == tmp_path.resolve()
    assert data["exit_code"] == 0
    assert data["wrapper_exit_code"] == 0
    assert data["timed_out"] is False
    assert data["launch_error"] is None
    assert data["success"] is True
    assert data["status"] == "pass"
    assert data["failure_reasons"] == []
    assert data["stdin"] is None
    assert data["started_at"] and data["ended_at"]
    assert data["duration_seconds"] >= 0

    assert isinstance(data["env"], dict)
    assert "PATH" in data["env"]
    assert isinstance(data["python_version"], str)
    assert data["python_version"].lower().startswith("python")
    assert isinstance(data["pip_version"], str)
    assert "pip" in data["pip_version"].lower()

    assert data["pip_show"]["command"][-6:] == [
        "axolotl",
        "axolotl-npu",
        "torch",
        "torch_npu",
        "triton",
        "triton-ascend",
    ]
    assert "returncode" in data["pip_show"]
    assert "stdout" in data["pip_show"]

    freeze_path = Path(data["pip_freeze"]["path"])
    assert freeze_path.is_file()
    assert freeze_path.name == "pip_freeze.txt"
    assert "line_count" in data["pip_freeze"]

    assert set(("available", "ok", "summary", "error")).issubset(data["npu_smi"].keys())
    assert set(
        ("before", "after", "head_changed", "dirty_after", "clean_after")
    ).issubset(data["git"].keys())
    assert set(("available", "head", "status_porcelain", "dirty", "error")).issubset(
        data["git"]["before"].keys()
    )
    assert set(("available", "head", "status_porcelain", "dirty", "error")).issubset(
        data["git"]["after"].keys()
    )

    for key in (
        "command_json",
        "command_txt",
        "stdout_log",
        "stderr_log",
        "pip_freeze",
    ):
        assert Path(data["artifacts"][key]).is_file()

    text = command_txt.read_text(encoding="utf-8")
    assert "record_cli evidence" in text
    assert command[-1] in text


def test_nonzero_exit_is_propagated(tmp_path: Path) -> None:
    out = tmp_path / "evidence"
    command = [
        sys.executable,
        "-c",
        "import sys; print('out-line'); print('err-line', file=sys.stderr); sys.exit(7)",
    ]
    proc = run_record_cli(["--out", str(out), "--", *command], cwd=tmp_path)

    assert proc.returncode == 7, proc.stderr
    assert "out-line" in proc.stdout
    assert "err-line" in proc.stderr
    assert "out-line" in (out / "stdout.log").read_text(encoding="utf-8")
    assert "err-line" in (out / "stderr.log").read_text(encoding="utf-8")

    data = load_json(out / "command.json")
    assert data["exit_code"] == 7
    assert data["wrapper_exit_code"] == 7
    assert data["timed_out"] is False
    assert data["success"] is False
    assert data["status"] == "fail"
    assert "nonzero_exit" in data["failure_reasons"]


def test_timeout_kills_child_and_propagates(tmp_path: Path) -> None:
    out = tmp_path / "evidence"
    command = [
        sys.executable,
        "-c",
        "import time; print('before-sleep', flush=True); time.sleep(30)",
    ]
    started = time.monotonic()
    proc = run_record_cli(
        ["--out", str(out), "--timeout", "1", "--", *command], cwd=tmp_path
    )
    elapsed = time.monotonic() - started

    assert proc.returncode == 124, proc.stderr
    assert elapsed < 20, f"timeout was not enforced promptly: {elapsed:.2f}s"
    assert "timed out" in proc.stderr
    assert "before-sleep" in (out / "stdout.log").read_text(encoding="utf-8")

    data = load_json(out / "command.json")
    assert data["timed_out"] is True
    assert data["wrapper_exit_code"] == 124
    assert data["exit_code"] is None or data["exit_code"] < 0
    assert data["success"] is False
    assert data["status"] == "fail"
    assert "timeout" in data["failure_reasons"]
    assert data["timeout_seconds"] == 1.0


def test_stdin_file_is_passed_and_recorded(tmp_path: Path) -> None:
    out = tmp_path / "evidence"
    stdin_file = tmp_path / "stdin.txt"
    content = "hello-stdin\nline2\n"
    stdin_file.write_text(content, encoding="utf-8")
    command = [
        sys.executable,
        "-c",
        "import sys; data = sys.stdin.read(); print('GOT:' + data.replace('\\n', '|'))",
    ]
    proc = run_record_cli(
        [
            "--out",
            str(out),
            "--stdin-file",
            str(stdin_file),
            "--",
            *command,
        ],
        cwd=tmp_path,
    )

    assert proc.returncode == 0, proc.stderr
    assert "GOT:hello-stdin|line2|" in (out / "stdout.log").read_text(encoding="utf-8")

    data = load_json(out / "command.json")
    stdin_record = data["stdin"]
    assert stdin_record is not None
    assert stdin_record["path"] == str(stdin_file)
    assert stdin_record["content"] == content
    assert stdin_record["encoding"] == "utf-8"
    assert stdin_record["sha256"] == hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert stdin_record["size_bytes"] == len(content.encode("utf-8"))
    assert stdin_record["sha256"] in (out / "command.txt").read_text(encoding="utf-8")


def test_existing_output_dir_stale_files_are_overwritten(tmp_path: Path) -> None:
    out = tmp_path / "evidence"
    out.mkdir()
    (out / "command.json").write_text('{"stale": true}\n', encoding="utf-8")
    (out / "command.txt").write_text("STALE-TEXT\n", encoding="utf-8")
    (out / "stdout.log").write_text("STALE-STDOUT\n", encoding="utf-8")
    (out / "stderr.log").write_text("STALE-STDERR\n", encoding="utf-8")
    (out / "pip_freeze.txt").write_text("STALE-FREEZE\n", encoding="utf-8")

    command = [sys.executable, "-c", "print('fresh-output')"]
    proc = run_record_cli(["--out", str(out), "--", *command], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr

    assert (out / "stdout.log").read_text(encoding="utf-8") == "fresh-output\n"
    assert (out / "stderr.log").read_text(encoding="utf-8") == ""
    for name in (
        "command.json",
        "command.txt",
        "stdout.log",
        "stderr.log",
        "pip_freeze.txt",
    ):
        text = (out / name).read_text(encoding="utf-8")
        assert "STALE" not in text, f"stale content leaked into {name}"
        assert '"stale"' not in text, f"stale content leaked into {name}"

    data = load_json(out / "command.json")
    assert data["argv"] == command
    assert data["success"] is True
    assert data["status"] == "pass"
    assert data["exit_code"] == 0


def test_missing_command_reports_clear_error_and_nonzero(tmp_path: Path) -> None:
    out = tmp_path / "evidence"
    out.mkdir()
    (out / "command.json").write_text('{"stale": true}\n', encoding="utf-8")
    (out / "stdout.log").write_text("STALE-STDOUT\n", encoding="utf-8")
    missing = "axolotl-record-cli-definitely-missing-command"
    proc = run_record_cli(["--out", str(out), "--", missing, "--version"], cwd=tmp_path)

    assert proc.returncode == 127
    assert "command not found" in proc.stderr
    assert missing in proc.stderr

    data = load_json(out / "command.json")
    assert data["launch_error"] is not None
    assert (
        missing in data["launch_error"] or "command not found" in data["launch_error"]
    )
    assert data["exit_code"] is None
    assert data["wrapper_exit_code"] == 127
    assert data["success"] is False
    assert data["status"] == "fail"
    assert "launch_error" in data["failure_reasons"]
    assert "stale" not in data
    assert "STALE" not in (out / "stdout.log").read_text(encoding="utf-8")
    assert missing in (out / "command.txt").read_text(encoding="utf-8")


def test_env_whitelist_filters_secrets_and_warns_on_source_pythonpath(
    tmp_path: Path,
) -> None:
    out = tmp_path / "evidence"
    secret = "super-secret-value-9f3a"  # nosec B105  # test fixture
    token = "top-secret-token-7c1b"  # nosec B105  # test fixture
    env = os.environ.copy()
    env["AXOLOTL_TEST_SECRET"] = secret
    env["MY_SECRET_TOKEN"] = token
    env["HF_HOME"] = str(tmp_path / "hf-home")
    env["ASCEND_RT_VISIBLE_DEVICES"] = "2"
    env["HF_HUB_OFFLINE"] = "1"
    env["AXOLOTL_DO_NOT_TRACK"] = "1"
    env["AXOLOTL_NPU_DISABLE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONPATH"] = str(tmp_path / "src")

    command = [sys.executable, "-c", "print('env-ok')"]
    proc = run_record_cli(["--out", str(out), "--", *command], cwd=tmp_path, env=env)
    assert proc.returncode == 0, proc.stderr

    for name in (
        "command.json",
        "command.txt",
        "stdout.log",
        "stderr.log",
        "pip_freeze.txt",
    ):
        text = (out / name).read_text(encoding="utf-8")
        assert secret not in text, f"secret leaked into {name}"
        assert token not in text, f"secret leaked into {name}"

    data = load_json(out / "command.json")
    assert data["env"]["HF_HOME"] == str(tmp_path / "hf-home")
    assert data["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "2"
    assert data["env"]["HF_HUB_OFFLINE"] == "1"
    assert data["env"]["AXOLOTL_DO_NOT_TRACK"] == "1"
    assert data["env"]["AXOLOTL_NPU_DISABLE"] == "1"
    assert data["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert data["env"]["PYTHONPATH"] == str(tmp_path / "src")
    assert "AXOLOTL_TEST_SECRET" not in data["env"]
    assert "MY_SECRET_TOKEN" not in data["env"]
    for key in data["env"]:
        assert key in ALLOWED_ENV_KEYS or key.startswith(("HCCL_", "ASCEND_"))
    assert any(
        "PYTHONPATH" in warning and "source-like" in warning
        for warning in data["warnings"]
    )


def test_expected_git_clean_fails_on_dirty_after_run(tmp_path: Path) -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not available")
    assert git is not None
    repo = tmp_path / "repo"
    repo.mkdir()

    def git_run(*args: str) -> None:
        subprocess.run(  # nosec B603  # fixed argv, no shell
            [git, *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )

    git_run("init", "-q")
    git_run("config", "user.email", "record-cli-test@example.com")
    git_run("config", "user.name", "Record CLI Test")
    (repo / "README.txt").write_text("initial\n", encoding="utf-8")
    git_run("add", "README.txt")
    git_run("-c", "commit.gpgsign=false", "commit", "-q", "-m", "init")

    out_clean = tmp_path / "out-clean"
    clean_proc = run_record_cli(
        [
            "--out",
            str(out_clean),
            "--expected-git-clean",
            "--",
            sys.executable,
            "-c",
            "print('clean-run')",
        ],
        cwd=repo,
    )
    assert clean_proc.returncode == 0, clean_proc.stderr
    clean_data = load_json(out_clean / "command.json")
    assert clean_data["success"] is True
    assert clean_data["git"]["before"]["available"] is True
    assert clean_data["git"]["before"]["head"] == clean_data["git"]["after"]["head"]
    assert len(clean_data["git"]["after"]["head"]) == 40
    assert clean_data["git"]["after"]["dirty"] is False
    assert clean_data["git"]["clean_after"] is True

    out_dirty = tmp_path / "out-dirty"
    dirty_proc = run_record_cli(
        [
            "--out",
            str(out_dirty),
            "--expected-git-clean",
            "--",
            sys.executable,
            "-c",
            "from pathlib import Path; Path('dirty.txt').write_text('dirty\\n')",
        ],
        cwd=repo,
    )
    assert dirty_proc.returncode == 1
    assert "--expected-git-clean" in dirty_proc.stderr
    dirty_data = load_json(out_dirty / "command.json")
    assert dirty_data["success"] is False
    assert dirty_data["status"] == "fail"
    assert dirty_data["exit_code"] == 0
    assert dirty_data["wrapper_exit_code"] == 1
    assert "git_dirty" in dirty_data["failure_reasons"]
    assert dirty_data["git"]["after"]["dirty"] is True
    assert "dirty.txt" in dirty_data["git"]["after"]["status_porcelain"]
    assert any(
        "dirty" in warning.lower() and "after" in warning.lower()
        for warning in dirty_data["warnings"]
    )

    out_dirty_default = tmp_path / "out-dirty-default"
    default_proc = run_record_cli(
        [
            "--out",
            str(out_dirty_default),
            "--",
            sys.executable,
            "-c",
            "print('dirty-but-no-flag')",
        ],
        cwd=repo,
    )
    assert default_proc.returncode == 0, default_proc.stderr
    default_data = load_json(out_dirty_default / "command.json")
    assert default_data["success"] is True
    assert default_data["status"] == "pass"
    assert default_data["git"]["after"]["dirty"] is True
    assert any("dirty" in warning.lower() for warning in default_data["warnings"])


def test_installed_provenance_records_wheel_and_file_hashes(
    tmp_path: Path,
) -> None:
    site_dir = tmp_path / "site"
    wheel_dir = tmp_path / "wheels"
    site_dir.mkdir()
    wheel_dir.mkdir()

    expected_by_dist: dict[str, dict[str, Any]] = {
        "axolotl": {
            "package_name": "axolotl",
            "version": "0.21.2.dev0",
            "files": {"__init__.py": "AXOLOTL = 1\n", "sub/mod.py": "X = 2\n"},
        },
        "axolotl-npu": {
            "package_name": "axolotl_npu",
            "version": "0.1.0",
            "files": {"__init__.py": "NPU = 1\n", "plugin.py": "NPU = 2\n"},
        },
    }
    expected = {}
    for dist_name, spec in expected_by_dist.items():
        expected[dist_name] = make_fake_distribution(
            site_dir,
            wheel_dir,
            distribution_name=dist_name,
            package_name=spec["package_name"],
            version=spec["version"],
            files=spec["files"],
        )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(site_dir)
    out = tmp_path / "evidence"
    proc = run_record_cli(
        ["--out", str(out), "--", sys.executable, "-c", "print('ok')"],
        cwd=tmp_path,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr

    data = load_json(out / "command.json")
    provenance = data["installed_provenance"]
    assert provenance["errors"] == []
    for dist_name, spec in expected_by_dist.items():
        expected_info = expected[dist_name]
        info = provenance["distributions"][dist_name]
        assert info["installed"] is True
        assert info["version"] == spec["version"]
        assert info["errors"] == []

        direct_url = info["direct_url"]
        assert direct_url["present"] is True
        assert direct_url["error"] is None
        assert direct_url["content"]["url"] == expected_info["wheel_path"].as_uri()
        assert (
            direct_url["content"]["archive_info"]["hashes"]["sha256"]
            == expected_info["wheel_sha256"]
        )

        wheel = info["wheel"]
        assert wheel["exists"] is True
        assert wheel["path"] == str(expected_info["wheel_path"])
        assert wheel["sha256"] == expected_info["wheel_sha256"]
        assert wheel["size_bytes"] == expected_info["wheel_path"].stat().st_size
        assert wheel["error"] is None

        installed_files = info["installed_files"]
        assert installed_files["source"] == "RECORD"
        assert installed_files["count"] == len(expected_info["file_hashes"])
        assert installed_files["files"] == expected_info["file_hashes"]
        assert len(installed_files["aggregate_sha256"]) == 64
        assert installed_files["missing"] == []
        assert installed_files["error"] is None

    text = (out / "command.txt").read_text(encoding="utf-8")
    assert "installed_provenance:" in text
    assert expected["axolotl"]["wheel_sha256"] in text
    assert expected["axolotl-npu"]["wheel_sha256"] in text


def test_installed_provenance_missing_distributions_is_nonfatal(
    tmp_path: Path,
) -> None:
    out = tmp_path / "evidence"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = run_record_cli(
        ["--out", str(out), "--", sys.executable, "-c", "print('ok')"],
        cwd=tmp_path,
        env=env,
        python_args=["-S"],
    )
    assert proc.returncode == 0, proc.stderr

    data = load_json(out / "command.json")
    assert data["success"] is True
    provenance = data["installed_provenance"]
    assert provenance["errors"] == []
    for dist_name in ("axolotl", "axolotl-npu"):
        info = provenance["distributions"][dist_name]
        assert info["installed"] is False
        assert info["version"] is None
        assert info["direct_url"]["present"] is False
        assert info["wheel"]["sha256"] is None
        assert info["installed_files"]["count"] == 0
        assert info["installed_files"]["files"] == {}

    text = (out / "command.txt").read_text(encoding="utf-8")
    assert "installed_provenance:" in text
    assert "axolotl: (not installed)" in text
    assert "axolotl-npu: (not installed)" in text


def test_installed_provenance_wheel_error_is_captured_nonfatally(
    tmp_path: Path,
) -> None:
    site_dir = tmp_path / "site"
    wheel_dir = tmp_path / "wheels"
    site_dir.mkdir()
    wheel_dir.mkdir()
    expected = {}
    for dist_name, package_name, version in (
        ("axolotl", "axolotl", "0.21.2.dev0"),
        ("axolotl-npu", "axolotl_npu", "0.1.0"),
    ):
        expected[dist_name] = make_fake_distribution(
            site_dir,
            wheel_dir,
            distribution_name=dist_name,
            package_name=package_name,
            version=version,
            files={"__init__.py": "VALUE = 1\n"},
        )
    expected["axolotl-npu"]["wheel_path"].unlink()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(site_dir)
    out = tmp_path / "evidence"
    proc = run_record_cli(
        ["--out", str(out), "--", sys.executable, "-c", "print('ok')"],
        cwd=tmp_path,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr

    data = load_json(out / "command.json")
    assert data["success"] is True
    assert data["status"] == "pass"
    provenance = data["installed_provenance"]
    npu = provenance["distributions"]["axolotl-npu"]
    assert npu["installed"] is True
    assert npu["version"] == "0.1.0"
    assert npu["wheel"]["exists"] is False
    assert npu["wheel"]["sha256"] is None
    assert "not found" in npu["wheel"]["error"]
    assert any("axolotl-npu" in error for error in provenance["errors"])
    assert any("installed provenance:" in warning for warning in data["warnings"])
    assert npu["installed_files"]["count"] == 1

    text = (out / "command.txt").read_text(encoding="utf-8")
    assert "wheel_error:" in text
    assert "not found" in text
