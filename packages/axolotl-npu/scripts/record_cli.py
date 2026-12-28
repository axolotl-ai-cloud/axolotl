#!/usr/bin/env python3
"""Evidence wrapper for official ``axolotl`` CLI commands.

This script is intentionally *only* an evidence recorder.  It never imports
axolotl/model code, never loads weights and never substitutes for the official
CLI entry point.  It executes the command supplied after ``--`` unchanged,
tees the child stdout/stderr to log files (and to this process' stdout/stderr),
and writes a self-contained evidence directory:

    <out>/command.json    machine-readable record of the run
    <out>/command.txt     human-readable summary of the same run
    <out>/stdout.log      raw child stdout
    <out>/stderr.log      raw child stderr
    <out>/pip_freeze.txt  full ``pip freeze`` output

Exit status is propagated: a non-zero child exit code, a timeout (124), a
launch failure (127), or (when requested) a dirty git worktree (1) makes this
wrapper exit non-zero.  Nothing is ever reported as a pass on failure.

Usage:
    python record_cli.py --out <evidence_dir> [--stdin-file F] [--timeout N]
        [--expected-git-clean] -- <official command argv...>
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime as _dt
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import shlex
import shutil
import signal
import subprocess  # nosec B404  # argv-list execution only
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

SCHEMA_VERSION = 1

ENV_WHITELIST_KEYS = frozenset(
    {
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
)
ENV_WHITELIST_PREFIXES = ("HCCL_", "ASCEND_")
SENSITIVE_KEY_MARKERS = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "API_KEY",
    "PRIVATE_KEY",
)

PIP_SHOW_PACKAGES = (
    "axolotl",
    "axolotl-npu",
    "torch",
    "torch_npu",
    "triton",
    "triton-ascend",
)

ARTIFACT_NAMES = (
    "command.json",
    "command.txt",
    "stdout.log",
    "stderr.log",
    "pip_freeze.txt",
)

PROVENANCE_DISTRIBUTIONS = ("axolotl", "axolotl-npu")
PROVENANCE_PACKAGE_DIRS = {
    "axolotl": ("axolotl",),
    "axolotl-npu": ("axolotl_npu",),
}


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


def _clean_text(value: str) -> str:
    """Return text that can always be JSON/UTF-8 encoded."""
    return value.encode("utf-8", errors="replace").decode("utf-8")


def _is_sensitive_key(key: str) -> bool:
    upper = key.upper()
    return any(marker in upper for marker in SENSITIVE_KEY_MARKERS)


def _looks_like_source_path(entry: str) -> bool:
    """Heuristic: path contains a ``src``/``source`` directory component."""
    if not entry:
        return False
    normalized = entry.replace("\\", "/").rstrip("/")
    if not normalized:
        return False
    parts = [part for part in normalized.split("/") if part]
    return any(part in {"src", "source"} for part in parts)


def _collect_env() -> tuple[dict[str, str], list[str]]:
    warnings: list[str] = []
    env: dict[str, str] = {}
    for key in sorted(os.environ):
        if key in ENV_WHITELIST_KEYS or key.startswith(ENV_WHITELIST_PREFIXES):
            value = (
                "<redacted>" if _is_sensitive_key(key) else _clean_text(os.environ[key])
            )
            env[key] = value

    pythonpath = os.environ.get("PYTHONPATH")
    if pythonpath:
        source_entries = [
            entry
            for entry in pythonpath.split(os.pathsep)
            if entry and _looks_like_source_path(entry)
        ]
        if source_entries:
            warnings.append(
                "PYTHONPATH contains source-like path(s): "
                + ", ".join(_clean_text(entry) for entry in source_entries)
            )
    return env, warnings


def _run_command(
    argv: list[str],
    *,
    timeout: float = 30.0,
    input_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Run a short metadata probe; never raises."""
    result: dict[str, Any] = {
        "command": list(argv),
        "returncode": None,
        "stdout": "",
        "stderr": "",
        "error": None,
    }
    try:
        kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "timeout": timeout,
            "check": False,
        }
        if input_bytes is None:
            kwargs["stdin"] = subprocess.DEVNULL
        else:
            kwargs["input"] = input_bytes
        completed = subprocess.run(argv, **kwargs)  # nosec B603  # argv list, no shell
        stdout = completed.stdout or b""
        stderr = completed.stderr or b""
        result["returncode"] = completed.returncode
        result["stdout"] = _clean_text(stdout.decode("utf-8", errors="replace"))
        result["stderr"] = _clean_text(stderr.decode("utf-8", errors="replace"))
        return result
    except FileNotFoundError:
        result["error"] = f"command not found: {argv[0]}"
        return result
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or b""
        err = exc.stderr or b""
        if isinstance(out, str):
            out = out.encode("utf-8", errors="replace")
        if isinstance(err, str):
            err = err.encode("utf-8", errors="replace")
        result["stdout"] = _clean_text(out.decode("utf-8", errors="replace"))
        result["stderr"] = _clean_text(err.decode("utf-8", errors="replace"))
        result["error"] = f"timeout after {timeout} seconds"
        return result
    except OSError as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    except Exception as exc:  # defensive: probes must never break the wrapper
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _empty_wheel_record() -> dict[str, Any]:
    return {
        "url": None,
        "path": None,
        "exists": False,
        "sha256": None,
        "size_bytes": None,
        "error": None,
    }


def _empty_installed_files_record() -> dict[str, Any]:
    return {
        "source": None,
        "count": 0,
        "total_bytes": 0,
        "files": {},
        "aggregate_sha256": None,
        "missing": [],
        "error": None,
    }


def _read_direct_url(dist: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"present": False, "content": None, "error": None}
    try:
        raw = dist.read_text("direct_url.json")
    except Exception as exc:
        record["error"] = f"failed to read direct_url.json: {type(exc).__name__}: {exc}"
        return record
    if raw is None:
        return record
    record["present"] = True
    try:
        record["content"] = json.loads(raw)
    except (TypeError, ValueError) as exc:
        record["raw"] = _clean_text(raw)
        record["error"] = f"invalid direct_url.json: {type(exc).__name__}: {exc}"
    return record


def _wheel_provenance(direct_url_content: Any) -> dict[str, Any]:
    info = _empty_wheel_record()
    if not isinstance(direct_url_content, dict):
        info["error"] = "direct_url.json content is not a JSON object"
        return info
    url = direct_url_content.get("url")
    if not isinstance(url, str) or not url:
        info["error"] = "direct_url.json has no url"
        return info
    info["url"] = url
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        info["error"] = f"invalid direct_url url: {exc}"
        return info
    if parsed.scheme not in ("", "file"):
        info["error"] = f"direct_url is not a local file URL (scheme={parsed.scheme!r})"
        return info
    if parsed.scheme == "file":
        if parsed.netloc not in ("", "localhost"):
            info["error"] = f"unsupported file URL host: {parsed.netloc!r}"
            return info
        local_path = unquote(parsed.path)
    else:
        local_path = url
    path = Path(local_path)
    info["path"] = str(path)
    try:
        if not path.exists():
            info["error"] = f"wheel file not found: {path}"
            return info
        info["exists"] = True
        if not path.is_file():
            info["error"] = f"direct_url path is not a file: {path}"
            return info
        if path.suffix != ".whl":
            info["error"] = f"direct_url path is not a .whl file: {path}"
            return info
        sha256, size_bytes = _sha256_file(path)
        info["sha256"] = sha256
        info["size_bytes"] = size_bytes
    except Exception as exc:
        info["error"] = f"failed to hash wheel file: {type(exc).__name__}: {exc}"
    return info


def _installed_files_provenance(dist: Any, dist_name: str) -> dict[str, Any]:
    info = _empty_installed_files_record()
    entries: list[str] = []
    try:
        dist_files = dist.files
    except Exception as exc:
        info["error"] = (
            f"failed to read distribution RECORD: {type(exc).__name__}: {exc}"
        )
        return info
    if dist_files is not None:
        for entry in dist_files:
            rel = str(entry).replace("\\", "/")
            if rel.endswith(".py"):
                entries.append(rel)
        if entries:
            entries = sorted(set(entries))
            info["source"] = "RECORD"
    if not entries:
        try:
            root = Path(str(dist.locate_file("")))
            hints = PROVENANCE_PACKAGE_DIRS.get(
                dist_name, (dist_name.replace("-", "_"),)
            )
            for hint in hints:
                package_dir = root / hint
                if not package_dir.is_dir():
                    continue
                for path in sorted(package_dir.rglob("*.py")):
                    entries.append(path.relative_to(root).as_posix())
            if entries:
                entries = sorted(set(entries))
                info["source"] = "site-packages"
        except Exception as exc:
            info["error"] = (
                "failed to scan site-packages for installed files: "
                f"{type(exc).__name__}: {exc}"
            )
            return info
    try:
        for rel in entries:
            target = Path(str(dist.locate_file(rel)))
            if not target.is_file():
                info["missing"].append(rel)
                continue
            sha256, size_bytes = _sha256_file(target)
            info["files"][rel] = sha256
            info["total_bytes"] += size_bytes
    except Exception as exc:
        info["error"] = f"failed to hash installed files: {type(exc).__name__}: {exc}"
        return info
    sorted_items = sorted(info["files"].items())
    aggregate = hashlib.sha256()
    for rel, file_sha256 in sorted_items:
        aggregate.update(rel.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(file_sha256.encode("ascii"))
        aggregate.update(b"\n")
    info["count"] = len(sorted_items)
    if sorted_items:
        info["aggregate_sha256"] = aggregate.hexdigest()
    return info


def _distribution_provenance(name: str) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": name,
        "installed": False,
        "version": None,
        "direct_url": {"present": False, "content": None, "error": None},
        "wheel": _empty_wheel_record(),
        "installed_files": _empty_installed_files_record(),
        "errors": [],
    }
    try:
        dist = importlib_metadata.distribution(name)
    except importlib_metadata.PackageNotFoundError:
        return record
    except Exception as exc:
        record["errors"].append(
            f"failed to locate distribution: {type(exc).__name__}: {exc}"
        )
        return record
    record["installed"] = True
    try:
        record["version"] = dist.version
    except Exception as exc:
        record["errors"].append(f"failed to read version: {type(exc).__name__}: {exc}")
    direct_url = _read_direct_url(dist)
    record["direct_url"] = direct_url
    if direct_url.get("error"):
        record["errors"].append(direct_url["error"])
    if direct_url.get("present") and direct_url.get("content") is not None:
        wheel = _wheel_provenance(direct_url["content"])
        record["wheel"] = wheel
        if wheel.get("error"):
            record["errors"].append(wheel["error"])
    installed_files = _installed_files_provenance(dist, name)
    record["installed_files"] = installed_files
    if installed_files.get("error"):
        record["errors"].append(installed_files["error"])
    missing = installed_files.get("missing") or []
    if missing:
        record["errors"].append("missing installed Python files: " + ", ".join(missing))
    return record


def _collect_installed_provenance() -> dict[str, Any]:
    distributions: dict[str, Any] = {}
    errors: list[str] = []
    for name in PROVENANCE_DISTRIBUTIONS:
        try:
            info = _distribution_provenance(name)
        except Exception as exc:  # defensive: provenance must never fail a run
            info = {
                "name": name,
                "installed": False,
                "version": None,
                "direct_url": {"present": False, "content": None, "error": None},
                "wheel": _empty_wheel_record(),
                "installed_files": _empty_installed_files_record(),
                "errors": [f"unexpected error: {type(exc).__name__}: {exc}"],
            }
        distributions[name] = info
        errors.extend(f"{name}: {message}" for message in info.get("errors", []))
    return {"distributions": distributions, "errors": errors}


def _truncate_summary(text: str, *, max_lines: int, max_chars: int) -> str:
    lines = text.splitlines()
    truncated = lines[:max_lines]
    summary = "\n".join(truncated)
    if len(lines) > max_lines:
        summary += f"\n... ({len(lines) - max_lines} more lines omitted)"
    if len(summary) > max_chars:
        summary = summary[:max_chars] + "\n... (truncated)"
    return summary


def _git_snapshot(cwd: Path) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "available": False,
        "head": None,
        "status_porcelain": None,
        "dirty": None,
        "error": None,
    }
    head = _run_command(["git", "-C", str(cwd), "rev-parse", "HEAD"], timeout=15.0)
    if head["error"] or head["returncode"] != 0:
        message = (
            head["error"]
            or head["stderr"].strip()
            or head["stdout"].strip()
            or f"git rev-parse exited with code {head['returncode']}"
        )
        snapshot["error"] = _clean_text(message)
        return snapshot

    snapshot["available"] = True
    snapshot["head"] = head["stdout"].strip()

    status = _run_command(
        ["git", "-C", str(cwd), "status", "--porcelain"], timeout=20.0
    )
    if status["error"] or status["returncode"] != 0:
        message = (
            status["error"]
            or status["stderr"].strip()
            or status["stdout"].strip()
            or f"git status exited with code {status['returncode']}"
        )
        snapshot["error"] = _clean_text(message)
        return snapshot

    snapshot["status_porcelain"] = status["stdout"].rstrip("\n")
    snapshot["dirty"] = bool(snapshot["status_porcelain"].strip())
    return snapshot


def _read_stdin_info(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    try:
        decoded = data.decode("utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        decoded = base64.b64encode(data).decode("ascii")
        encoding = "base64"
    return {
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "encoding": encoding,
        "content": _clean_text(decoded),
    }


def _collect_metadata(out_dir: Path, warnings: list[str]) -> dict[str, Any]:
    env, env_warnings = _collect_env()
    warnings.extend(env_warnings)

    which_axolotl = shutil.which("axolotl")
    beside_python = Path(sys.executable).with_name("axolotl")
    axolotl_beside_python = str(beside_python) if beside_python.exists() else None
    npu_smi_path = shutil.which("npu-smi")

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=5, thread_name_prefix="record-cli-probe"
    ) as pool:
        py_probe_future = pool.submit(
            _run_command, [sys.executable, "-V"], timeout=15.0
        )
        pip_version_future = pool.submit(
            _run_command,
            [sys.executable, "-m", "pip", "--version"],
            timeout=30.0,
        )
        pip_show_future = pool.submit(
            _run_command,
            [sys.executable, "-m", "pip", "show", *PIP_SHOW_PACKAGES],
            timeout=90.0,
        )
        pip_freeze_future = pool.submit(
            _run_command,
            [sys.executable, "-m", "pip", "freeze"],
            timeout=90.0,
        )
        npu_future = (
            pool.submit(_run_command, [npu_smi_path, "info"], timeout=10.0)
            if npu_smi_path
            else None
        )

        py_probe = py_probe_future.result()
        pip_version_probe = pip_version_future.result()
        pip_show_probe = pip_show_future.result()
        pip_freeze_probe = pip_freeze_future.result()
        npu_probe = npu_future.result() if npu_future is not None else None

    python_version = py_probe["stdout"].strip() or py_probe["stderr"].strip() or None
    if py_probe["error"]:
        warnings.append(f"python -V probe failed: {py_probe['error']}")

    pip_version = (
        pip_version_probe["stdout"].strip()
        or pip_version_probe["stderr"].strip()
        or None
    )
    if pip_version_probe["error"]:
        warnings.append(f"pip --version probe failed: {pip_version_probe['error']}")

    pip_freeze_path = out_dir / "pip_freeze.txt"
    freeze_text = pip_freeze_probe["stdout"]
    try:
        pip_freeze_path.write_text(freeze_text, encoding="utf-8", errors="replace")
    except OSError as exc:
        warnings.append(f"failed to write {pip_freeze_path}: {exc}")

    pip_freeze_info = {
        "path": str(pip_freeze_path),
        "command": pip_freeze_probe["command"],
        "returncode": pip_freeze_probe["returncode"],
        "line_count": len(freeze_text.splitlines()),
        "error": pip_freeze_probe["error"],
    }

    if npu_smi_path is None:
        npu_smi = {
            "command": ["npu-smi", "info"],
            "available": False,
            "returncode": None,
            "summary": "",
            "stderr": "",
            "error": "npu-smi not found on PATH",
            "ok": False,
        }
    else:
        assert npu_probe is not None
        error = npu_probe["error"]
        if error is None and npu_probe["returncode"] != 0:
            error = f"npu-smi exited with code {npu_probe['returncode']}"
        npu_smi = {
            "command": npu_probe["command"],
            "available": True,
            "returncode": npu_probe["returncode"],
            "summary": _truncate_summary(
                npu_probe["stdout"], max_lines=60, max_chars=8000
            ),
            "stderr": _truncate_summary(
                npu_probe["stderr"], max_lines=20, max_chars=2000
            ),
            "error": error,
            "ok": error is None and npu_probe["returncode"] == 0,
        }
    if not npu_smi["ok"]:
        warnings.append(f"npu-smi unavailable: {npu_smi['error']}")

    installed_provenance = _collect_installed_provenance()
    for error in installed_provenance["errors"]:
        warnings.append(f"installed provenance: {error}")

    return {
        "env": env,
        "which_axolotl": which_axolotl,
        "axolotl_beside_python": axolotl_beside_python,
        "python_executable": sys.executable,
        "python_version": python_version,
        "pip_version": pip_version,
        "pip_show": {
            "command": pip_show_probe["command"],
            "returncode": pip_show_probe["returncode"],
            "stdout": pip_show_probe["stdout"],
            "stderr": pip_show_probe["stderr"],
            "error": pip_show_probe["error"],
        },
        "pip_freeze": pip_freeze_info,
        "installed_provenance": installed_provenance,
        "npu_smi": npu_smi,
    }


def _pump_stream(stream: Any, log_file: Any, parent_stream: Any) -> None:
    """Tee a child pipe to a log file and to the parent stream."""
    if stream is None:
        return
    try:
        while True:
            try:
                chunk = stream.read(8192)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            try:
                log_file.write(chunk)
                log_file.flush()
            except (OSError, ValueError):
                pass
            try:
                buffer = getattr(parent_stream, "buffer", None)
                if buffer is not None:
                    buffer.write(chunk)
                    buffer.flush()
                else:
                    parent_stream.write(chunk.decode("utf-8", errors="replace"))
                    parent_stream.flush()
            except (OSError, ValueError):
                pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _execute_command(
    argv: list[str],
    *,
    cwd: Path,
    stdin_path: Path | None,
    timeout: float | None,
    stdout_log: Path,
    stderr_log: Path,
) -> dict[str, Any]:
    started_at = _utc_now()
    started_mono = time.monotonic()
    timed_out = False
    launch_error: str | None = None
    returncode: int | None = None

    with stdout_log.open("wb") as out_log, stderr_log.open("wb") as err_log:
        stdin_handle: Any = None
        if stdin_path is not None:
            try:
                stdin_handle = stdin_path.open("rb")
            except OSError as exc:
                launch_error = f"cannot open stdin file {stdin_path}: {exc}"

        try:
            if launch_error is None:
                popen_kwargs: dict[str, Any] = {
                    "cwd": str(cwd),
                    "stdin": stdin_handle
                    if stdin_handle is not None
                    else subprocess.DEVNULL,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.PIPE,
                }
                if os.name == "posix":
                    popen_kwargs["start_new_session"] = True
                try:
                    proc = subprocess.Popen(  # nosec B603  # argv list, no shell
                        argv, **popen_kwargs
                    )
                except FileNotFoundError:
                    launch_error = f"command not found: {argv[0]}"
                    proc = None
                except PermissionError as exc:
                    launch_error = f"permission denied launching {argv[0]}: {exc}"
                    proc = None
                except OSError as exc:
                    launch_error = (
                        f"failed to launch {argv[0]}: {type(exc).__name__}: {exc}"
                    )
                    proc = None

                if proc is not None:
                    out_thread = threading.Thread(
                        target=_pump_stream,
                        args=(proc.stdout, out_log, sys.stdout),
                        name="record-cli-stdout",
                        daemon=True,
                    )
                    err_thread = threading.Thread(
                        target=_pump_stream,
                        args=(proc.stderr, err_log, sys.stderr),
                        name="record-cli-stderr",
                        daemon=True,
                    )
                    out_thread.start()
                    err_thread.start()

                    try:
                        returncode = proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        _kill_process_tree(proc)
                        try:
                            returncode = proc.wait(timeout=10.0)
                        except subprocess.TimeoutExpired:
                            returncode = None

                    for thread in (out_thread, err_thread):
                        thread.join(timeout=10.0)
                    for stream in (proc.stdout, proc.stderr):
                        if stream is not None and not stream.closed:
                            try:
                                stream.close()
                            except OSError:
                                pass
        finally:
            if stdin_handle is not None:
                try:
                    stdin_handle.close()
                except OSError:
                    pass

    ended_at = _utc_now()
    duration_seconds = round(time.monotonic() - started_mono, 6)
    return {
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_seconds": duration_seconds,
        "exit_code": returncode,
        "timed_out": timed_out,
        "launch_error": launch_error,
    }


def _render_command_txt(record: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("record_cli evidence")
    lines.append(f"schema_version: {record['schema_version']}")
    lines.append(f"started_at: {record['started_at']}")
    lines.append(f"ended_at: {record['ended_at']}")
    lines.append(f"duration_seconds: {record['duration_seconds']}")
    lines.append(f"cwd: {record['cwd']}")
    lines.append(f"command_line: {record['command_line']}")
    lines.append("argv:")
    for index, arg in enumerate(record["argv"]):
        lines.append(f"  [{index}] {arg!r}")
    lines.append(f"timeout_seconds: {record['timeout_seconds']}")
    lines.append(f"expected_git_clean: {record['expected_git_clean']}")
    lines.append(f"exit_code: {record['exit_code']}")
    lines.append(f"wrapper_exit_code: {record['wrapper_exit_code']}")
    lines.append(f"timed_out: {record['timed_out']}")
    lines.append(f"launch_error: {record['launch_error']}")
    lines.append(f"status: {record['status']}")
    lines.append(f"success: {record['success']}")
    lines.append(f"failure_reasons: {record['failure_reasons']}")
    lines.append("warnings:")
    if record["warnings"]:
        for warning in record["warnings"]:
            lines.append(f"  - {warning}")
    else:
        lines.append("  (none)")
    lines.append("stdin:")
    stdin_info = record.get("stdin")
    if stdin_info is None:
        lines.append("  (none)")
    else:
        lines.append(f"  path: {stdin_info['path']}")
        lines.append(f"  sha256: {stdin_info['sha256']}")
        lines.append(f"  size_bytes: {stdin_info['size_bytes']}")
        lines.append(f"  encoding: {stdin_info['encoding']}")
        lines.append(f"  content: {stdin_info['content']!r}")
    lines.append("env (whitelisted):")
    if record["env"]:
        for key in sorted(record["env"]):
            lines.append(f"  {key}={record['env'][key]}")
    else:
        lines.append("  (none)")
    lines.append(f"which_axolotl: {record['which_axolotl']}")
    lines.append(f"axolotl_beside_python: {record['axolotl_beside_python']}")
    lines.append(f"python_executable: {record['python_executable']}")
    lines.append(f"python_version: {record['python_version']}")
    lines.append(f"pip_version: {record['pip_version']}")
    lines.append(f"pip_freeze_path: {record['pip_freeze']['path']}")
    lines.append("installed_provenance:")
    provenance = record.get("installed_provenance") or {}
    distributions = provenance.get("distributions") or {}
    if not distributions:
        lines.append("  (none)")
    else:
        for name in sorted(distributions):
            info = distributions[name]
            if not info.get("installed"):
                lines.append(f"  {name}: (not installed)")
                continue
            lines.append(f"  {name}: version={info.get('version')}")
            direct_url = info.get("direct_url") or {}
            lines.append(f"    direct_url_present: {bool(direct_url.get('present'))}")
            if direct_url.get("content") is not None:
                lines.append(
                    "    direct_url: "
                    + json.dumps(
                        direct_url["content"],
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                )
            if direct_url.get("error"):
                lines.append(f"    direct_url_error: {direct_url['error']}")
            wheel = info.get("wheel") or {}
            lines.append(f"    wheel_sha256: {wheel.get('sha256')}")
            if wheel.get("error"):
                lines.append(f"    wheel_error: {wheel['error']}")
            installed_files = info.get("installed_files") or {}
            lines.append(
                "    installed_py_files: "
                f"count={installed_files.get('count')} "
                f"aggregate_sha256={installed_files.get('aggregate_sha256')}"
            )
            if installed_files.get("error"):
                lines.append(f"    installed_files_error: {installed_files['error']}")
    for error in provenance.get("errors") or []:
        lines.append(f"  error: {error}")
    lines.append(f"npu_smi_ok: {record['npu_smi']['ok']}")
    lines.append("git:")
    for label in ("before", "after"):
        snap = record["git"][label]
        lines.append(f"  {label}:")
        lines.append(f"    available: {snap['available']}")
        lines.append(f"    head: {snap['head']}")
        lines.append(f"    dirty: {snap['dirty']}")
        lines.append(f"    error: {snap['error']}")
        lines.append("    status_porcelain:")
        status = snap["status_porcelain"]
        if status:
            for status_line in status.splitlines():
                lines.append(f"      {status_line}")
        else:
            lines.append("      (empty)" if status == "" else "      (unavailable)")
    lines.append("artifacts:")
    for name, path in sorted(record["artifacts"].items()):
        lines.append(f"  {name}: {path}")
    return "\n".join(lines) + "\n"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="record_cli.py",
        description=(
            "证据取证 wrapper：原样执行官方 axolotl 命令并记录 command.json / "
            "command.txt / stdout.log / stderr.log。"
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        help="evidence output directory (created if missing)",
    )
    parser.add_argument(
        "--stdin-file",
        default=None,
        help="file whose bytes are fed to the child's stdin and recorded",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="timeout in seconds for the child command",
    )
    parser.add_argument(
        "--expected-git-clean",
        action="store_true",
        help=(
            "fail (non-zero wrapper exit) if git status --porcelain is non-empty "
            "after the command; dirty status is always recorded as a warning"
        ),
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="official command argv, conventionally after '--'",
    )
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("missing official command after '--'")
    args.command = command
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be greater than 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    cwd = Path(os.getcwd())

    out_dir = Path(args.out).expanduser().resolve()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(
            f"record_cli: cannot create output directory {out_dir}: {exc}",
            file=sys.stderr,
        )
        return 2
    if not out_dir.is_dir():
        print(
            f"record_cli: output path is not a directory: {out_dir}",
            file=sys.stderr,
        )
        return 2

    artifacts = {
        "command_json": out_dir / "command.json",
        "command_txt": out_dir / "command.txt",
        "stdout_log": out_dir / "stdout.log",
        "stderr_log": out_dir / "stderr.log",
        "pip_freeze": out_dir / "pip_freeze.txt",
    }
    for name in ARTIFACT_NAMES:
        stale_path = out_dir / name
        try:
            if stale_path.is_dir() and not stale_path.is_symlink():
                print(
                    f"record_cli: stale artifact path is a directory: {stale_path}",
                    file=sys.stderr,
                )
                return 2
            stale_path.unlink(missing_ok=True)
        except OSError as exc:
            print(
                f"record_cli: cannot replace stale artifact {stale_path}: {exc}",
                file=sys.stderr,
            )
            return 2

    stdin_path = Path(args.stdin_file).expanduser() if args.stdin_file else None
    stdin_info: dict[str, Any] | None = None
    if stdin_path is not None:
        try:
            stdin_info = _read_stdin_info(stdin_path)
        except OSError as exc:
            print(
                f"record_cli: cannot read stdin file {stdin_path}: {exc}",
                file=sys.stderr,
            )
            return 2

    warnings: list[str] = []
    git_before = _git_snapshot(cwd)
    metadata = _collect_metadata(out_dir, warnings)
    exec_result = _execute_command(
        args.command,
        cwd=cwd,
        stdin_path=stdin_path,
        timeout=args.timeout,
        stdout_log=artifacts["stdout_log"],
        stderr_log=artifacts["stderr_log"],
    )
    git_after = _git_snapshot(cwd)

    if not git_before["available"]:
        warnings.append(f"git snapshot unavailable before run: {git_before['error']}")
    if not git_after["available"]:
        warnings.append(f"git snapshot unavailable after run: {git_after['error']}")
    if git_before["available"] and git_before["dirty"]:
        warnings.append("git worktree is dirty before run")
    if git_after["available"] and git_after["dirty"]:
        warnings.append("git worktree is dirty after run")

    head_changed: bool | None = None
    if (
        git_before["available"]
        and git_after["available"]
        and git_before["head"]
        and git_after["head"]
    ):
        head_changed = git_before["head"] != git_after["head"]
    git_record = {
        "cwd": str(cwd),
        "before": git_before,
        "after": git_after,
        "head_changed": head_changed,
        "dirty_after": git_after["dirty"],
        "clean_after": bool(git_after["available"] and git_after["dirty"] is False),
    }

    failure_reasons: list[str] = []
    launch_error = exec_result["launch_error"]
    timed_out = exec_result["timed_out"]
    exit_code = exec_result["exit_code"]
    if launch_error is not None:
        failure_reasons.append("launch_error")
    if timed_out:
        failure_reasons.append("timeout")
    if (
        launch_error is None
        and not timed_out
        and exit_code is not None
        and exit_code != 0
    ):
        failure_reasons.append("nonzero_exit")
    if launch_error is None and not timed_out and exit_code is None:
        failure_reasons.append("missing_exit_code")

    if args.expected_git_clean:
        if git_after["available"] and git_after["dirty"] is True:
            failure_reasons.append("git_dirty")
        elif not git_after["available"] or git_after["dirty"] is None:
            failure_reasons.append("git_unavailable")

    if launch_error is not None:
        wrapper_exit_code = 127
    elif timed_out:
        wrapper_exit_code = 124
    elif exit_code is not None and exit_code != 0:
        wrapper_exit_code = exit_code if exit_code > 0 else 128 + abs(exit_code)
    elif failure_reasons:
        wrapper_exit_code = 1
    else:
        wrapper_exit_code = 0

    success = not failure_reasons
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": "record_cli",
        "argv": list(args.command),
        "command_line": shlex.join(args.command),
        "cwd": str(cwd),
        "timeout_seconds": args.timeout,
        "expected_git_clean": bool(args.expected_git_clean),
        "started_at": exec_result["started_at"],
        "ended_at": exec_result["ended_at"],
        "duration_seconds": exec_result["duration_seconds"],
        "exit_code": exit_code,
        "wrapper_exit_code": wrapper_exit_code,
        "timed_out": timed_out,
        "launch_error": launch_error,
        "success": success,
        "status": "pass" if success else "fail",
        "failure_reasons": failure_reasons,
        "warnings": warnings,
        "stdin": stdin_info,
        **metadata,
        "git": git_record,
        "artifacts": {key: str(path) for key, path in artifacts.items()},
    }

    try:
        artifacts["command_json"].write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            errors="replace",
        )
        artifacts["command_txt"].write_text(
            _render_command_txt(record),
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        print(
            f"record_cli: failed to write evidence files in {out_dir}: {exc}",
            file=sys.stderr,
        )
        return 2

    if launch_error is not None:
        print(f"record_cli: {launch_error}", file=sys.stderr)
    elif timed_out:
        print(
            f"record_cli: command timed out after {args.timeout} seconds",
            file=sys.stderr,
        )
    elif exit_code is not None and exit_code != 0:
        print(
            f"record_cli: command exited with code {exit_code}",
            file=sys.stderr,
        )
    if "git_dirty" in failure_reasons:
        print(
            "record_cli: --expected-git-clean set but git worktree is dirty after run",
            file=sys.stderr,
        )
    elif "git_unavailable" in failure_reasons:
        print(
            "record_cli: --expected-git-clean set but git status is unavailable "
            "after run",
            file=sys.stderr,
        )

    return wrapper_exit_code


if __name__ == "__main__":
    raise SystemExit(main())
