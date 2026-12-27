#!/usr/bin/env bash
# run_local_tests.sh — local CPU unit tests + installed-state assertions for
# the standalone axolotl-npu plugin.
#
# Usage:
#   scripts/run_local_tests.sh --venv DIR [--repo DIR] [--unit-only]
#                              [--check-only] [--allow-editable]
#                              [-- PYTEST_ARGS...]
#
# What it does:
#   1. Default full mode prints and validates the NPU stack versions
#      (python/torch/torch_npu/triton/triton-ascend) from the venv.
#      --unit-only skips torch/torch_npu/triton imports and NPU stack version
#      checks so it can run on development hosts without an NPU stack.
#   2. Asserts, with PYTHONPATH unset, that:
#        - axolotl loads from the venv site-packages and is a non-editable
#          wheel install (direct_url.json points to a .whl);
#        - axolotl-npu loads from the venv site-packages and is a non-editable
#          wheel install by default. With --allow-editable (for plugin
#          development installs such as install_npu.sh --dev-editable) an
#          editable axolotl-npu is accepted, asserted editable, and warned
#          about; non-editable installs keep the strict wheel assertions;
#        - every installed axolotl_npu .py file (ignoring __pycache__) has the
#          same sha256 as the corresponding file under the repository
#          packages/axolotl-npu/src/axolotl_npu tree; the compared file count
#          is printed and mismatches/missing/extra files fail;
#        - the axolotl.plugins entry point
#          axolotl-npu -> axolotl_npu.plugin:NpuPlugin exists.
#   3. Runs the repository test suite tests/integrations/axolotl_npu with the venv
#      python from a temporary working directory outside the repository, with
#      PYTHONPATH and AXOLOTL_NPU_TEST_SOURCE unset, so the repository test
#      files exercise the installed wheel in venv site-packages instead of the
#      repository src tree. The import sources are printed and asserted
#      explicitly. (tests/integrations/axolotl_npu/conftest.py only prepends
#      repository src when AXOLOTL_NPU_TEST_SOURCE=1 for explicit source-tree
#      development runs.)
#
# This script does NOT run NPU end-to-end tests; those are executed separately
# on the official NPU validation matrix. The npu-plugin GitHub Actions
# workflow runs these CPU unit tests in CI.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_REPO="$(cd "$SCRIPT_DIR/../../.." && pwd)"

VENV_DIR=""
REPO_DIR=""
UNIT_ONLY=0
CHECK_ONLY=0
ALLOW_EDITABLE=0
EXTRA_PYTEST_ARGS=()

usage() {
    cat <<'EOF'
Usage: run_local_tests.sh --venv DIR [options]

Options:
  --venv DIR        Virtual environment containing installed axolotl and
                    axolotl-npu packages (required).
  --repo DIR        Axolotl repository checkout (default: derived from this
                    script location, i.e. <repo>/packages/axolotl-npu/scripts).
  --unit-only       Skip torch/torch_npu/triton imports and NPU stack version
                    checks; run only installed-state source assertions,
                    entry-point assertion, and local CPU unit tests. Intended
                    for development hosts without an NPU stack. Default mode
                    validates the NPU stack versions too.
  --check-only      Run only the installed-state/version assertions and skip
                    pytest. Alias: --install-check-only.
  --allow-editable  Allow an editable axolotl-npu install (development mode,
                    e.g. install_npu.sh --dev-editable); prints a warning.
                    Default strict mode requires a non-editable wheel and is
                    required for clean-environment validation.
  -- PYTEST_ARGS... Pass remaining arguments unchanged to pytest.
  -h, --help        Show this help and exit.

Notes:
  Default strict mode tests the installed axolotl_npu wheel from venv
  site-packages: pytest runs from a temporary directory outside the repository
  with PYTHONPATH and AXOLOTL_NPU_TEST_SOURCE unset, and every installed
  axolotl_npu .py file (ignoring __pycache__) is sha256-compared with the
  repository packages/axolotl-npu/src/axolotl_npu tree. For explicit
  source-tree test development, set AXOLOTL_NPU_TEST_SOURCE=1 directly (test
  conftest then prepends repository src).
EOF
}

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv)
            [[ $# -ge 2 ]] || fail "--venv requires a directory"
            VENV_DIR="$2"
            shift 2
            ;;
        --venv=*)
            VENV_DIR="${1#*=}"
            shift
            ;;
        --repo)
            [[ $# -ge 2 ]] || fail "--repo requires a directory"
            REPO_DIR="$2"
            shift 2
            ;;
        --repo=*)
            REPO_DIR="${1#*=}"
            shift
            ;;
        --unit-only)
            UNIT_ONLY=1
            shift
            ;;
        --check-only|--install-check-only)
            CHECK_ONLY=1
            shift
            ;;
        --allow-editable)
            ALLOW_EDITABLE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            EXTRA_PYTEST_ARGS=("$@")
            break
            ;;
        -*)
            fail "unknown argument: $1"
            ;;
        *)
            fail "unexpected argument: $1"
            ;;
    esac
done

[[ -n "$VENV_DIR" ]] || fail "--venv DIR is required"
[[ -d "$VENV_DIR" ]] || fail "venv directory does not exist: $VENV_DIR"
VENV_DIR="$(cd "$VENV_DIR" && pwd)"
VENV_PY="$VENV_DIR/bin/python"
[[ -x "$VENV_PY" ]] || fail "venv python not found: $VENV_PY"

if [[ -z "$REPO_DIR" ]]; then
    REPO_DIR="$DEFAULT_REPO"
fi
[[ -d "$REPO_DIR" ]] || fail "repository directory does not exist: $REPO_DIR"
REPO_DIR="$(cd "$REPO_DIR" && pwd)"

TESTS_DIR="$REPO_DIR/tests/integrations/axolotl_npu"
SRC_DIR="$REPO_DIR/packages/axolotl-npu/src"
[[ -d "$TESTS_DIR" ]] || fail "repository tests directory not found: $TESTS_DIR"
[[ -d "$SRC_DIR" ]] || fail "repository plugin source directory not found: $SRC_DIR"

echo "[local-tests] venv: $VENV_DIR"
echo "[local-tests] repo: $REPO_DIR"
echo "[local-tests] tests: $TESTS_DIR"
echo "[local-tests] repo source (sha256 reference only; not on test sys.path/PYTHONPATH): $SRC_DIR"
if [[ "$UNIT_ONLY" -eq 1 ]]; then
    echo "[local-tests] mode: --unit-only (skip NPU stack imports/version checks; installed-state assertions + local CPU unit tests only; no NPU e2e)"
else
    echo "[local-tests] mode: full local checks (NPU stack version validation + installed-state assertions + local CPU unit tests; no NPU e2e)"
fi
if [[ "$ALLOW_EDITABLE" -eq 1 ]]; then
    echo "[local-tests] --allow-editable: editable axolotl-npu allowed (development mode; clean validation requires default strict mode)"
fi

# ---------------------------------------------------------------------------
# 1. Installed-state assertions and version printout (PYTHONPATH unset)
# ---------------------------------------------------------------------------
echo "[local-tests] checking installed packages with PYTHONPATH unset (venv site-packages)"
(
    cd "$VENV_DIR"
    env -u PYTHONPATH AXOLOTL_DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1 \
        RUN_LOCAL_UNIT_ONLY="$UNIT_ONLY" \
        RUN_LOCAL_ALLOW_EDITABLE="$ALLOW_EDITABLE" \
        "$VENV_PY" - "$VENV_DIR" "$SRC_DIR" <<'PY'
import hashlib
import importlib.metadata as md
import json
import os
import sys
import sysconfig
from pathlib import Path

def dist_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None

def direct_url_info(dist_name):
    raw = md.distribution(dist_name).read_text("direct_url.json")
    if raw is None:
        raise AssertionError(
            f"{dist_name} has no direct_url.json; expected a non-editable wheel install"
        )
    return json.loads(raw)

unit_only = bool(int(os.environ.get("RUN_LOCAL_UNIT_ONLY", "0")))
allow_editable = bool(int(os.environ.get("RUN_LOCAL_ALLOW_EDITABLE", "0")))

import axolotl
import axolotl_npu

print(f"[versions] python={sys.version.split()[0]}")
print(f"[versions] axolotl={dist_version('axolotl')}")
print(f"[versions] axolotl-npu={dist_version('axolotl-npu')}")

if unit_only:
    print("[versions] unit-only: skipping torch/torch_npu/triton imports and NPU stack version checks")
else:
    import torch
    import torch_npu
    import triton

    torch_dist = dist_version("torch")
    torch_npu_dist = dist_version("torch_npu")
    triton_dist = dist_version("triton")
    triton_ascend_dist = dist_version("triton-ascend")
    print(f"[versions] torch dist={torch_dist} runtime={torch.__version__}")
    print(f"[versions] torch_npu dist={torch_npu_dist} runtime={torch_npu.__version__}")
    print(f"[versions] triton dist={triton_dist} runtime={triton.__version__}")
    print(f"[versions] triton-ascend dist={triton_ascend_dist}")

    assert torch_dist == "2.14.0+cpu", torch_dist
    assert torch.__version__ == torch_dist, (torch.__version__, torch_dist)
    assert torch_npu_dist == "2.14.0", torch_npu_dist
    assert torch_npu.__version__ == torch_npu_dist, (torch_npu.__version__, torch_npu_dist)
    assert triton_dist == "3.5.0", triton_dist
    assert triton_ascend_dist == "3.2.1", triton_ascend_dist
    # The triton-ascend overlay overwrites triton package files in place; its
    # runtime __version__ is 3.2.0 while dist metadata remains triton 3.5.0.
    assert triton.__version__ == "3.2.0", f"overlay not active: triton runtime {triton.__version__}"
    print("[versions] NPU stack versions validated")

site_packages = Path(sysconfig.get_paths()["purelib"]).resolve()
print(f"[source] venv site-packages={site_packages}")

root_file = Path(axolotl.__file__).resolve()
plugin_file = Path(axolotl_npu.__file__).resolve()
print(f"[source] installed axolotl={root_file}")
print(f"[source] installed axolotl_npu={plugin_file}")

# Root axolotl must always be a non-editable wheel in venv site-packages.
assert site_packages in root_file.parents, (
    f"axolotl is not loaded from venv site-packages: {root_file}"
)
root_du = direct_url_info("axolotl")
print(f"[source] axolotl direct_url={root_du}")
assert not root_du.get("dir_info", {}).get("editable"), root_du
assert root_du.get("url", "").endswith(".whl"), (
    f"axolotl is not installed from a wheel: {root_du}"
)

plugin_du = direct_url_info("axolotl-npu")
print(f"[source] axolotl-npu direct_url={plugin_du}")
plugin_editable = bool(plugin_du.get("dir_info", {}).get("editable"))
if plugin_editable:
    if not allow_editable:
        raise AssertionError(
            "axolotl-npu is installed editable (development install); "
            "reinstall it as a wheel for clean validation, or pass "
            "--allow-editable only for local plugin development"
        )
    print(
        "[warn] axolotl-npu is an editable install (allowed by --allow-editable; "
        "clean-environment validation requires the default strict wheel mode)",
        file=sys.stderr,
    )
    assert plugin_du.get("dir_info", {}).get("editable"), plugin_du
else:
    assert site_packages in plugin_file.parents, (
        f"axolotl_npu is not loaded from venv site-packages: {plugin_file}"
    )
    assert not plugin_du.get("dir_info", {}).get("editable"), plugin_du
    assert plugin_du.get("url", "").endswith(".whl"), (
        f"axolotl-npu is not installed from a wheel: {plugin_du}"
    )

# Every installed axolotl_npu .py file must match the repository source tree
# byte-for-byte in sha256 (ignoring __pycache__).
repo_pkg_root = Path(sys.argv[2]).resolve() / "axolotl_npu"
installed_pkg_root = plugin_file.parent


def _package_py_files(root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        files[path.relative_to(root).as_posix()] = path
    return files


assert repo_pkg_root.is_dir(), f"repository package source missing: {repo_pkg_root}"
repo_py = _package_py_files(repo_pkg_root)
installed_py = _package_py_files(installed_pkg_root)
assert repo_py, f"no repository .py files found under {repo_pkg_root}"
assert installed_py, f"no installed .py files found under {installed_pkg_root}"
missing_installed = sorted(set(repo_py) - set(installed_py))
extra_installed = sorted(set(installed_py) - set(repo_py))
assert not missing_installed, (
    f"installed axolotl_npu is missing .py file(s): {missing_installed}"
)
assert not extra_installed, (
    f"installed axolotl_npu has extra .py file(s) not in repository source: "
    f"{extra_installed}"
)
sha_mismatches: list[tuple[str, str, str]] = []
for rel in sorted(repo_py):
    repo_hash = hashlib.sha256(repo_py[rel].read_bytes()).hexdigest()
    installed_hash = hashlib.sha256(installed_py[rel].read_bytes()).hexdigest()
    if repo_hash != installed_hash:
        sha_mismatches.append((rel, repo_hash, installed_hash))
assert not sha_mismatches, (
    f"installed axolotl_npu .py sha256 mismatch vs repository source: {sha_mismatches}"
)
print(
    f"[source] axolotl_npu .py sha256 match: {len(repo_py)} file(s) "
    f"(installed={installed_pkg_root}, repo={repo_pkg_root}; __pycache__ ignored)"
)
print("AXOLOTL_NPU_PY_SHA256_ASSERT=OK")

eps = [
    ep
    for ep in md.entry_points(group="axolotl.plugins")
    if ep.name == "axolotl-npu"
]
assert eps, "axolotl-npu entry point missing from group axolotl.plugins"
assert eps[0].value == "axolotl_npu.plugin:NpuPlugin", eps[0].value
print(f"[entry_point] axolotl.plugins: axolotl-npu -> {eps[0].value}")

# Confirm the installed axolotl integration surface used by the plugin imports.
from axolotl.integrations.base import BasePlugin  # noqa: E402

assert hasattr(BasePlugin, "register")
print("[source] installed axolotl.integrations.base import: OK")
print("INSTALLED_STATE_ASSERT=OK")
PY
)

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "[local-tests] --check-only: skipping pytest"
    exit 0
fi

TEST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/run_local_tests.XXXXXX")"
trap 'rm -rf "$TEST_TMP"' EXIT
case "$TEST_TMP/" in
    "$REPO_DIR"/*)
        fail "temporary test working directory must be outside repository: $TEST_TMP"
        ;;
esac

# ---------------------------------------------------------------------------
# 2. Verify the repository tests will import the installed wheel while
#    axolotl_npu stays in venv site-packages (run from outside the repo with
#    PYTHONPATH and AXOLOTL_NPU_TEST_SOURCE unset).
# ---------------------------------------------------------------------------
echo "[local-tests] checking test import sources from $TEST_TMP (PYTHONPATH and AXOLOTL_NPU_TEST_SOURCE unset)"
(
    cd "$TEST_TMP"
    env -u PYTHONPATH -u AXOLOTL_NPU_TEST_SOURCE \
        AXOLOTL_DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1 \
        RUN_LOCAL_ALLOW_EDITABLE="$ALLOW_EDITABLE" \
        "$VENV_PY" - "$SRC_DIR" "$TESTS_DIR" "$REPO_DIR" <<'PY'
import os
import sys
import sysconfig
from pathlib import Path

import axolotl
import axolotl_npu

src_dir = Path(sys.argv[1]).resolve()
tests_dir = Path(sys.argv[2]).resolve()
repo_dir = Path(sys.argv[3]).resolve()
site_packages = Path(sysconfig.get_paths()["purelib"]).resolve()
allow_editable = bool(int(os.environ.get("RUN_LOCAL_ALLOW_EDITABLE", "0")))
cwd = Path.cwd().resolve()

plugin_file = Path(axolotl_npu.__file__).resolve()
root_file = Path(axolotl.__file__).resolve()

print(f"[test-source] cwd={cwd}")
print(f"[test-source] axolotl_npu={plugin_file}")
print(f"[test-source] axolotl={root_file}")
print(f"[test-source] tests={tests_dir}")

assert cwd != repo_dir and repo_dir not in cwd.parents, (
    f"tests must run from outside the repository, cwd={cwd} repo={repo_dir}"
)
if site_packages not in plugin_file.parents:
    assert allow_editable and src_dir in plugin_file.parents, (
        f"axolotl_npu does not resolve to installed venv site-packages {site_packages} "
        f"(or allowed editable source {src_dir}): {plugin_file}"
    )
assert site_packages in root_file.parents, (
    f"axolotl does not resolve to installed venv site-packages {site_packages}: {root_file}"
)
assert tests_dir.is_dir(), f"tests directory missing: {tests_dir}"
print("TEST_IMPORT_SOURCE_ASSERT=OK")
PY
)

env -u PYTHONPATH "$VENV_PY" -m pytest --version >/dev/null 2>&1 \
    || fail "pytest is not installed in $VENV_DIR; install requirements-test.txt first"

# ---------------------------------------------------------------------------
# 3. Run the repository tests with the venv python from outside the repo
#    (installed wheel on sys.path; repository src is not injected)
# ---------------------------------------------------------------------------
echo "[local-tests] running pytest from $TEST_TMP: $TESTS_DIR (installed wheel; no NPU e2e; CPU CI workflow: .github/workflows/npu-plugin.yml)"
(
    cd "$TEST_TMP"
    exec env -u PYTHONPATH -u AXOLOTL_NPU_TEST_SOURCE \
        AXOLOTL_DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1 \
        TMPDIR="$TEST_TMP" \
        "$VENV_PY" -m pytest "$TESTS_DIR" --confcutdir="$TESTS_DIR" -q -p no:cacheprovider "${EXTRA_PYTEST_ARGS[@]}"
)

echo "[local-tests] done: repository test files passed with the venv python (installed wheel)"
