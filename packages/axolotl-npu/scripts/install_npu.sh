#!/usr/bin/env bash
# install_npu.sh — reproducible offline installer for Axolotl + axolotl-npu on Ascend NPU.
#
# Usage:
#   scripts/install_npu.sh --wheelhouse DIR --venv DIR [--root-repo DIR]
#                          [--dev-editable] [--allow-dirty]
#
# Default install order (all package installs are offline, from --wheelhouse):
#   1. Check python3.12 and CANN availability.
#   2. Create or validate the Python 3.12 venv.
#   3. Record install source state in
#      <venv>/.install_npu_dist/install_source_state.txt: HEAD commit,
#      `git status --porcelain` output, and dirty diff sha256 for ROOT_REPO (and
#      the plugin directory when it lives outside ROOT_REPO). A clean source
#      tree is required by default (tracked or untracked changes fail);
#      --allow-dirty is for development only and still records state + diff hash.
#   4. Verify every wheelhouse artifact against the repository manifest
#      requirements/wheelhouse-manifest.txt via prepare_wheelhouse.sh
#      --verify-only (missing, hash-mismatched, or unlisted wheel/archive files
#      fail immediately). Counts are read dynamically from the manifest; the
#      wheelhouse SHA256SUMS is optional legacy metadata.
#   5. Install torch==2.14.0+cpu.
#   6. Install torch_npu==2.14.0 (must not change the torch version).
#   7. Build the root axolotl wheel and install it with constraints-npu.txt so
#      root dependencies are resolved from the wheelhouse (no CUDA torch).
#      Build sources are staged under <venv>/.install_npu_dist/src (tar
#      excludes .git, build, outputs, *.egg-info, __pycache__, .pytest_cache,
#      .ruff_cache) before pip wheel so the repository is not written to.
#   8. Install requirements-npu.txt (NPU increments) and requirements-test.txt.
#   9. Build and install the axolotl-npu plugin wheel from the same staged tree
#      when the plugin lives inside the repository (or a separate staged copy),
#      non-editable by default. --dev-editable installs from the real plugin
#      source directory with pip -e (development only; may create ignored
#      egg-info there).
#  10. Install triton-ascend==3.2.1 LAST with --no-deps (overlays triton 3.5.0).
#  11. Assert versions/entry point and compare `pip check` with known-pip-check.txt
#      (the whitelist file is required; exit status 0 passes; non-zero status is
#      accepted only when output is non-empty and every line matches).
#
# Every pip invocation runs with PYTHONPATH unset (`env -u PYTHONPATH`) so an
# external source tree cannot shadow the venv/site-packages or wheelhouse
# resolution; CANN environment variables are left untouched.
#
# Default clean mode stages sources and builds wheels under
# <venv>/.install_npu_dist and asserts that no new build/egg-info artifacts were
# created in the repository or plugin source directory. This script does not use
# /tmp.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REQ_DIR="$PKG_DIR/requirements"

WHEELHOUSE=""
VENV_DIR=""
ROOT_REPO=""
DEV_EDITABLE=0
ALLOW_DIRTY=0

usage() {
    sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --wheelhouse)
            [[ $# -ge 2 ]] || fail "--wheelhouse requires a directory"
            WHEELHOUSE="$2"
            shift 2
            ;;
        --venv)
            [[ $# -ge 2 ]] || fail "--venv requires a directory"
            VENV_DIR="$2"
            shift 2
            ;;
        --root-repo)
            [[ $# -ge 2 ]] || fail "--root-repo requires a directory"
            ROOT_REPO="$2"
            shift 2
            ;;
        --dev-editable)
            DEV_EDITABLE=1
            shift
            ;;
        --allow-dirty)
            ALLOW_DIRTY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

[[ -n "$WHEELHOUSE" ]] || fail "--wheelhouse DIR is required"
[[ -n "$VENV_DIR" ]] || fail "--venv DIR is required"
[[ -d "$WHEELHOUSE" ]] || fail "wheelhouse directory does not exist: $WHEELHOUSE"
WHEELHOUSE="$(cd "$WHEELHOUSE" && pwd)"

if [[ -z "$ROOT_REPO" ]]; then
    ROOT_REPO="$(cd "$SCRIPT_DIR/../../.." && pwd)"
fi
[[ -d "$ROOT_REPO" ]] || fail "root repository directory does not exist: $ROOT_REPO"
[[ -f "$ROOT_REPO/pyproject.toml" ]] || fail "root repo has no pyproject.toml: $ROOT_REPO"
ROOT_REPO="$(cd "$ROOT_REPO" && pwd)"

CONSTRAINTS="$REQ_DIR/constraints-npu.txt"
REQ_NPU="$REQ_DIR/requirements-npu.txt"
REQ_TEST="$REQ_DIR/requirements-test.txt"
KNOWN_PIP_CHECK="$REQ_DIR/known-pip-check.txt"
WHEELHOUSE_MANIFEST="$REQ_DIR/wheelhouse-manifest.txt"
PREPARE_WHEELHOUSE="$SCRIPT_DIR/prepare_wheelhouse.sh"
for f in "$CONSTRAINTS" "$REQ_NPU" "$REQ_TEST" "$KNOWN_PIP_CHECK" \
         "$WHEELHOUSE_MANIFEST" "$PREPARE_WHEELHOUSE"; do
    [[ -f "$f" ]] || fail "missing required file: $f"
done

# ---------------------------------------------------------------------------
# 1. Toolchain checks: Python 3.12 + CANN
# ---------------------------------------------------------------------------
command -v python3.12 >/dev/null 2>&1 || fail "python3.12 not found in PATH"
PY312_VERSION="$(python3.12 -c 'import sys; print(sys.version.split()[0])')"
[[ "$PY312_VERSION" == 3.12.* ]] || fail "python3.12 is required, found $PY312_VERSION"
echo "[check] python3.12: $PY312_VERSION"

CANN_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann}}"
[[ -d "$CANN_HOME" ]] || fail "CANN installation not found at $CANN_HOME (set ASCEND_HOME_PATH)"
CANN_VERSION="unknown"
for vf in "$CANN_HOME/version.cfg" "$CANN_HOME/../ascend-toolkit/latest/version.cfg"; do
    if [[ -f "$vf" ]]; then
        CANN_VERSION="$(head -n 1 "$vf" 2>/dev/null || true)"
        break
    fi
done
if [[ "$CANN_VERSION" == "unknown" ]]; then
    CANN_VERSION="$(basename "$CANN_HOME")"
fi
echo "[check] CANN: $CANN_HOME ($CANN_VERSION)"

# ---------------------------------------------------------------------------
# 2. Create / validate venv
# ---------------------------------------------------------------------------
if [[ ! -d "$VENV_DIR" ]]; then
    echo "[venv] creating $VENV_DIR with python3.12 -m venv"
    python3.12 -m venv "$VENV_DIR"
else
    echo "[venv] using existing $VENV_DIR"
fi
VENV_DIR="$(cd "$VENV_DIR" && pwd)"
VENV_PY="$VENV_DIR/bin/python"
[[ -x "$VENV_PY" ]] || fail "venv python not found: $VENV_PY"
VENV_VERSION="$("$VENV_PY" -c 'import sys; print(sys.version.split()[0])')"
[[ "$VENV_VERSION" == 3.12.* ]] || fail "venv must be Python 3.12, found $VENV_VERSION"
echo "[venv] python: $VENV_VERSION"
echo "[venv] pip: $(env -u PYTHONPATH "$VENV_PY" -m pip --version)"

BUILD_DIR="$VENV_DIR/.install_npu_dist"
mkdir -p "$BUILD_DIR"
SOURCE_STATE_FILE="$BUILD_DIR/install_source_state.txt"
DIRTY_SOURCES=()

# Hash tracked changes against HEAD plus untracked file contents so the
# recorded value changes for any dirty state listed by `git status --porcelain`.
dirty_diff_sha256() {
    local dir="$1"
    (
        cd "$dir" || exit 1
        {
            git -c core.quotepath=false diff --binary --no-color HEAD 2>/dev/null \
                || git -c core.quotepath=false diff --binary --no-color
            while IFS= read -r -d '' path; do
                printf 'untracked %s\n' "$path"
                if [[ -L "$path" ]]; then
                    printf 'symlink -> %s\n' "$(readlink -- "$path")"
                elif [[ -f "$path" ]]; then
                    sha256sum -- "$path"
                else
                    printf 'non-regular-file\n'
                fi
            done < <(git -c core.quotepath=false ls-files --others --exclude-standard -z)
        } | sha256sum | awk '{print $1}'
    )
}

record_git_source_state() {
    local label="$1"
    local dir="$2"
    local head status_output diff_hash
    if ! git -C "$dir" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        {
            printf '\n[%s]\n' "$label"
            printf 'path=%s\n' "$dir"
            printf 'git_repo=no\n'
        } >> "$SOURCE_STATE_FILE"
        fail "$label is not a git work tree: $dir (cannot record HEAD/status/diff hash)"
    fi
    if ! head="$(git -C "$dir" rev-parse HEAD 2>/dev/null)"; then
        {
            printf '\n[%s]\n' "$label"
            printf 'path=%s\n' "$dir"
            printf 'git_repo=yes\n'
            printf 'head=unavailable\n'
        } >> "$SOURCE_STATE_FILE"
        fail "$label has no readable HEAD commit: $dir"
    fi
    status_output="$(git -C "$dir" status --porcelain)"
    diff_hash="$(dirty_diff_sha256 "$dir")"
    {
        printf '\n[%s]\n' "$label"
        printf 'path=%s\n' "$dir"
        printf 'git_repo=yes\n'
        printf 'head=%s\n' "$head"
        printf 'status_porcelain_begin\n'
        if [[ -z "$status_output" ]]; then
            printf '(clean)\n'
        else
            printf '%s\n' "$status_output"
        fi
        printf 'status_porcelain_end\n'
        printf 'dirty_diff_sha256=%s\n' "$diff_hash"
    } >> "$SOURCE_STATE_FILE"
    if [[ -n "$status_output" ]]; then
        DIRTY_SOURCES+=("$label:$dir")
    fi
}

echo "[source-state] recording install source state in $SOURCE_STATE_FILE"
{
    printf '# install_npu.sh install source state\n'
    printf 'recorded_at=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'allow_dirty=%s\n' "$ALLOW_DIRTY"
} > "$SOURCE_STATE_FILE"

record_git_source_state "root_repo" "$ROOT_REPO"
if [[ "$PKG_DIR" == "$ROOT_REPO"/* ]]; then
    {
        printf '\n[plugin_source]\n'
        printf 'path=%s\n' "$PKG_DIR"
        printf 'location=inside_root_repo (covered by root_repo state)\n'
    } >> "$SOURCE_STATE_FILE"
else
    record_git_source_state "plugin_source" "$PKG_DIR"
fi

if (( ${#DIRTY_SOURCES[@]} > 0 )); then
    if [[ "$ALLOW_DIRTY" -eq 1 ]]; then
        echo "[source-state] WARNING: --allow-dirty: dirty source tree(s): ${DIRTY_SOURCES[*]}"
        echo "[source-state] state and diff hash recorded in $SOURCE_STATE_FILE"
    else
        echo "ERROR: source tree is not clean (tracked or untracked changes):" >&2
        printf '  %s\n' "${DIRTY_SOURCES[@]}" >&2
        echo "Full status/diff hash recorded in $SOURCE_STATE_FILE" >&2
        fail "commit or stash source changes before installing, or pass --allow-dirty for development installs"
    fi
else
    echo "[source-state] OK: clean source tree recorded in $SOURCE_STATE_FILE"
fi

export PIP_NO_INDEX=1
export PIP_FIND_LINKS="$WHEELHOUSE"
export PIP_DISABLE_PIP_VERSION_CHECK=1

# ---------------------------------------------------------------------------
# 3. Verify every wheelhouse artifact against the repository manifest
# ---------------------------------------------------------------------------
echo "[manifest] verifying all artifacts in $WHEELHOUSE against $WHEELHOUSE_MANIFEST"
bash "$PREPARE_WHEELHOUSE" --verify-only \
    --wheelhouse "$WHEELHOUSE" --manifest "$WHEELHOUSE_MANIFEST" \
    || fail "wheelhouse verification against repository manifest failed: $WHEELHOUSE_MANIFEST"
echo "[manifest] OK (repository manifest is authoritative; wheelhouse SHA256SUMS is optional)"

require_wheel() {
    local pattern="$1"
    if ! compgen -G "$WHEELHOUSE/$pattern" >/dev/null; then
        fail "required wheel missing from wheelhouse: $pattern"
    fi
}
require_wheel 'torch-2.14.0+cpu-cp312-cp312-*.whl'
require_wheel 'torch_npu-2.14.0-cp312-cp312-*.whl'
require_wheel 'triton-3.5.0-cp312-*.whl'
require_wheel 'triton_ascend-3.2.1-cp312-*.whl'

rm -f "$BUILD_DIR"/axolotl-*.whl "$BUILD_DIR"/axolotl_npu-*.whl

STAGE_ROOT="$BUILD_DIR/src"
SNAPSHOT_PRE="$BUILD_DIR/build-artifacts.pre.txt"
SNAPSHOT_POST="$BUILD_DIR/build-artifacts.post.txt"
SNAPSHOT_NEW="$BUILD_DIR/build-artifacts.new.txt"

snapshot_build_artifacts() {
    local root
    for root in "$ROOT_REPO" "$PKG_DIR"; do
        [[ -d "$root" ]] || continue
        find "$root" \
            \( -name '.git' -o -path "$root/.git" \) -prune -o \
            \( -name build -o -name '*.egg-info' -o -name '__pycache__' -o -name '.pytest_cache' \
               -o -path '*/build/*' -o -path '*.egg-info/*' -o -path '*/__pycache__/*' \
               -o -path '*/.pytest_cache/*' \) -print
    done 2>/dev/null | sort -u
}

stage_source_tree() {
    local src="$1"
    local dest="$2"
    rm -rf "$dest"
    mkdir -p "$dest"
    tar -C "$src" \
        --exclude='./.git' --exclude='./.git/*' \
        --exclude='.git' --exclude='*/.git' --exclude='*/.git/*' \
        --exclude='build' --exclude='*/build' --exclude='*/build/*' \
        --exclude='*.egg-info' --exclude='*.egg-info/*' \
        --exclude='outputs' --exclude='*/outputs' --exclude='*/outputs/*' \
        --exclude='__pycache__' --exclude='*/__pycache__' --exclude='*/__pycache__/*' \
        --exclude='.pytest_cache' --exclude='*/.pytest_cache' --exclude='*/.pytest_cache/*' \
        --exclude='.ruff_cache' --exclude='*/.ruff_cache' --exclude='*/.ruff_cache/*' \
        -cf - . | tar -C "$dest" -xf -
}

snapshot_build_artifacts > "$SNAPSHOT_PRE"

# ---------------------------------------------------------------------------
# 4. torch==2.14.0+cpu
# ---------------------------------------------------------------------------
echo "[install] torch==2.14.0+cpu"
env -u PYTHONPATH "$VENV_PY" -m pip install --no-index --find-links "$WHEELHOUSE" -c "$CONSTRAINTS" \
    "torch==2.14.0+cpu"
TORCH_BEFORE_NPU="$("$VENV_PY" -c 'import importlib.metadata as m; print(m.version("torch"))')"
[[ "$TORCH_BEFORE_NPU" == "2.14.0+cpu" ]] \
    || fail "expected torch 2.14.0+cpu after torch install, got $TORCH_BEFORE_NPU"

# ---------------------------------------------------------------------------
# 5. torch_npu==2.14.0 (must not change torch version)
# ---------------------------------------------------------------------------
echo "[install] torch_npu==2.14.0"
env -u PYTHONPATH "$VENV_PY" -m pip install --no-index --find-links "$WHEELHOUSE" -c "$CONSTRAINTS" \
    "torch_npu==2.14.0"
TORCH_AFTER_NPU="$("$VENV_PY" -c 'import importlib.metadata as m; print(m.version("torch"))')"
[[ "$TORCH_AFTER_NPU" == "2.14.0+cpu" ]] \
    || fail "torch version changed after torch_npu install: $TORCH_AFTER_NPU"
echo "[check] torch kept at $TORCH_AFTER_NPU after torch_npu install"

# ---------------------------------------------------------------------------
# 6. Root project wheel + root dependencies (offline, constrained, staged)
# ---------------------------------------------------------------------------
echo "[stage] staging repository source under $STAGE_ROOT"
stage_source_tree "$ROOT_REPO" "$STAGE_ROOT"
[[ -f "$STAGE_ROOT/pyproject.toml" && -f "$STAGE_ROOT/VERSION" ]] \
    || fail "staged root source is incomplete: $STAGE_ROOT"
if [[ "$PKG_DIR" == "$ROOT_REPO"/* ]]; then
    STAGE_PLUGIN="$STAGE_ROOT/${PKG_DIR#"$ROOT_REPO"/}"
else
    STAGE_PLUGIN="$BUILD_DIR/plugin-src"
fi
echo "[build] root axolotl wheel from staged source $STAGE_ROOT (source: $ROOT_REPO)"
env -u PYTHONPATH "$VENV_PY" -m pip wheel --no-deps --no-index --find-links "$WHEELHOUSE" \
    -c "$CONSTRAINTS" "$STAGE_ROOT" -w "$BUILD_DIR"
ROOT_WHEELS=( "$BUILD_DIR"/axolotl-*.whl )
[[ ${#ROOT_WHEELS[@]} -eq 1 && -f "${ROOT_WHEELS[0]}" ]] \
    || fail "expected exactly one axolotl wheel in $BUILD_DIR, found: ${ROOT_WHEELS[*]:-none}"
ROOT_WHEEL="${ROOT_WHEELS[0]}"
echo "[install] root wheel: $(basename "$ROOT_WHEEL")"
echo "[check] confirming root dependencies resolve offline from the wheelhouse"
env -u PYTHONPATH "$VENV_PY" -m pip install --dry-run --no-index --find-links "$WHEELHOUSE" \
    -c "$CONSTRAINTS" "$ROOT_WHEEL"
env -u PYTHONPATH "$VENV_PY" -m pip install --no-index --find-links "$WHEELHOUSE" -c "$CONSTRAINTS" \
    "$ROOT_WHEEL"

# ---------------------------------------------------------------------------
# 7. NPU increments and test tooling
# ---------------------------------------------------------------------------
echo "[install] requirements-npu.txt"
env -u PYTHONPATH "$VENV_PY" -m pip install --no-index --find-links "$WHEELHOUSE" -c "$CONSTRAINTS" \
    -r "$REQ_NPU"

echo "[install] requirements-test.txt"
env -u PYTHONPATH "$VENV_PY" -m pip install --no-index --find-links "$WHEELHOUSE" -c "$CONSTRAINTS" \
    -r "$REQ_TEST"

# ---------------------------------------------------------------------------
# 8. Plugin wheel (default non-editable; --dev-editable uses -e)
# ---------------------------------------------------------------------------
if [[ "$DEV_EDITABLE" -eq 1 ]]; then
    echo "[install] axolotl-npu plugin editable (-e $PKG_DIR)"
    env -u PYTHONPATH "$VENV_PY" -m pip install --no-index --find-links "$WHEELHOUSE" --no-deps \
        -e "$PKG_DIR"
else
    if [[ "$PKG_DIR" != "$ROOT_REPO"/* ]]; then
        echo "[stage] staging plugin source under $STAGE_PLUGIN (source: $PKG_DIR)"
        stage_source_tree "$PKG_DIR" "$STAGE_PLUGIN"
    fi
    [[ -f "$STAGE_PLUGIN/pyproject.toml" ]] \
        || fail "staged plugin source is incomplete: $STAGE_PLUGIN"
    echo "[build] axolotl-npu plugin wheel from staged source $STAGE_PLUGIN (source: $PKG_DIR)"
    env -u PYTHONPATH "$VENV_PY" -m pip wheel --no-deps --no-index --find-links "$WHEELHOUSE" \
        -c "$CONSTRAINTS" "$STAGE_PLUGIN" -w "$BUILD_DIR"
    PLUGIN_WHEELS=( "$BUILD_DIR"/axolotl_npu-*.whl )
    [[ ${#PLUGIN_WHEELS[@]} -eq 1 && -f "${PLUGIN_WHEELS[0]}" ]] \
        || fail "expected exactly one axolotl_npu wheel in $BUILD_DIR, found: ${PLUGIN_WHEELS[*]:-none}"
    PLUGIN_WHEEL="${PLUGIN_WHEELS[0]}"
    echo "[install] plugin wheel: $(basename "$PLUGIN_WHEEL")"
    env -u PYTHONPATH "$VENV_PY" -m pip install --no-index --find-links "$WHEELHOUSE" -c "$CONSTRAINTS" \
        "$PLUGIN_WHEEL"
fi

if [[ "$DEV_EDITABLE" -eq 0 ]]; then
    snapshot_build_artifacts > "$SNAPSHOT_POST"
    comm -13 "$SNAPSHOT_PRE" "$SNAPSHOT_POST" > "$SNAPSHOT_NEW" || true
    if [[ -s "$SNAPSHOT_NEW" ]]; then
        echo "ERROR: default install created build/egg-info/cache artifacts in the repository or plugin source tree:" >&2
        cat "$SNAPSHOT_NEW" >&2
        fail "default clean mode must not write build/egg-info/cache artifacts into source trees"
    fi
    echo "[clean-check] OK: no new build/egg-info/__pycache__/.pytest_cache artifacts under $ROOT_REPO or $PKG_DIR"
else
    echo "[clean-check] --dev-editable: skipping source-tree cleanliness assertion (pip -e may create ignored egg-info under $PKG_DIR)"
fi

# ---------------------------------------------------------------------------
# 9. triton-ascend overlay LAST with --no-deps
# ---------------------------------------------------------------------------
echo "[install] triton-ascend==3.2.1 --no-deps (overlay, last step)"
env -u PYTHONPATH "$VENV_PY" -m pip install --no-index --find-links "$WHEELHOUSE" --no-deps \
    "triton-ascend==3.2.1"

# ---------------------------------------------------------------------------
# 10. Assertions: versions, entry point, pip check whitelist
# ---------------------------------------------------------------------------
echo "[verify] versions, site-packages source, entry point (PYTHONPATH unset)"
INSTALL_NPU_DEV_EDITABLE="$DEV_EDITABLE" env -u PYTHONPATH "$VENV_PY" - "$PKG_DIR" <<'PY'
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

import torch
import torch_npu
import triton
import axolotl
import axolotl_npu

torch_dist = dist_version("torch")
torch_npu_dist = dist_version("torch_npu")
triton_dist = dist_version("triton")
triton_ascend_dist = dist_version("triton-ascend")

print(f"python={sys.version.split()[0]}")
print(f"torch dist={torch_dist} runtime={torch.__version__}")
print(f"torch_npu dist={torch_npu_dist} runtime={torch_npu.__version__}")
print(f"triton dist={triton_dist} runtime={triton.__version__}")
print(f"triton-ascend dist={triton_ascend_dist}")

assert torch_dist == "2.14.0+cpu", torch_dist
assert torch.__version__ == torch_dist, (torch.__version__, torch_dist)
assert torch_npu_dist == "2.14.0", torch_npu_dist
assert torch_npu.__version__ == torch_npu_dist, (torch_npu.__version__, torch_npu_dist)
assert triton_dist == "3.5.0", triton_dist
assert triton_ascend_dist == "3.2.1", triton_ascend_dist
# The triton-ascend overlay overwrites triton package files in place; its
# runtime __version__ is 3.2.0 while dist metadata remains triton 3.5.0.
assert triton.__version__ == "3.2.0", f"overlay not active: triton runtime {triton.__version__}"

# Root and plugin packages must come from the venv site-packages (wheel install).
site_packages = Path(sysconfig.get_paths()["purelib"]).resolve()
root_file = Path(axolotl.__file__).resolve()
print(f"axolotl file={root_file}")
assert site_packages in root_file.parents, f"axolotl not loaded from site-packages: {root_file}"

def direct_url_info(dist_name):
    raw = md.distribution(dist_name).read_text("direct_url.json")
    return json.loads(raw) if raw else {}

root_du = direct_url_info("axolotl")
assert not root_du.get("dir_info", {}).get("editable"), root_du
assert root_du.get("url", "").endswith(".whl"), f"root axolotl not installed from wheel: {root_du}"

dev_editable = bool(int(os.environ.get("INSTALL_NPU_DEV_EDITABLE", "0")))
plugin_file = Path(axolotl_npu.__file__).resolve()
print(f"axolotl_npu file={plugin_file}")
plugin_du = direct_url_info("axolotl-npu")
if dev_editable:
    assert plugin_du.get("dir_info", {}).get("editable"), plugin_du
else:
    assert site_packages in plugin_file.parents, f"axolotl-npu not loaded from site-packages: {plugin_file}"
    assert not plugin_du.get("dir_info", {}).get("editable"), plugin_du
    assert plugin_du.get("url", "").endswith(".whl"), f"plugin not installed from wheel: {plugin_du}"
print("SITE_PACKAGES_SOURCE_ASSERT=OK")

eps = [ep for ep in md.entry_points(group="axolotl.plugins") if ep.name == "axolotl-npu"]
assert eps, "axolotl-npu entry point missing from group axolotl.plugins"
assert eps[0].value == "axolotl_npu.plugin:NpuPlugin", eps[0].value
print(f"entry_point axolotl.plugins: axolotl-npu -> {eps[0].value}")
print("[verify] versions/site-packages/entry-point OK")
PY

echo "[verify] pip check (captured; status 0 passes; non-zero requires non-empty whitelisted output)"
set +e
PIP_CHECK_OUTPUT="$(env -u PYTHONPATH "$VENV_PY" -m pip check 2>&1)"
PIP_CHECK_STATUS=$?
set -e
printf '%s\n' "$PIP_CHECK_OUTPUT"
echo "[verify] pip check exit=${PIP_CHECK_STATUS}"

[[ -f "$KNOWN_PIP_CHECK" ]] || fail "missing pip check whitelist: $KNOWN_PIP_CHECK"

PIP_CHECK_OUTPUT="$PIP_CHECK_OUTPUT" PIP_CHECK_STATUS="$PIP_CHECK_STATUS" \
    "$VENV_PY" - "$KNOWN_PIP_CHECK" <<'PY'
import os
import re
import sys
from pathlib import Path

known_file = Path(sys.argv[1])
raw_output = os.environ.get("PIP_CHECK_OUTPUT", "")
actual = [line.strip() for line in raw_output.splitlines() if line.strip()]
status_raw = os.environ.get("PIP_CHECK_STATUS", "0").strip()
try:
    status = int(status_raw)
except ValueError:
    print(
        f"[verify] ERROR: invalid pip check exit status: {status_raw!r}",
        file=sys.stderr,
    )
    sys.exit(1)

def normalize(line: str) -> str:
    text = " ".join(line.strip().lower().split())
    # Normalize version-like tokens (e.g. 1.2.3, 0.21.2.dev0, 2.14.0+cpu)
    # so minor version drift does not break the whitelist match.
    return re.sub(
        r"(?<![a-z0-9_.-])\d+(?:\.\d+)+(?:[a-z0-9+_-]|\.[a-z0-9]+)*",
        "<ver>",
        text,
    )

known = set()
for raw in known_file.read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    known.add(normalize(line))

if status == 0:
    print("[verify] pip check: exited 0 (no conflicts reported)")
    sys.exit(0)

if not actual:
    print(
        "[verify] ERROR: pip check exited non-zero with empty output; "
        "refusing to treat this as success",
        file=sys.stderr,
    )
    sys.exit(1)

unknown = [line for line in actual if normalize(line) not in known]
if unknown:
    print("[verify] ERROR: pip check reported non-whitelisted conflict line(s):", file=sys.stderr)
    for line in unknown:
        print(f"  {line}", file=sys.stderr)
    sys.exit(1)
print(f"[verify] pip check: exited {status}; {len(actual)} line(s), all covered by {known_file.name}")
PY

echo "[done] offline installation and verification completed"
