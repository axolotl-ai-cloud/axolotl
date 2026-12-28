#!/usr/bin/env bash
# Build an air-gap bundle for Axolotl on an ONLINE staging host.
# Companion to docs/airgapped.qmd; every step below maps to a section there.
#
# Usage:
#   scripts/airgap/build_bundle.sh [step ...]
#
# With no arguments every step runs in order. Pass step names to run a subset,
# e.g. `build_bundle.sh hf_cache manifest archive` after fixing a download.
#
# Knobs (environment variables, defaults in parentheses):
#   BUNDLE          output directory              ($HOME/axolotl-airgap)
#   AXOLOTL_REF     git ref to clone              (main)
#   UV_VERSION      uv release to bundle          (version of the uv on PATH)
#   PY_VERSION      CPython version               (3.14.4)
#   PBS_RELEASE     python-build-standalone tag   (20260414)
#   TARGET_ARCH     x86_64 | aarch64              (uname -m of this host)
#   TORCH_BACKEND   uv torch backend              (cu130)
#   CONFIG          training config to bundle     ($BUNDLE/axolotl/examples/llama-3/lora-1b.yml)
#   KERNELS         space separated Hub kernels   (auto)
#                   auto: what CONFIG loads; all: every kernel Axolotl can load;
#                   none; fa2 fa3 fa4; or org/name[@ref]. Combine freely.
#   TARGET_GPU      smNN, a compute capability, or ampere|ada|hopper|blackwell|blackwell-rtx (unset: any)
#                   picks GPU-specific kernels and drops builds the GPU cannot run
#   TARGET_WORLD_SIZE  training ranks on the target (the config's world_size, else 1)
#   KERNEL_PLAN_STRICT 1 fails the plan when the base model's kernel facts are incomplete (0)
#   CONSTRAINTS     pip constraints file for the resolve, e.g. to hold a kernel's
#                   Python dependencies at known versions (none)
#   EXTRAS          comma separated pyproject extras   (fla,ringmaster,ray,deepspeed; aarch64: ringmaster,ray)
#                   deepspeed is sdist-only and is built here with DS_BUILD_OPS=0
#   PREPROCESS      1 tokenizes the dataset on staging (1)
#   SPLIT_SIZE      split(1) chunk size, empty for no split (empty)
#   STAGING_VENV    venv used for hf/kernels/axolotl preprocess ($BUNDLE/../.venv-airgap-staging)
set -euo pipefail

BUNDLE=${BUNDLE:-$HOME/axolotl-airgap}
AXOLOTL_REF=${AXOLOTL_REF:-main}
PY_VERSION=${PY_VERSION:-3.14.4}
PBS_RELEASE=${PBS_RELEASE:-20260414}
TARGET_ARCH=${TARGET_ARCH:-$(uname -m)}
TORCH_BACKEND=${TORCH_BACKEND:-cu130}
KERNELS=${KERNELS:-auto}
TARGET_GPU=${TARGET_GPU:-}
TARGET_WORLD_SIZE=${TARGET_WORLD_SIZE:-}
KERNEL_PLAN_STRICT=${KERNEL_PLAN_STRICT:-0}
CONSTRAINTS=${CONSTRAINTS:-}
if [ "${TARGET_ARCH:-$(uname -m)}" = aarch64 ]; then EXTRAS=${EXTRAS-ringmaster,ray}; else EXTRAS=${EXTRAS-fla,ringmaster,ray,deepspeed}; fi
PREPROCESS=${PREPROCESS:-1}
SPLIT_SIZE=${SPLIT_SIZE:-}
STAGING_VENV=${STAGING_VENV:-$(dirname "$BUNDLE")/.venv-airgap-staging}
HOST_ARCH=$(uname -m)
PY_MINOR=${PY_VERSION%.*}            # 3.14
PY_TAG=cp${PY_MINOR/./}              # cp314

# Pins the target can not build; see "Split out the packages without wheels".
PUREPY_SDISTS="langdetect rouge-score sqlitedict word2number axolotl-contribs-lgpl axolotl-contribs-mit"
NOWHEEL_RE='^(langdetect|rouge-score|sqlitedict|word2number|axolotl-contribs-lgpl|axolotl-contribs-mit|deepspeed)=='

log()  { printf '\n==> %s\n' "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }

unset UV_TORCH_BACKEND HF_HUB_CACHE
export HF_HOME=$BUNDLE/hf
export UV_PYTHON_DOWNLOADS=${UV_PYTHON_DOWNLOADS:-automatic}

step_prepare() {
  need git; need curl; need uv; need tar; need sha256sum
  case $TARGET_ARCH in x86_64|aarch64) ;; *) die "TARGET_ARCH must be x86_64 or aarch64";; esac
  UV_VERSION=${UV_VERSION:-$(uv --version | awk '{print $2}')}
  log "bundle=$BUNDLE target=$TARGET_ARCH uv=$UV_VERSION python=$PY_VERSION+$PBS_RELEASE torch=$TORCH_BACKEND kernels=$KERNELS gpu=${TARGET_GPU:-any}"
  mkdir -p "$BUNDLE"/{uv,python-mirror,wheelhouse,hf}
  [ "$(uv --version | awk '{print $2}')" = "$UV_VERSION" ] || die "uv on PATH is not $UV_VERSION; install it with: curl -LsSf https://astral.sh/uv/$UV_VERSION/install.sh | sh"
}

require_planner() {
  [ -f "$BUNDLE/axolotl/scripts/airgap/kernel_plan.py" ] \
    || die "AXOLOTL_REF=$AXOLOTL_REF has no scripts/airgap/kernel_plan.py; use a ref that contains it"
}

step_clone() {
  log "clone axolotl @ $AXOLOTL_REF"
  if [ ! -d "$BUNDLE/axolotl/.git" ]; then
    git clone https://github.com/axolotl-ai-cloud/axolotl.git "$BUNDLE/axolotl"
  fi
  git -C "$BUNDLE/axolotl" fetch --tags origin
  git -C "$BUNDLE/axolotl" checkout --quiet "$AXOLOTL_REF"
  git -C "$BUNDLE/axolotl" rev-parse HEAD
  require_planner
  CONFIG=${CONFIG:-$BUNDLE/axolotl/examples/llama-3/lora-1b.yml}
  [ -f "$CONFIG" ] || die "CONFIG not found: $CONFIG"
}

step_uv() {
  log "fetch uv $UV_VERSION for $TARGET_ARCH"
  local base="https://github.com/astral-sh/uv/releases/download/$UV_VERSION"
  local f="uv-$TARGET_ARCH-unknown-linux-gnu.tar.gz"
  (cd "$BUNDLE/uv" && curl -fLO "$base/$f" && curl -fLO "$base/$f.sha256" && sha256sum -c "$f.sha256")
}

step_python() {
  log "fetch python-build-standalone $PY_VERSION+$PBS_RELEASE for $TARGET_ARCH"
  local f="cpython-$PY_VERSION+$PBS_RELEASE-$TARGET_ARCH-unknown-linux-gnu-install_only_stripped.tar.gz"
  local url="https://releases.astral.sh/github/python-build-standalone/releases/download/$PBS_RELEASE/${f/+/%2B}"
  mkdir -p "$BUNDLE/python-mirror/$PBS_RELEASE"
  curl -fL -o "$BUNDLE/python-mirror/$PBS_RELEASE/$f" "$url"
  # The same interpreter for this host, used to build wheels below.
  uv python install "$PY_VERSION"
}

step_resolve() {
  log "resolve pins for $TARGET_ARCH"
  local extra=() e
  for e in ${EXTRAS//,/ }; do extra+=(--extra "$e"); done
  local inputs=(pyproject.toml)
  # written by the kernel_plan step, which then resolves again
  [ ! -s "$BUNDLE/kernel-deps.in" ] || inputs+=("$BUNDLE/kernel-deps.in")
  if [ -n "$CONSTRAINTS" ]; then
    [ -f "$CONSTRAINTS" ] || die "CONSTRAINTS not found: $CONSTRAINTS"
    extra+=(--constraint "$(cd "$(dirname "$CONSTRAINTS")" && pwd)/$(basename "$CONSTRAINTS")")
  fi
  (cd "$BUNDLE/axolotl" && uv pip compile "${inputs[@]}" "${extra[@]}" \
      --python-version "$PY_MINOR" \
      --python-platform "$TARGET_ARCH-manylinux_2_28" \
      --torch-backend "$TORCH_BACKEND" \
      --no-annotate --no-header \
      -o "$BUNDLE/requirements.target.txt")
  grep -v -E -i "$NOWHEEL_RE" "$BUNDLE/requirements.target.txt" > "$BUNDLE/requirements.binary.txt"
}

download_wheels() {
  local plat=() v
  for v in $(seq 28 -1 5); do plat+=(--platform "manylinux_2_${v}_$TARGET_ARCH"); done
  plat+=(--platform "manylinux2014_$TARGET_ARCH" --platform "manylinux2010_$TARGET_ARCH" --platform "manylinux1_$TARGET_ARCH")
  uvx pip download --no-deps --only-binary=:all: "${plat[@]}" \
    --python-version "$PY_MINOR" --implementation cp \
    --abi "$PY_TAG" --abi abi3 --abi none \
    --extra-index-url "https://download.pytorch.org/whl/$TORCH_BACKEND" \
    -r "$1" -d "$BUNDLE/wheelhouse"
}

step_wheels() {
  log "download binary wheels"
  download_wheels "$BUNDLE/requirements.binary.txt"

  log "build pure-python wheels"
  local pins
  pins=$(grep -E -i "^($(echo "$PUREPY_SDISTS" | tr ' ' '|'))==" "$BUNDLE/requirements.target.txt")
  # shellcheck disable=SC2086
  uvx --python "$PY_MINOR" pip wheel --no-deps -w "$BUNDLE/wheelhouse" $pins

  if grep -qi '^deepspeed==' "$BUNDLE/requirements.target.txt"; then
    if [ "$HOST_ARCH" = "$TARGET_ARCH" ]; then
      log "build deepspeed (DS_BUILD_OPS=0; ops JIT-compile on the target)"
      local dpin; dpin=$(grep -i '^deepspeed==' "$BUNDLE/requirements.target.txt")
      uv venv --clear --seed --python "$PY_MINOR" "$BUNDLE/../.ds-build"
      uv pip install --python "$BUNDLE/../.ds-build/bin/python" --torch-backend "$TORCH_BACKEND" setuptools wheel ninja "$(grep -i '^torch==' "$BUNDLE/requirements.target.txt" | sed 's/+.*//')"
      DS_BUILD_OPS=0 "$BUNDLE/../.ds-build/bin/python" -m pip wheel --no-deps --no-build-isolation -w "$BUNDLE/wheelhouse" "$dpin"
    else
      log "WARNING: host is $HOST_ARCH, target is $TARGET_ARCH. Build deepspeed on a $TARGET_ARCH machine and copy the wheel into $BUNDLE/wheelhouse"
    fi
  fi

  log "build axolotl wheel"
  (cd "$BUNDLE/axolotl" && uv build --wheel --python "$PY_MINOR" --out-dir "$BUNDLE/wheelhouse")

  log "check wheelhouse"
  local missing=0 name norm
  while read -r name; do
    norm=$(echo "$name" | tr 'A-Z.-' 'a-z__')
    ls "$BUNDLE/wheelhouse" | tr 'A-Z.-' 'a-z__' | grep -q "^${norm}-" || { echo "MISSING: $name"; missing=1; }
  done < <(grep '==' "$BUNDLE/requirements.target.txt" | cut -d= -f1 | sed 's/\[.*//')
  ls "$BUNDLE"/wheelhouse/axolotl-*.whl >/dev/null
  [ $missing = 0 ] || log "WARNING: wheels are missing (see above); the target install will fail until they are added"
}

step_staging_env() {
  log "staging environment at $STAGING_VENV"
  local whl; whl=$(ls "$BUNDLE"/wheelhouse/axolotl-*.whl | head -1)
  if [ "$HOST_ARCH" = "$TARGET_ARCH" ]; then
    uv venv --clear --python "$PY_MINOR" "$STAGING_VENV"
    uv pip sync --python "$STAGING_VENV/bin/python" --offline --no-index --no-build --find-links "$BUNDLE/wheelhouse" "$BUNDLE/requirements.target.txt"
    uv pip install --python "$STAGING_VENV/bin/python" --offline --no-index --no-build --no-deps "$whl"
  else
    uv venv --clear --python 3.12 "$STAGING_VENV"
    # the plan records these versions and the target checks them, so hold them at the pins
    planner_pins "$BUNDLE/requirements.target.txt" | grep -v -i '^torch==' > "$STAGING_VENV/.planner-constraints"
    uv pip install --python "$STAGING_VENV/bin/python" --torch-backend "$TORCH_BACKEND" \
      --constraint "$STAGING_VENV/.planner-constraints" "$whl"
  fi
  # written last: the pins this environment was completely built from
  planner_pins "$BUNDLE/requirements.target.txt" > "$STAGING_VENV/.planner-pins"
}

write_config() {
  grep -v '^dataset_prepared_path:' "$CONFIG" > "$BUNDLE/config.yaml"
  echo 'dataset_prepared_path: /opt/axolotl/bundle/prepared' >> "$BUNDLE/config.yaml"
}

run_kernel_plan() {
  local args=()
  [ -z "$TARGET_GPU" ] || args+=(--gpu "$TARGET_GPU")
  [ -z "$TARGET_WORLD_SIZE" ] || args+=(--world-size "$TARGET_WORLD_SIZE")
  [ "$KERNEL_PLAN_STRICT" != 1 ] || args+=(--strict)
  "$STAGING_VENV/bin/python" "$BUNDLE/axolotl/scripts/airgap/kernel_plan.py" plan \
    --config "$BUNDLE/config.yaml" --kernels "$KERNELS" --arch "$TARGET_ARCH" \
    --torch-backend "$TORCH_BACKEND" --python-version "$PY_MINOR" \
    --requirements "$BUNDLE/requirements.target.txt" ${args[@]+"${args[@]}"} \
    --out "$BUNDLE/kernels.plan.json" --deps-out "$BUNDLE/kernel-deps.in"
}

# The pins the planner reads its kernel tables and variant rules from.
planner_pins() {
  grep -E -i '^(torch|transformers|trl|kernels|huggingface[-_]hub|apache[-_]tvm[-_]ffi)==' "$1" | sort
}

# The kernel dependencies and pins a plan was made with.
kernel_plan_state() {
  cat "$BUNDLE/kernel-deps.in"
  sha256sum < "$BUNDLE/requirements.target.txt"
  [ -z "$CONSTRAINTS" ] || sha256sum < "$CONSTRAINTS"
}

step_kernel_plan() {
  log "plan Hub kernels ($KERNELS) for ${TARGET_GPU:-any GPU}"
  [ -f "$STAGING_VENV/.planner-pins" ] || die "run the staging_env step first"
  require_planner
  # plan from the config that ships, so its hash in the plan matches on the target
  write_config
  local before="$BUNDLE/requirements.before-kernels.txt" round settled
  # A kernel's Python dependencies change the pins, and the pins (torch, tvm-ffi,
  # the libraries holding the kernel tables) decide the plan. Repeat until a plan
  # is made from pins and a staging environment that already hold its dependencies.
  for round in 1 2 3 4; do
    run_kernel_plan
    # Written only once the wheels are in and the staging environment is in sync, so
    # a run that died part way is not mistaken for a finished one.
    local applied="$STAGING_VENV/.kernel-deps.applied"
    if [ -f "$applied" ] && [ "$(kernel_plan_state)" = "$(cat "$applied")" ]; then
      return 0
    fi
    settled=1
    log "resolve with the plan's kernel dependencies (round $round)"
    cat "$BUNDLE/kernel-deps.in"
    cp "$BUNDLE/requirements.target.txt" "$before"
    # also with no dependencies, so ones an earlier plan added leave the pins
    step_resolve
    cmp -s "$before" "$BUNDLE/requirements.target.txt" || settled=0
    rm -f "$before"
    if [ -s "$BUNDLE/kernel-deps.in" ] || [ "$settled" = 0 ]; then
      # every pin, not the difference: an earlier attempt may have stopped mid-download
      download_wheels "$BUNDLE/requirements.binary.txt"
    fi
    if ! cmp -s <(planner_pins "$BUNDLE/requirements.target.txt") "$STAGING_VENV/.planner-pins" 2>/dev/null; then
      log "planner inputs changed; rebuilding the staging environment"
      step_staging_env
      settled=0
    fi
    kernel_plan_state > "$STAGING_VENV/.kernel-deps.applied"
    [ "$settled" = 0 ] || return 0
  done
  die "the kernel plan and its Python dependencies did not settle after $round rounds"
}

step_hf_cache() {
  log "HF cache at $HF_HOME"
  local hf="$STAGING_VENV/bin/hf"
  [ -x "$hf" ] || die "run the staging_env step first"
  local model datasets
  model=$("$STAGING_VENV/bin/python" -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["base_model"])' "$CONFIG")
  datasets=$("$STAGING_VENV/bin/python" -c 'import sys,yaml; print("\n".join(d["path"] for d in yaml.safe_load(open(sys.argv[1]))["datasets"] if "/" in d["path"]))' "$CONFIG")
  "$hf" download "$model" --exclude 'original/*'
  local d; for d in $datasets; do "$hf" download "$d" --repo-type dataset; done

  [ -f "$BUNDLE/kernels.plan.json" ] || die "run the kernel_plan step first"
  write_config
  local repo ref commit include refs rows
  # a substitution, not a process substitution, so a truncated plan stops the step
  rows=$("$STAGING_VENV/bin/python" -c 'import hashlib, json, sys
plan = json.load(open(sys.argv[1]))
if plan["errors"]:
    sys.exit("kernels.plan.json holds required kernels that could not be planned; rerun the kernel_plan step")
if plan["config_sha256"] != hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest():
    sys.exit("kernels.plan.json was made for a different config; rerun the kernel_plan step")
for k in plan["kernels"]:
    print(k["repo_id"], k["ref"], k["commit"], k["include"], sep="\t")' "$BUNDLE/kernels.plan.json" "$BUNDLE/config.yaml")
  [ -z "$rows" ] || while IFS=$'\t' read -r repo ref commit include; do
    # the planned commit, not wherever the branch points by now
    "$hf" download "$repo" --repo-type kernel --revision "$commit" --include "$include"
    # offline, kernels maps a version or branch to a commit through refs/<ref>
    if [ "$ref" != "$commit" ]; then
      refs="$HF_HOME/hub/kernels--${repo//\//--}/refs"
      mkdir -p "$(dirname "$refs/$ref")"
      printf '%s' "$commit" > "$refs/$ref"
    fi
  done <<< "$rows"
  ls "$HF_HOME/hub"
}

step_preprocess() {
  log "write config.yaml"
  write_config
  [ "$PREPROCESS" = 1 ] || return 0
  log "preprocess on staging"
  (cd "$BUNDLE" && DO_NOT_TRACK=1 "$STAGING_VENV/bin/axolotl" preprocess config.yaml --dataset-prepared-path "$BUNDLE/prepared")
  ls "$BUNDLE/prepared"
}

step_manifest() {
  log "clean up and write manifest"
  git -C "$BUNDLE/axolotl" clean -fdXq
  rm -rf "$BUNDLE/hf/xet" "$BUNDLE/requirements.binary.txt"
  (cd "$BUNDLE" && {
    echo "created:        $(date -u +%FT%TZ)"
    echo "axolotl_commit: $(git -C axolotl rev-parse HEAD)"
    echo "uv:             uv $UV_VERSION"
    echo "python:         cpython-$PY_VERSION, python-build-standalone $PBS_RELEASE"
    echo "python_file:    $(ls "python-mirror/$PBS_RELEASE/")"
    echo "target_arch:    $TARGET_ARCH"
    echo "torch_backend:  $TORCH_BACKEND"
    echo "extras:         $EXTRAS"
    echo "kernels:        $KERNELS"
    # from the plan the kernels were downloaded for, not this run's environment
    "$STAGING_VENV/bin/python" -c 'import json, sys
t = json.load(open(sys.argv[1]))["target"]
print("target_gpu:     " + (t["compute_capability"] or "any"))
print("target_world:   " + str(t["world_size"] or "from config"))' kernels.plan.json
    echo "wheel_count:    $(find wheelhouse -name '*.whl' | wc -l)"
    echo "hf_refs:"
    find hf/hub -path '*/refs/*' -type f | sort | while read -r r; do
      repo=${r#hf/hub/}; repo=${repo%%/*}
      echo "  $repo ${r#*/refs/} $(cat "$r")"
    done
  } > MANIFEST.txt && cat MANIFEST.txt)

  log "checksums"
  (cd "$BUNDLE" \
    && find . -type l -printf '%p -> %l\n' | sort > SYMLINKS.txt \
    && { [ -z "$(find hf -xtype l)" ] || die "dangling symlinks under hf/"; } \
    && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
}

step_archive() {
  local out; out=$(dirname "$BUNDLE")
  local name; name=$(basename "$BUNDLE")
  log "archive $out/$name.tar"
  (cd "$out" && tar -cf "$name.tar" "$name" && sha256sum "$name.tar" > "$name.tar.sha256")
  if [ -n "$SPLIT_SIZE" ]; then
    (cd "$out" && split -b "$SPLIT_SIZE" -d -a 3 "$name.tar" "$name.tar.part-" && sha256sum "$name.tar.part-"* > PARTS.sha256)
  fi
  du -sh "$out/$name.tar"
}

ALL_STEPS="prepare clone uv python resolve wheels staging_env kernel_plan hf_cache preprocess manifest archive"
if [ $# -gt 0 ]; then
  STEPS="prepare clone $*"
else
  STEPS=$ALL_STEPS
fi
for s in $STEPS; do
  declare -F "step_$s" >/dev/null || die "unknown step '$s'. Steps: $ALL_STEPS"
done
for s in $STEPS; do "step_$s"; done
log "done: $BUNDLE"
