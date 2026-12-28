#!/usr/bin/env bash
# prepare_wheelhouse.sh — verify / populate the offline axolotl-npu wheelhouse
# from the repository manifest (requirements/wheelhouse-manifest.txt).
#
# Usage:
#   scripts/prepare_wheelhouse.sh --wheelhouse DIR [--manifest FILE]
#                                 [--verify-only] [--python PYTHON]
#   scripts/prepare_wheelhouse.sh --help
#
# Modes:
#   --verify-only  Offline verification only (never uses the network): every
#                  manifest artifact must exist with the exact sha256, and the
#                  wheelhouse must not contain unlisted wheel/archive files
#                  (recursive check, including hidden files and subdirectories).
#   default        Verify existing files first (tampered hashes always fail),
#                  then download missing public artifacts (pypi-mirror /
#                  pytorch-cpu) for the local Linux aarch64 CPython 3.12 host.
#                  Non-public Ascend release wheels (torch_npu, triton_ascend)
#                  fail fast with the required filename, sha256, and
#                  acquisition instructions.
#                  Alias entries in the manifest share a sha256 under different
#                  filenames (for example Jinja2/jinja2, alternate platform tag
#                  orderings, or manually repaired py2.py3 filenames). A pip
#                  download whose filename differs is accepted when its sha256
#                  matches and is renamed/copied to the manifest filename
#                  (logged); missing aliases are also filled by copying an
#                  already-verified same-sha artifact in the wheelhouse.
#
# Manifest format (one artifact per line):
#   <sha256>  <filename>  <source-category>  <notes>
# Source categories (only these three are accepted):
#   pypi-mirror      public PyPI/mirror wheel or source archive (downloadable)
#   pytorch-cpu      PyTorch CPU official index (downloadable)
#   ascend-release   Ascend release wheel (manual placement only; fail-fast)
#
# SHA256SUMS inside the wheelhouse is optional legacy metadata; the repository
# manifest is the authoritative source of truth.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_MANIFEST="$PKG_DIR/requirements/wheelhouse-manifest.txt"

WHEELHOUSE=""
MANIFEST="$DEFAULT_MANIFEST"
VERIFY_ONLY=0
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
    cat <<'EOF'
Usage: prepare_wheelhouse.sh --wheelhouse DIR [options]

Options:
  --wheelhouse DIR   Wheelhouse directory to verify / populate (required).
  --manifest FILE    Artifact manifest (default:
                     packages/axolotl-npu/requirements/wheelhouse-manifest.txt).
  --verify-only      Offline verification only; never download anything.
  --python PYTHON    Python interpreter used for `pip download` (default:
                     python3; must be CPython 3.12 on Linux aarch64 when
                     downloading missing public artifacts).
  -h, --help         Show this help and exit.

Behavior:
  - Verifies every manifest artifact exists and its sha256 matches.
  - Recursively fails on any unlisted wheel/archive file in the wheelhouse
    (including hidden files and files in subdirectories).
  - Removes stale `.prepare_wheelhouse.*` staging paths left by an interrupted
    earlier run, and fails if any remains.
  - Fails immediately on a hash mismatch (no automatic overwrite).
  - Manifest source categories are limited to pypi-mirror, pytorch-cpu, and
    ascend-release; any unknown category fails validation.
  - In default mode, downloads missing pypi-mirror / pytorch-cpu artifacts
    with `pip download --no-deps` into DIR. If pip produces a different
    filename with the exact expected sha256 (manifest alias or manually
    repaired name), the file is renamed/copied to the manifest filename and
    the action is logged. Missing aliases are also copied from an existing
    verified same-sha artifact.
  - Missing non-public artifacts (source category ascend-release, e.g.
    torch_npu and triton_ascend) always fail fast with filename, sha256, and
    manual acquisition instructions.
EOF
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
        --wheelhouse=*)
            WHEELHOUSE="${1#*=}"
            shift
            ;;
        --manifest)
            [[ $# -ge 2 ]] || fail "--manifest requires a file"
            MANIFEST="$2"
            shift 2
            ;;
        --manifest=*)
            MANIFEST="${1#*=}"
            shift
            ;;
        --python)
            [[ $# -ge 2 ]] || fail "--python requires a command or path"
            PYTHON_BIN="$2"
            shift 2
            ;;
        --python=*)
            PYTHON_BIN="${1#*=}"
            shift
            ;;
        --verify-only|--offline)
            VERIFY_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            [[ $# -eq 0 ]] || fail "unexpected positional arguments: $*"
            break
            ;;
        -*)
            fail "unknown argument: $1"
            ;;
        *)
            if [[ -z "$WHEELHOUSE" ]]; then
                WHEELHOUSE="$1"
                shift
            else
                fail "unexpected argument: $1"
            fi
            ;;
    esac
done

[[ -n "$WHEELHOUSE" ]] || fail "--wheelhouse DIR is required"
[[ -d "$WHEELHOUSE" ]] || fail "wheelhouse directory does not exist: $WHEELHOUSE"
WHEELHOUSE="$(cd "$WHEELHOUSE" && pwd)"
[[ -f "$MANIFEST" ]] || fail "manifest file does not exist: $MANIFEST"
MANIFEST="$(cd "$(dirname "$MANIFEST")" && pwd)/$(basename "$MANIFEST")"

# ---------------------------------------------------------------------------
# Remove staging paths left behind by an interrupted earlier run
# ---------------------------------------------------------------------------
cleanup_stale_staging() {
    local path
    local -a stale=()
    while IFS= read -r -d '' path; do
        stale+=("$path")
    done < <(find "$WHEELHOUSE" -mindepth 1 -maxdepth 1 -name '.prepare_wheelhouse.*' -print0)

    if (( ${#stale[@]} == 0 )); then
        return 0
    fi

    echo "[prepare] removing stale staging path(s) from an interrupted earlier run:" >&2
    for path in "${stale[@]}"; do
        printf '  %s\n' "$path" >&2
        rm -rf -- "$path" || fail "could not remove stale staging path: $path"
    done

    while IFS= read -r -d '' path; do
        fail "stale staging path still present after cleanup: $path"
    done < <(find "$WHEELHOUSE" -mindepth 1 -maxdepth 1 -name '.prepare_wheelhouse.*' -print0)
}

cleanup_stale_staging

# ---------------------------------------------------------------------------
# Parse and validate the manifest
# ---------------------------------------------------------------------------
declare -A EXPECTED_HASH=()
declare -A EXPECTED_SOURCE=()
declare -A EXPECTED_NOTES=()
ORDER=()

while IFS= read -r raw || [[ -n "$raw" ]]; do
    line="${raw%$'\r'}"
    # Skip blank lines and comments.
    if [[ -z "${line//[[:space:]]/}" ]]; then
        continue
    fi
    if [[ "$line" =~ ^[[:space:]]*# ]]; then
        continue
    fi
    read -r sha filename category notes <<< "$line" || true
    if [[ -z "${sha:-}" || -z "${filename:-}" || -z "${category:-}" ]]; then
        fail "malformed manifest line: $raw"
    fi
    if [[ ! "$sha" =~ ^[0-9a-f]{64}$ ]]; then
        fail "invalid sha256 in manifest line: $raw"
    fi
    if [[ "$filename" == */* || "$filename" == .* ]]; then
        fail "invalid filename in manifest: $filename"
    fi
    case "$category" in
        pypi-mirror|pytorch-cpu|ascend-release)
            ;;
        *)
            fail "invalid manifest source category '$category' for $filename (allowed: pypi-mirror, pytorch-cpu, ascend-release)"
            ;;
    esac
    if [[ -n "${EXPECTED_HASH[$filename]+x}" ]]; then
        fail "duplicate manifest entry: $filename"
    fi
    EXPECTED_HASH["$filename"]="$sha"
    EXPECTED_SOURCE["$filename"]="$category"
    EXPECTED_NOTES["$filename"]="${notes:-}"
    ORDER+=("$filename")
done < "$MANIFEST"

(( ${#ORDER[@]} > 0 )) || fail "manifest has no artifact entries: $MANIFEST"
echo "[manifest] loaded $((${#ORDER[@]})) artifact entries from $MANIFEST"

# ---------------------------------------------------------------------------
# Reject unlisted wheel/archive files anywhere under the wheelhouse
# ---------------------------------------------------------------------------
check_unlisted_archives() {
    local path rel
    local -a unlisted=()
    while IFS= read -r -d '' path; do
        rel="${path#"$WHEELHOUSE"/}"
        case "$rel" in
            *.whl|*.tar.gz|*.tgz|*.zip|*.tar.bz2|*.tar.xz)
                if [[ -z "${EXPECTED_HASH[$rel]+x}" ]]; then
                    unlisted+=("$rel")
                fi
                ;;
        esac
    done < <(find "$WHEELHOUSE" \( -type f -o -type l \) -print0 | sort -z)

    if (( ${#unlisted[@]} > 0 )); then
        echo "ERROR: wheelhouse contains unlisted wheel/archive file(s) not in manifest (recursive check):" >&2
        printf '  %s\n' "${unlisted[@]}" >&2
        echo "Manifest: $MANIFEST" >&2
        exit 1
    fi
}

check_unlisted_archives

# ---------------------------------------------------------------------------
# Verify existing artifacts: presence + sha256
# ---------------------------------------------------------------------------
declare -A ACTUAL_HASH=()
MISSING=()
EXISTING=()
MISMATCH=()

verify_existing_artifacts() {
    local filename line hash name expected actual item
    MISSING=()
    EXISTING=()
    MISMATCH=()
    ACTUAL_HASH=()

    for filename in "${ORDER[@]}"; do
        if [[ -f "$WHEELHOUSE/$filename" ]]; then
            EXISTING+=("$filename")
        else
            MISSING+=("$filename")
        fi
    done

    if (( ${#EXISTING[@]} > 0 )); then
        while IFS= read -r line; do
            [[ -n "$line" ]] || continue
            # GNU sha256sum prints: <64 hex chars><two spaces><filename>
            hash="${line:0:64}"
            name="${line:66}"
            ACTUAL_HASH["$name"]="$hash"
        done < <(cd "$WHEELHOUSE" && sha256sum -- "${EXISTING[@]}")
    fi

    for filename in "${EXISTING[@]}"; do
        actual="${ACTUAL_HASH[$filename]:-}"
        expected="${EXPECTED_HASH[$filename]}"
        if [[ -z "$actual" ]]; then
            echo "ERROR: failed to compute sha256 for $WHEELHOUSE/$filename" >&2
            exit 1
        fi
        if [[ "$actual" != "$expected" ]]; then
            MISMATCH+=("$filename|$expected|$actual")
        fi
    done

    if (( ${#MISMATCH[@]} > 0 )); then
        echo "ERROR: sha256 mismatch (tampered or wrong file) for ${#MISMATCH[@]} artifact(s):" >&2
        for item in "${MISMATCH[@]}"; do
            IFS='|' read -r filename expected actual <<< "$item"
            printf '  %s\n    expected: %s\n    actual:   %s\n' "$filename" "$expected" "$actual" >&2
        done
        exit 1
    fi
}

print_artifact_details() {
    local filename="$1"
    echo "  file:    $filename"
    echo "  sha256:  ${EXPECTED_HASH[$filename]}"
    echo "  source:  ${EXPECTED_SOURCE[$filename]}"
    if [[ -n "${EXPECTED_NOTES[$filename]:-}" ]]; then
        echo "  notes:   ${EXPECTED_NOTES[$filename]}"
    fi
}

is_public_source() {
    case "$1" in
        pypi-mirror|pytorch-cpu) return 0 ;;
        *) return 1 ;;
    esac
}

script_requirement_for_filename() {
    local filename="$1"
    local stem
    local -a parts=()
    case "$filename" in
        *.whl)
            stem="${filename%.whl}"
            IFS='-' read -r -a parts <<< "$stem"
            if (( ${#parts[@]} < 5 )); then
                return 1
            fi
            printf '%s==%s\n' "${parts[0]}" "${parts[1]}"
            ;;
        *.tar.gz)
            stem="${filename%.tar.gz}"
            if [[ "$stem" =~ ^(.+)-([^-]+)$ ]]; then
                printf '%s==%s\n' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
            else
                return 1
            fi
            ;;
        *.zip)
            stem="${filename%.zip}"
            if [[ "$stem" =~ ^(.+)-([^-]+)$ ]]; then
                printf '%s==%s\n' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
            else
                return 1
            fi
            ;;
        *)
            return 1
            ;;
    esac
}

print_manual_download_steps() {
    local filename="$1"
    local req="$2"
    local category="$3"
    echo "Manual acquisition steps for $filename:" >&2
    echo "  sha256: ${EXPECTED_HASH[$filename]}" >&2
    if [[ "$category" == "pytorch-cpu" ]]; then
        echo "  1) On a networked Linux aarch64 CPython 3.12 host:" >&2
        echo "       $PYTHON_BIN -m pip download --no-deps --dest <dir> --only-binary=:all: \\" >&2
        echo "         --index-url https://download.pytorch.org/whl/cpu '$req'" >&2
    elif [[ "$filename" == *.whl ]]; then
        echo "  1) On a networked Linux aarch64 CPython 3.12 host:" >&2
        echo "       $PYTHON_BIN -m pip download --no-deps --dest <dir> --only-binary=:all: '$req'" >&2
    else
        echo "  1) On a networked Linux aarch64 CPython 3.12 host:" >&2
        echo "       $PYTHON_BIN -m pip download --no-deps --dest <dir> --no-binary=:all: '$req'" >&2
    fi
    echo "  2) Verify the downloaded file sha256 equals ${EXPECTED_HASH[$filename]}." >&2
    echo "     (Alias/manual-fix filenames with the same sha256 are accepted; another build/tag is not.)" >&2
    echo "  3) Copy the exact file to $WHEELHOUSE/$filename and re-run --verify-only." >&2
}

copy_same_sha_artifact() {
    local src="$1"
    local filename="$2"
    local expected actual
    expected="${EXPECTED_HASH[$filename]}"
    echo "[alias] copying existing same-sha artifact '$src' -> '$filename' (manifest filename/alias)"
    cp -- "$WHEELHOUSE/$src" "$WHEELHOUSE/$filename"
    actual="$(sha256sum -- "$WHEELHOUSE/$filename" | cut -d' ' -f1)"
    if [[ "$actual" != "$expected" ]]; then
        rm -f -- "$WHEELHOUSE/$filename"
        fail "copied alias $filename sha256 mismatch (expected $expected, got $actual)"
    fi
}

verify_existing_artifacts

if (( ${#MISSING[@]} == 0 )); then
    echo "[manifest] OK: verified ${#ORDER[@]} artifacts in $WHEELHOUSE (all present, sha256 match, no unlisted wheel/archive files)"
    exit 0
fi

# ---------------------------------------------------------------------------
# Classify missing artifacts and fail fast for non-public ones
# ---------------------------------------------------------------------------
NONPUBLIC_MISSING=()
PUBLIC_MISSING=()
for filename in "${MISSING[@]}"; do
    if is_public_source "${EXPECTED_SOURCE[$filename]}"; then
        PUBLIC_MISSING+=("$filename")
    else
        NONPUBLIC_MISSING+=("$filename")
    fi
done

if (( ${#NONPUBLIC_MISSING[@]} > 0 )); then
    echo "ERROR: required non-public artifact(s) missing from wheelhouse (fail-fast):" >&2
    for filename in "${NONPUBLIC_MISSING[@]}"; do
        echo "  - $filename" >&2
        print_artifact_details "$filename" >&2
        echo "    action:  place the exact file (matching sha256) in $WHEELHOUSE; this artifact is not fetched automatically." >&2
    done
    exit 1
fi

# ---------------------------------------------------------------------------
# Offline verification of a complete wheelhouse ends here with failure
# ---------------------------------------------------------------------------
if [[ "$VERIFY_ONLY" -eq 1 ]]; then
    echo "ERROR: wheelhouse is incomplete (offline --verify-only); ${#PUBLIC_MISSING[@]} artifact(s) missing:" >&2
    for filename in "${PUBLIC_MISSING[@]}"; do
        echo "  - $filename" >&2
        print_artifact_details "$filename" >&2
        req="$(script_requirement_for_filename "$filename")" || req="<unparsed>"
        echo "    fix:    run prepare_wheelhouse.sh without --verify-only on a networked Linux aarch64 CPython 3.12 host, or download '$req' manually and place the exact file here." >&2
    done
    exit 1
fi

# ---------------------------------------------------------------------------
# Resolve missing public aliases from already-verified same-sha artifacts
# ---------------------------------------------------------------------------
declare -A EXISTING_SHA_FILE=()
for filename in "${EXISTING[@]}"; do
    EXISTING_SHA_FILE["${EXPECTED_HASH[$filename]}"]="$filename"
done

TO_FETCH=()
for filename in "${PUBLIC_MISSING[@]}"; do
    expected="${EXPECTED_HASH[$filename]}"
    src="${EXISTING_SHA_FILE[$expected]:-}"
    if [[ -n "$src" ]]; then
        copy_same_sha_artifact "$src" "$filename"
        EXISTING_SHA_FILE["$expected"]="$filename"
    else
        TO_FETCH+=("$filename")
    fi
done

if (( ${#TO_FETCH[@]} == 0 )); then
    check_unlisted_archives
    verify_existing_artifacts
    echo "[manifest] OK: verified ${#ORDER[@]} artifacts in $WHEELHOUSE (all present, sha256 match, no unlisted wheel/archive files)"
    exit 0
fi

# ---------------------------------------------------------------------------
# Populate remaining missing public artifacts (network mode)
# ---------------------------------------------------------------------------
command -v "$PYTHON_BIN" >/dev/null 2>&1 || [[ -x "$PYTHON_BIN" ]] \
    || fail "python interpreter not found: $PYTHON_BIN"

PY_MM="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [[ "$PY_MM" != "3.12" ]]; then
    fail "downloading missing public artifacts requires CPython 3.12 (got $PY_MM via $PYTHON_BIN); use --python or run --verify-only"
fi
MACHINE="$(uname -m)"
if [[ "$MACHINE" != "aarch64" ]]; then
    fail "downloading missing public artifacts requires Linux aarch64 (got $MACHINE); run --verify-only on non-aarch64 hosts"
fi
if ! "$PYTHON_BIN" -m pip --version >/dev/null 2>&1; then
    fail "pip is not available for $PYTHON_BIN"
fi

STAGE_DIR="$(mktemp -d "$WHEELHOUSE/.prepare_wheelhouse.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT

DOWNLOAD_INDEX=0

download_public_artifact() {
    local filename="$1"
    local category="${EXPECTED_SOURCE[$filename]}"
    local expected="${EXPECTED_HASH[$filename]}"
    local req dl_dir actual exact candidate f fhash
    local -a extra_flags=()
    local -a index_flags=()
    local -a matched=()

    req="$(script_requirement_for_filename "$filename")" \
        || fail "cannot derive a package requirement from filename: $filename"

    dl_dir="$STAGE_DIR/dl_${DOWNLOAD_INDEX}"
    DOWNLOAD_INDEX=$((DOWNLOAD_INDEX + 1))
    mkdir -p "$dl_dir"

    case "$filename" in
        *.whl)
            extra_flags+=(--only-binary=:all:)
            ;;
        *.tar.gz|*.zip)
            extra_flags+=(--no-binary=:all:)
            # Avoid pip's isolated build-dependency install when the host
            # interpreter already has setuptools; sdist metadata preparation
            # otherwise tries to reach the index for build requirements.
            if "$PYTHON_BIN" -c 'import setuptools' >/dev/null 2>&1; then
                extra_flags+=(--no-build-isolation)
            fi
            ;;
    esac
    if [[ "$category" == "pytorch-cpu" ]]; then
        index_flags+=(--index-url "https://download.pytorch.org/whl/cpu")
    fi

    echo "[download] missing public artifact: $filename ($req)"
    if ! "$PYTHON_BIN" -m pip download \
        --no-deps --no-cache-dir --disable-pip-version-check \
        --dest "$dl_dir" "${index_flags[@]}" "${extra_flags[@]}" "$req"; then
        print_manual_download_steps "$filename" "$req" "$category"
        fail "failed to download $filename"
    fi

    exact="$dl_dir/$filename"
    if [[ -f "$exact" ]]; then
        actual="$(sha256sum -- "$exact" | cut -d' ' -f1)"
        if [[ "$actual" != "$expected" ]]; then
            echo "ERROR: downloaded $filename has a sha256 mismatch:" >&2
            echo "  expected: $expected" >&2
            echo "  actual:   $actual" >&2
            print_manual_download_steps "$filename" "$req" "$category"
            exit 1
        fi
        candidate="$exact"
    else
        # Accept a different filename (case/alias/platform-tag/manual repair)
        # only when the downloaded content matches the expected sha256 exactly.
        while IFS= read -r -d '' f; do
            fhash="$(sha256sum -- "$f" | cut -d' ' -f1)"
            if [[ "$fhash" == "$expected" ]]; then
                matched+=("$f")
            fi
        done < <(find "$dl_dir" -type f -print0 | sort -z)

        if (( ${#matched[@]} == 0 )); then
            echo "ERROR: pip download produced neither '$filename' nor any downloaded file with the expected sha256:" >&2
            echo "  expected sha256: $expected" >&2
            echo "Downloaded files:" >&2
            find "$dl_dir" -type f -printf '  %f\n' >&2 || true
            print_manual_download_steps "$filename" "$req" "$category"
            exit 1
        fi
        candidate="${matched[0]}"
        echo "[download] note: pip produced '$(basename "$candidate")' with matching sha256; renaming/copying to manifest filename '$filename'"
    fi

    mv -- "$candidate" "$WHEELHOUSE/$filename"
    echo "[download] OK: $filename (sha256 verified)"
}

for filename in "${TO_FETCH[@]}"; do
    expected="${EXPECTED_HASH[$filename]}"
    src="${EXISTING_SHA_FILE[$expected]:-}"
    if [[ -n "$src" ]]; then
        copy_same_sha_artifact "$src" "$filename"
        EXISTING_SHA_FILE["$expected"]="$filename"
    else
        download_public_artifact "$filename"
        EXISTING_SHA_FILE["$expected"]="$filename"
    fi
done

rm -rf -- "$STAGE_DIR"
STAGE_DIR=""
trap - EXIT

# ---------------------------------------------------------------------------
# Final verification after populating missing public artifacts
# ---------------------------------------------------------------------------
check_unlisted_archives
verify_existing_artifacts

if (( ${#MISSING[@]} > 0 )); then
    echo "ERROR: artifact(s) still missing after download:" >&2
    printf '  %s\n' "${MISSING[@]}" >&2
    exit 1
fi

echo "[manifest] OK: verified ${#ORDER[@]} artifacts in $WHEELHOUSE (all present, sha256 match, no unlisted wheel/archive files)"
