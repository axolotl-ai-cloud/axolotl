#!/bin/bash
# Sourced by cicd/cicd_xpu.sh and cicd/multigpu_xpu.sh: load one known-good XPU build of the flash-attn2 hub kernel.
# v4 builds after this one are compiled without Battlemage G31 (Arc Pro B70) and fail on every call there; bump
# FLASH_ATTN2_REVISION deliberately. LOCAL_KERNELS also skips the hub's per-load publisher check, which anonymous
# runners hit the rate limit on.
FLASH_ATTN2_REVISION="${FLASH_ATTN2_REVISION:-1e07f0fc3cb7d04eac2317e3c515b2c73504dcee}"
FLASH_ATTN2_DIR="$(python - "$FLASH_ATTN2_REVISION" <<'PIN'
import sys

from huggingface_hub import snapshot_download

print(
    snapshot_download(
        "kernels-community/flash-attn2",
        repo_type="kernel",
        revision=sys.argv[1],
        allow_patterns=["build/torch*-xpu*/*"],
    )
)
PIN
)"
export LOCAL_KERNELS="kernels-community/flash-attn2=${FLASH_ATTN2_DIR}${LOCAL_KERNELS:+:${LOCAL_KERNELS}}"
echo "flash-attn2 pinned to ${FLASH_ATTN2_REVISION}" >&2
