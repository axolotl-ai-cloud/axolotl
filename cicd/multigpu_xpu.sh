#!/bin/bash
# Multi-GPU tests on two Intel GPUs (XPU): tests/e2e/multigpu as in cicd/multigpu.sh, minus tests marked
# skip_xpu, nvfp4 or slow.
# Run from the repository root in an environment from cicd/setup_xpu_env.sh.
set -euo pipefail

# two cards: the first two the runner exposes
IFS=, read -r first second _ <<< "${ZE_AFFINITY_MASK:-0,1}"
export ZE_AFFINITY_MASK="${first},${second}"
# oneCCL loads its plugins (libccl_legacy.so) by name from the venv's lib/; without it every rank dies with SIGFPE
VENV_LIB="$(python -c 'import sys; print(sys.prefix)')/lib"
export LD_LIBRARY_PATH="${VENV_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# oneCCL collectives segfault with expandable segments, and the axolotl CLI turns them on unless both are set
export PYTORCH_ALLOC_CONF=expandable_segments:False PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False

python - <<'XPU_ENV'
import os

import torch

assert torch.xpu.is_available() and not torch.cuda.is_available(), "the XPU lane needs Intel GPUs and no CUDA"
expected = os.environ.get("PYTORCH_VERSION")
assert not expected or expected in torch.__version__, torch.__version__
assert torch.xpu.device_count() == 2, f"the multi-GPU XPU lane needs two visible GPUs, got {torch.xpu.device_count()}"
print(f"torch {torch.__version__}: 2 x {torch.xpu.get_device_name(0)} (ZE_AFFINITY_MASK={os.environ['ZE_AFFINITY_MASK']})", flush=True)
XPU_ENV

python -c "from kernels import get_kernel; get_kernel(\"kernels-community/flash-attn2\", version=3, trust_remote_code=True)"

status=0
run() {
  local rc=0
  pytest -v --durations=10 --maxfail=10 --timeout=1800 --timeout-method=thread "$@" || rc=$?
  # exit 5: every selected test in the block is marked skip_xpu
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 5 ]; then
    status=$rc
  fi
}

# one test at a time: both GPUs belong to each multi-rank test (24 GB cards)
run -m "not slow and not nvfp4 and not gpu_blackwell and not skip_xpu" \
  --ignore=tests/e2e/multigpu/solo/ \
  --ignore=tests/e2e/multigpu/patched/ \
  tests/e2e/multigpu/

run -m "not slow and not nvfp4 and not skip_xpu" tests/e2e/multigpu/solo/

run -m "not slow and not skip_xpu" tests/e2e/multigpu/patched/

exit "$status"
