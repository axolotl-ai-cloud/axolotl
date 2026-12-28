# axolotl-npu

Standalone Ascend NPU plugin for Axolotl. It is discovered through the
`axolotl.plugins` entry point (`axolotl_npu.plugin:NpuPlugin`) and keeps
NPU-specific behavior in the plugin package except for the minimal
validated-device `sdpa` allowance in upstream `check_npu_config`; its unit
tests live under `tests/integrations/axolotl_npu/` and the upstream validation
tests under `tests/utils/schemas/validation/`.

Validation status and the tested environment are recorded in
[`VALIDATION.md`](VALIDATION.md). Wheelhouse details and key wheel hashes are
in [`requirements/WHEELS.md`](requirements/WHEELS.md). The shared documentation
entry is [`docs/npu.qmd`](../../docs/npu.qmd) (linked from the installation
guide and support matrix); the plugin README and `VALIDATION.md` remain the
detailed source of truth. The CPU-only unit-test workflows are
[`.github/workflows/npu-plugin.yml`](../../.github/workflows/npu-plugin.yml),
which runs the plugin CPU unit tests, and
[`.github/workflows/testmon-cpu.yml`](../../.github/workflows/testmon-cpu.yml),
which does not install the plugin (plugin tests skip via
`tests/integrations/axolotl_npu/conftest.py`); neither runs NPU end-to-end
tests.

## Scope

- Validated device: exactly `Ascend910B3` (Atlas A2 / 910B3), all visible
  devices checked. A3, A5, B1/B2, and unknown device names are unvalidated: the
  plugin logs a warning and stays inactive by default (original execution path
  preserved); set `AXOLOTL_NPU_ENABLE_UNVALIDATED=1` to try an unvalidated
  device anyway.
- Validated checkpoints and flows (only the listed flows per checkpoint are
  validated; unlisted model x feature combinations are not validated):

  | Checkpoint | Validated flows |
  |---|---|
  | `Qwen2.5-0.5B` | preprocess; LoRA SFT (`python`/`accelerate`); LoRA DPO (+`lora_embedding_kernel`; train-only, no lm_head tying/merge); 2-card DDP; checkpoint save; CPU-side LoRA merge (safetensors and single-file `.bin` base); official inference (base/merged/LoRA, including strict-mode base inference); greedy/finite-logits diagnostics |
  | `tiny-qwen2-129m` | LoRA SFT; checkpoint resume; `eager` attention; negative FSDP rejection |
  | `SmolLM2-135M` | LoRA SFT |
  | `Llama-2-7b-hf` | preprocess; 10-step LoRA SFT |
  | `Llama-3.2-1B-Instruct` | preprocess; LoRA SFT; CPU-side LoRA merge; official inference (base/merged smoke); finite-logits diagnostic |
  | `Llama-3.1-8B-Instruct` | preprocess; 10-step LoRA SFT |

  `examples/npu/` provides configs for the validated flows, including Llama
  LoRA SFT and Llama-3.2-1B inference configs. Other checkpoints (including
  `Llama-3.2-11B-Vision-Instruct`) are not claimed; an unvalidated model family
  logs a warning from the config gate. The `meta-llama/*` checkpoints (for
  example `meta-llama/Llama-3.1-8B-Instruct`) are gated on Hugging Face: accept
  the model license and authenticate (for example `hf auth login` or `HF_TOKEN`)
  before using the public IDs; use local checkpoint paths on offline hosts.
- Validated feature scope (on at least one checkpoint; see the matrix above):
  `eager` / `sdpa` attention, `bf16` with `tf32: false`, LoRA SFT
  (including padded batches, activation checkpointing; `lora_embedding_kernel`
  with `peft_ensure_weight_tying: true` is the SFT/merge path for tied
  embeddings, while the DPO example trains embedding LoRA without tying and is
  not a merge path), LoRA DPO, 2-card DDP
  over HCCL, checkpoint save/resume, `axolotl preprocess`,
  `--launcher accelerate`, CPU-side `axolotl merge-lora` (embedding LoRA +
  adapter validation + merge parity diagnostic; safetensors or single-file
  `.bin` base), and official `axolotl inference` (base/merged/LoRA smoke).
- Hard-rejected by the plugin config gate when enabled/supplied: FSDP/FSDP2,
  tensor/expert/context/sequence parallelism, `dp_shard_size > 1`,
  `dp_replicate_size > 1`, DeepSpeed, quantization, sample packing, activation
  offloading (`activation_checkpointing.offload.*` and legacy offload keys such
  as `activation_offloading`, `gradient_checkpointing: offload`/`offload_disk`,
  `gradient_checkpointing_kwargs.offload`, `selective_checkpointing.offload`),
  `layer_offloading`, CUDA-only LoRA kernels/profilers, `torch.compile`, full
  fine-tune training (non-LoRA `adapter`, including configs carrying
  `inference: true`/`strict: true`), IPO/KTO and other non-DPO RL objectives,
  and the other fields listed in the config gate (`src/axolotl_npu/config.py`).
- When the plugin is active, the config gate runs for every CLI command on the
  NPU host, including CPU-side `axolotl preprocess` and `axolotl merge-lora`;
  out-of-scope configurations are rejected unless the plugin is disabled with
  `AXOLOTL_NPU_DISABLE=1`.
- Not validated / not claimed: 8-card DDP, CUDA/GPU regression, mixed
  CUDA+NPU hosts, other model architectures, `Llama-3.2-11B-Vision-Instruct`,
  and strict merge-logit parity for `Qwen2.5-0.5B` (the local merge-parity
  diagnostic fails for Qwen2.5-0.5B at its default thresholds mean 0.05 / max
  0.5 and passes only with calibrated thresholds 0.2 / 2.0, while
  `Llama-3.2-1B-Instruct` passes the default thresholds; the thresholds are
  defaults of the local diagnostic script, not an upstream acceptance gate).
  Precision uses local NPU smoke / merge-parity checks only (no GPU comparison
  is required or claimed); lightweight local performance smoke measurements are
  recorded in `VALIDATION.md` (tokens/s = processed tokens divided by wall time
  on one Ascend 910B3 card; no formal benchmark or GPU comparison).
- CUDA keeps priority: when `torch.cuda.is_available()` is true the plugin is
  inactive without probing `torch_npu`; a `torch.cuda` probe exception logs a
  warning and treats the host as non-NPU (plugin inactive, original path
  preserved). Otherwise the plugin is active only when `torch.npu.is_available()`
  is true and every visible device name is validated (`Ascend910B3`); other
  device names log a warning and stay inactive unless
  `AXOLOTL_NPU_ENABLE_UNVALIDATED=1` is set. Probe failures are fatal when
  Ascend NPU hardware is present (`/dev/davinci*` or explicit
  `ASCEND_RT_VISIBLE_DEVICES`); without NPU hardware a missing or broken
  `torch_npu` stays inactive with a warning.

## Install

### Standard uv install (recommended)

Python 3.12 and CANN 9.2.0 are required (validated on Linux aarch64). From the
repository root:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/cann

# First prepare the two non-PyPI Ascend wheels (torch_npu 2.14.0 and
# triton-ascend 3.2.1; filenames and sha256 values in requirements/WHEELS.md)
uv pip install --index-strategy unsafe-best-match --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  torch==2.14.0+cpu triton==3.5.0 pybind11==2.13.6
uv pip install --no-deps ./torch_npu-2.14.0-cp312-cp312-manylinux_2_28_aarch64.whl
uv pip install --no-deps ./triton_ascend-3.2.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl

uv build --wheel --out-dir dist .
uv build --wheel --out-dir dist packages/axolotl-npu
uv pip install --index-strategy unsafe-best-match --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  -c packages/axolotl-npu/requirements/constraints-npu.txt dist/axolotl-*.whl dist/axolotl_npu-*.whl

# Optional: local CPU unit-test tooling
uv pip install --index-strategy unsafe-best-match --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  -c packages/axolotl-npu/requirements/constraints-npu.txt \
  -r packages/axolotl-npu/requirements/requirements-test.txt
```

Normal dependencies resolve from PyPI (or a mirror; replace the
`--extra-index-url` value with your mirror when needed). `torch_npu` and
`triton-ascend` are not published on PyPI: download the two Ascend release
wheels from the Ascend release pages (`torch_npu` 2.14.0 from
<https://gitcode.com/ascend/pytorch/tags> matching CANN 9.2.0 and
`triton-ascend` 3.2.1 from <https://gitcode.com/Ascend/triton-ascend/tags>;
exact filenames and sha256 values are in
[`requirements/WHEELS.md`](requirements/WHEELS.md)) and install them with
`--no-deps`. Install `triton-ascend` with `--no-deps` after `triton==3.5.0`
so the overlay is in place before the Axolotl wheels are installed. The final
wheel install uses
`-c packages/axolotl-npu/requirements/constraints-npu.txt`
([constraints-npu.txt](requirements/constraints-npu.txt)) to pin the validated
stack versions. The test tooling step is only needed to run local CPU unit
tests.

### Offline wheelhouse helper (alternative)

The offline wheelhouse helper is an air-gapped alternative for hosts without
network access. It requires preparing a complete wheelhouse of roughly 1 GB
first; this is not a prerequisite of the standard uv flow.

The minimal-closure third-party artifact manifest is
[`requirements/wheelhouse-manifest.txt`](requirements/wheelhouse-manifest.txt)
(entries matching `lock-clean-py312.txt` plus build-time wheels; counts are
reported dynamically). Key wheel filenames and hashes are in
[`requirements/WHEELS.md`](requirements/WHEELS.md).

The pinned offline wheelhouse/installer helper is kept alongside the standard uv
flow: populating the wheelhouse requires a networked Linux aarch64 CPython 3.12
host, and installing requires a clean git checkout on a Linux aarch64 / Python
3.12 target. Use a persistent wheelhouse directory outside `/tmp`:

```bash
mkdir -p <wheelhouse-dir>
```

Place the two non-PyPI Ascend release wheels in `<wheelhouse-dir>` first, using
the exact filenames and sha256 values from the `ascend-release` entries in
`requirements/wheelhouse-manifest.txt` (each entry also carries the acquisition
source/notes; verify each file's sha256 before placing it, and the wheelhouse
verifier enforces every manifest hash):

- `torch_npu-2.14.0-cp312-cp312-manylinux_2_28_aarch64.whl`
  (`sha256: 67c47e96a8fe83e299b3ef0bcd4310321901433b6970ad377e2aef37416d6db3`)
- `triton_ascend-3.2.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl`
  (`sha256: 3e7b638ef04c333fd3eeeec35076c6636b708480f01a01d0f5a4c005ccb95521`)

On the networked Linux aarch64 CPython 3.12 host, populate the remaining
public artifacts in default mode:

```bash
packages/axolotl-npu/scripts/prepare_wheelhouse.sh \
  --wheelhouse <wheelhouse-dir> \
  --python python3.12
```

Default mode downloads missing `pypi-mirror` / `pytorch-cpu` artifacts,
handles same-sha256 alias filenames (a matching download with a different
filename is renamed/copied to the manifest filename, and missing aliases are
filled from already-verified same-sha artifacts), and fails fast if either
Ascend release wheel is missing or any existing file has a hash mismatch. Copy
the whole `<wheelhouse-dir>` to the target host, then verify offline (no
network; missing files, tampered hashes, and unlisted wheel/archive files all
fail):

```bash
packages/axolotl-npu/scripts/prepare_wheelhouse.sh \
  --verify-only --wheelhouse <wheelhouse-dir>
```

Before installing, ensure the target git checkout is clean
(`git status --porcelain` must be empty; `install_npu.sh --allow-dirty` is
development-only and records the dirty state/diff hash). Use the offline
installer with the persistent wheelhouse (never `/tmp`):

```bash
git -C /path/to/axolotl status --porcelain

packages/axolotl-npu/scripts/install_npu.sh \
  --wheelhouse <wheelhouse-dir> \
  --venv /path/to/venv \
  --root-repo /path/to/axolotl
# --dev-editable is for plugin development only (pip -e may create ignored
# egg-info in the plugin source dir)
```

The installer checks Python 3.12/CANN, verifies every wheelhouse artifact
against `requirements/wheelhouse-manifest.txt` via `prepare_wheelhouse.sh
--verify-only`, installs `torch==2.14.0+cpu` then `torch_npu==2.14.0`, stages
the repository source under `<venv>/.install_npu_dist/src` (excluding `.git`,
`build`, `outputs`, `*.egg-info`, `__pycache__`, `.pytest_cache`,
`.ruff_cache`), builds and installs the root `axolotl` wheel from that staged
copy with `requirements/constraints-npu.txt`, installs
`requirements/requirements-npu.txt` and
`requirements/requirements-test.txt`, builds/installs the `axolotl-npu` wheel
non-editable by default from the same staged tree, and installs
`triton-ascend==3.2.1` last with `--no-deps` to overlay `triton==3.5.0`
(runtime `triton.__version__` reports `3.2.0`). Default clean mode requires a
clean git worktree and asserts that no new `build/`/`*.egg-info` artifacts are
created in the repository or plugin source directory (including `__pycache__`
and `.pytest_cache`). `--allow-dirty` is development-only and records the dirty
state and diff hash. Only `--dev-editable` installs the plugin with `pip -e`
from the real plugin source directory. The installer verifies wheel installs
(site-packages, non-editable `direct_url`), the `axolotl.plugins` entry point,
and compares `pip check` output against `requirements/known-pip-check.txt`
(exit status 0 passes; non-zero is accepted only when output is non-empty and
every line matches; non-zero with empty output fails).

Alternatively, with a populated `<wheelhouse-dir>`, the full install can be
done with `uv` entirely offline:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/cann

uv pip install --no-index --find-links <wheelhouse-dir> \
  torch==2.14.0+cpu torch_npu==2.14.0 triton==3.5.0 pybind11==2.13.6
uv pip install --no-index --no-deps --find-links <wheelhouse-dir> triton-ascend==3.2.1

uv build --wheel --no-index --find-links <wheelhouse-dir> --out-dir dist .
uv build --wheel --no-index --find-links <wheelhouse-dir> --out-dir dist packages/axolotl-npu
uv pip install --no-index --find-links <wheelhouse-dir> -c packages/axolotl-npu/requirements/constraints-npu.txt dist/axolotl-*.whl dist/axolotl_npu-*.whl

# Local CPU unit tests (run_local_tests.sh):
uv pip install --no-index --find-links <wheelhouse-dir> \
  -c packages/axolotl-npu/requirements/constraints-npu.txt \
  -r packages/axolotl-npu/requirements/requirements-test.txt
```

The final wheel install uses
`-c packages/axolotl-npu/requirements/constraints-npu.txt` to pin the
validated stack versions. All of these commands use `--no-index` and resolve
the NPU stack, its transitive dependencies, the Axolotl dependencies, and
(when needed) the local test tooling entirely from `<wheelhouse-dir>`, which
must contain the complete stack closure (`torch==2.14.0+cpu`,
`torch_npu==2.14.0`, `triton==3.5.0`, `pybind11==2.13.6` and
`triton-ascend==3.2.1` installed with `--no-deps` as an overlay on
`triton==3.5.0`). The test tooling step is only needed to run local CPU unit
tests. No network access is needed when `<wheelhouse-dir>` contains the full
closure.

Before running Axolotl commands, activate the venv, put its `bin/` on `PATH`,
and initialize CANN. This matches `install_npu.sh`, which resolves CANN from
`ASCEND_HOME_PATH`, then `ASCEND_TOOLKIT_HOME`, then defaults to
`/usr/local/Ascend/cann`:

```bash
source /path/to/venv/bin/activate
export PATH="/path/to/venv/bin:$PATH"
source /usr/local/Ascend/cann/set_env.sh   # or the matching CANN path
export ASCEND_HOME_PATH=/usr/local/Ascend/cann  # if not set by set_env.sh
export AXOLOTL_DO_NOT_TRACK=1  # offline hosts: avoid PostHog telemetry hangs
```

To disable the plugin without uninstalling it, set
`AXOLOTL_NPU_DISABLE=1` (also `true`, `yes`, or `on`, case-insensitive) before
running Axolotl. The check runs before any `torch`, CUDA, or `torch_npu` probe;
no plugin patches or wrappers are installed and all plugin schema fields are
skipped. Caveat: when disabled on an NPU host, no NPU patches are installed;
upstream `check_npu_config` still accepts `attn_implementation: sdpa` on
validated Ascend 910B3 devices, but that unpatched path is outside validated
scope (and the plugin scope gate is bypassed), so `eager` remains a fallback.
This behavior was verified with an `axolotl preprocess` smoke run on validated
910B3 (`AXOLOTL_NPU_DISABLE=1`, `attn_implementation: sdpa`, `rc=0`).

On an unvalidated Ascend device the plugin stays inactive by default with a
warning; set `AXOLOTL_NPU_ENABLE_UNVALIDATED=1` (also `true`/`yes`/`on`) to try
it anyway (behavior is not validated). `sdpa` is still accepted only on
validated `Ascend910B3` devices; unvalidated devices must use `eager`.

Key wheel versions, hashes, and sources are in
[`requirements/WHEELS.md`](requirements/WHEELS.md). Requirements files in
`requirements/`:

- `requirements-npu.txt`: true NPU increments (`pybind11==2.13.6`).
- `constraints-npu.txt`: curated pins for the validated install stack,
  including the validated `pydantic==2.13.5` stack pin. The plugin does not
  declare or pin `pydantic` directly; it uses the version provided by Axolotl.
- `requirements-test.txt`: pytest tooling.
- `known-pip-check.txt`: required normalized `pip check` whitelist; only the
  expected triton-ascend 3.2.1 overlay metadata conflicts are allowed.
- `wheelhouse-manifest.txt`: minimal-closure wheelhouse artifact manifest
  (sha256 + filename + source category), consumed dynamically by
  `prepare_wheelhouse.sh` and `install_npu.sh`.
- `lock-clean-py312.txt`: reference snapshot from the clean venv freeze; not a
  forced lock.

Prerequisites: CANN 9.2.0 and a matching Ascend driver, Python 3.12,
`torch==2.14.0+cpu` / `torch_npu==2.14.0`, the `triton` 3.5.0 /
`triton-ascend` 3.2.1 overlay described above, the validated `pydantic==2.13.5`
stack (no exact pydantic pin is declared by the plugin), `axolotl` 0.22.1.x
(validated with `0.22.1.dev0`; the plugin requires
`axolotl>=0.22.1.dev0,<0.22.2.dev0`), and HCCL for multi-NPU runs.

## Behavior

On activation, `NpuPlugin.register(cfg)`:

1. validates every visible device name (must equal `Ascend910B3`; otherwise the
   plugin stays inactive with a warning unless
   `AXOLOTL_NPU_ENABLE_UNVALIDATED=1` is set),
2. runs the canonical NPU config gate,
3. installs process-local patches transactionally; config validation failures
   trigger uninstall via `on_config_validation_error`.

Key behavior:

- Activation is skipped when `AXOLOTL_NPU_DISABLE` is truthy (`1`/`true`/
  `yes`/`on`, case-insensitive); the opt-out is evaluated before any
  `torch`/CUDA/`torch_npu` device probe so a broken NPU/CUDA device stack does
  not block startup when explicitly disabled. It does not repair a broken
  `torch` installation itself.
- The plugin itself rejects `load_in_4bit` / `load_in_8bit`, truthy `tf32`,
  bit optimizers, non-LoRA adapters (full fine-tune training, including
  configs carrying `inference: true`/`strict: true`), non-DPO RL objectives
  (including IPO/KTO), and the full out-of-scope field list without relying on
  upstream `is_torch_npu_available()`. Upstream `check_npu_config` allows
  `sdpa` on validated Ascend 910B3 devices; the plugin gate runs before
  upstream validation and owns the remaining NPU scope rules. Device
  availability is never faked.
- Attention accepts only `None` (unset), `eager`, or `sdpa`; empty/unknown
  values and legacy conflicts are rejected. Legacy `sdp_attention: true` alone
  normalizes to `sdpa`. No silent backend fallback; CUDA attention hijacks are
  skipped on NPU.
- Optimizer allowlist: `adamw_torch`, `adamw_torch_fused`,
  `adamw_torch_npu_fused`, or unset; `adamw_torch_fused` maps to
  `adamw_torch_npu_fused`.
- `lora_embedding_kernel: true` is supported through the plugin's LoRA kernel
  path and required NPU-safe `LoRA_Embedding` backward patch. For DPO adapter
  training with `lora_embedding_kernel: true`, the RL builder patch
  (`HFRLTrainerBuilder.hook_post_create_trainer`, re-applying the embedding
  kernel after adapter creation) is required and fails closed if unavailable.
  Automatic LoRA kernel enablement is disabled and explicit `lora_mlp_kernel`
  / `lora_qkv_kernel` / `lora_o_kernel: true` are rejected.
- Patch installation is transactional. Required steps roll back and fail
  startup; optional steps (the chunked-loss eager fallback and the RL-builder
  hook) are skipped with a warning and recorded when not needed, but fail
  closed when `chunked_cross_entropy` is enabled or when
  `lora_embedding_kernel` is enabled for DPO adapter training.
- Runtime patches cover NPU capabilities, per-rank `device_map`,
  `get_input_args` exposing `NpuArgs`/`inference` only on NPU-active
  hosts (CPU/CUDA hosts get `None` and the upstream schema is untouched),
  `cfg.inference` forwarding for adapter loading (loader's explicit
  `inference` argument is authoritative: `inference=True` is synced even when
  `strict: true` drops a CLI override and inference adapters are frozen
  including `embed_tokens` LoRA; `inference=False` normalizes
  `cfg.inference=False`, fails closed if normalization is impossible, and
  always enforces the LoRA-only adapter scope so YAML `inference: true`/
  `strict: true` cannot bypass it; the gate is deferred to model load for
  strict configs so strict base/merged inference succeeds while non-inference
  full fine-tune is still rejected), RL
  embedding-kernel re-application, P2P probing, HCCL gradient-clipping scalar
  staging, distributed mesh device kind/cache, eager chunked cross-entropy,
  and the NPU-safe `LoRA_Embedding` backward.
- P2P probing initializes the local NPU context first, retries once only for
  Ascend `107002` / empty-context errors, and fails fast with `RuntimeError` if
  initialization/probing fails. Only an explicit unsupported result sets
  `HCCL_P2P_DISABLE=1` via `setdefault`; `NCCL_P2P_DISABLE` is never read or
  modified.
- Wrappers are installed only on active NPU hosts. Most wrappers check
  `is_npu_active()` at call time and delegate to the original upstream
  implementation on non-NPU hosts; the LoRA embedding backward patch dispatches
  on the tensor device type and delegates to the original implementation
  otherwise. Importing the package does not import `torch` or `torch_npu`.

Out-of-scope configuration (FSDP/FSDP2, tensor/context/sequence/expert
parallelism, `dp_shard_size > 1`, `dp_replicate_size > 1`, DeepSpeed,
quantization, sample packing, activation offloading
(`activation_checkpointing.offload.*` and legacy offload keys such as
`activation_offloading`, `gradient_checkpointing: offload`/`offload_disk`,
`gradient_checkpointing_kwargs.offload`, `selective_checkpointing.offload`),
`layer_offloading`, Flash-Attention CE/MLP fusion, `torch.compile`, CUDA-only
LoRA kernels/profilers, full fine-tune training (including configs carrying
`inference: true`/`strict: true`), non-DPO RL objectives, and the other
fields in the hard-rejection table) is hard-rejected when enabled/supplied.

### Inference smoke and greedy diagnostic

Official `axolotl inference` uses built-in sampling defaults (no greedy CLI
flag); treat it as a config/plugin-path and runnability smoke check (exit 0 and
non-garbled output), not a broad generation-quality criterion. For a
deterministic greedy check, run
`packages/axolotl-npu/scripts/check_greedy_inference.py`, which loads through
the official `load_cfg(..., inference=True)` and
`load_model_and_tokenizer(cfg=cfg, inference=True)` loader path and generates
with `do_sample=False`. It reports token-level repeated 8-gram ratio, max repeat
count, distinct-token ratio, garbled ratio, and `quality_ok`/`degenerate`/
`garbled`; it exits non-zero on empty/garbled/degenerate output or unmatched
`--expect`. `--disable-adapter` enters `with model.disable_adapter():` around
generation so adapter effects are isolated from base-model behavior. These are
smoke-level non-degeneracy + expected-substring checks, not broad generation
quality. The script itself writes no files; `load_cfg` may create
`<cfg.output_dir>/debug.log`.

## Tests

Local CPU unit tests plus installed-state assertions (no NPU e2e; NPU e2e is
run separately on the official validation matrix):

```bash
packages/axolotl-npu/scripts/run_local_tests.sh \
  --venv /path/to/venv \
  --repo /path/to/axolotl
```

The script asserts, with `PYTHONPATH` unset, that `axolotl` loads from venv
`site-packages` as a non-editable wheel, and that `axolotl-npu` is also a
non-editable wheel in `site-packages` by default (`direct_url.json` points to a
`.whl`). With `--allow-editable` (for plugin development installs such as
`install_npu.sh --dev-editable`), an editable `axolotl-npu` is accepted,
asserted editable, and warned about; non-editable installs keep the strict
wheel assertions. The script also checks the `axolotl.plugins` entry point
`axolotl-npu -> axolotl_npu.plugin:NpuPlugin`. Default full mode prints and
validates the NPU stack versions (torch/torch_npu/triton/triton-ascend);
`--unit-only` skips the explicit NPU stack version validation/preflight
imports; `--check-only` runs only the assertions. It then runs the repository
test files under `tests/integrations/axolotl_npu` from a temporary directory outside
the repository with `PYTHONPATH` unset, so `axolotl_npu` is imported from the
installed wheel in `site-packages` (not from repository source), and verifies
the sha256 of every installed `axolotl_npu` `.py` file against the repository
source tree. The plugin test `conftest.py` skips collection when `axolotl_npu` is not
installed, so root-level pytest collection on a host without the plugin does
not fail.

Validation status and the clean-environment matrix are recorded in
[`VALIDATION.md`](VALIDATION.md); wheel hashes are in
[`requirements/WHEELS.md`](requirements/WHEELS.md).
