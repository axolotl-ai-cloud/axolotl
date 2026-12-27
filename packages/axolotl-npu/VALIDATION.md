# axolotl-npu validation status

## Environment

- Hardware: Atlas A2 / Ascend 910B3 (exact device name `Ascend910B3` on every
  visible device); 1-card and 2-card DDP over HCCL.
- Platform: Linux aarch64, Python 3.12, CANN 9.2.0.
- Software stack: `torch` 2.14.0+cpu, `torch_npu` 2.14.0, `triton` 3.5.0
  (runtime `triton.__version__` reports 3.2.0 after the overlay),
  `triton-ascend` 3.2.1 (installed last with `--no-deps`), `transformers`
  5.27.0, `accelerate` 1.16.0, `peft` 0.22.0, `trl` 1.19.0, `datasets` 5.2.0,
  `pydantic` 2.13.5 (validated stack pin; the plugin uses the pydantic version
  provided by axolotl and declares no direct pin), `axolotl` 0.22.1.x
  (`0.22.1.dev0`), `axolotl-npu` 0.1.0.
- Install: non-editable wheels in a clean venv (standard uv flow in
  `docs/npu.qmd` or the offline wheelhouse helper); `axolotl.plugins` entry
  point `axolotl-npu -> axolotl_npu.plugin:NpuPlugin` present; `pip check`
  reports only the expected `triton-ascend` 3.2.1 overlay metadata conflicts
  (`attrs`, `decorator`, `numpy`, `psutil`, `scipy`).
- Opt-out check: with `AXOLOTL_NPU_DISABLE=1` on validated 910B3,
  `attn_implementation: sdpa` passes upstream config validation while the
  plugin stays inactive and installs no patches; verified with an `axolotl
  preprocess` smoke run (`rc=0`). That unpatched path is outside validated
  scope; `eager` remains the fallback.

## Validated models and flows

Validation follows upstream's small-checkpoint / short-run smoke convention:
model loading, preprocessing, training, merge and inference complete and exit
cleanly, and generated text is valid UTF-8 with no garbling.

| Checkpoint | Validated flows |
|---|---|
| `Qwen2.5-0.5B` | preprocess; LoRA SFT (`python`/`accelerate`); LoRA DPO (with `lora_embedding_kernel`; train-only, no lm_head tying/merge); 2-card DDP; checkpoint save; CPU-side LoRA merge (safetensors and single-file `.bin` base); official inference (base/merged/LoRA, including strict-mode base inference); greedy/finite-logits diagnostics |
| `tiny-qwen2-129m` | LoRA SFT; checkpoint resume; `eager` attention; negative FSDP rejection |
| `SmolLM2-135M` | LoRA SFT |
| `Llama-2-7b-hf` | preprocess; 10-step LoRA SFT |
| `Llama-3.2-1B-Instruct` | preprocess; LoRA SFT; CPU-side LoRA merge; official inference (base/merged smoke); finite-logits diagnostic |
| `Llama-3.1-8B-Instruct` | preprocess; 10-step LoRA SFT |

Feature scope validated on at least one checkpoint: LoRA SFT, LoRA DPO,
activation checkpointing, padded batches, checkpoint save/resume,
`--launcher python` / `torchrun` / `accelerate`, `eager` or `sdpa` attention,
`bf16: auto` with `tf32: false`, and the CLI flows `axolotl
preprocess`, `axolotl train`, `axolotl merge-lora` (CPU-side), and official
`axolotl inference` (base/merged/LoRA smoke). An unset `attn_implementation`
is accepted by the config gate and unit tests but was not separately
hardware-validated. Diagnostic checks (greedy, finite-logits, merge-parity) use
helper scripts under `packages/axolotl-npu/scripts/` and are not a substitute
for the official CLI runs above. For tied embeddings,
`lora_embedding_kernel` with `peft_ensure_weight_tying: true` is the SFT/merge
path; the DPO example trains embedding LoRA without tying and is not a merge
path.

## Smoke-scope limits

- Inference output checks are smoke-level non-garbling / non-degeneracy checks,
  not broad generation quality or factuality evaluation. Semantic correctness
  of generated content is not assessed or claimed.
- Merge parity is a diagnostic: for Qwen2.5-0.5B strict default thresholds
  (mean 0.05 / max 0.5) fail (`mean_abs_diff=0.11492963135242462`,
  `max_abs_diff=1.54150390625`, `top1_agreement=1.0`,
  `embedding_weight_max_abs_diff=0.0`, finite logits); calibrated flags
  (`--max-mean-abs-diff 0.2 --max-abs-diff 2.0`) pass. For Llama-3.2-1B the
  default thresholds pass (`mean_abs_diff=0.022594565525650978`,
  `max_abs_diff=0.234375`, `top1_agreement=1.0`,
  `embedding_weight_max_abs_diff=0.0`, finite logits). Strict logit parity is
  not claimed; the difference is consistent with bf16 merged-weight rounding.
  The thresholds are defaults of the local diagnostic script
  (`packages/axolotl-npu/scripts/check_merge_parity.py`), not an upstream
  acceptance gate.
- Finite-logits diagnostic passes for Qwen2.5-0.5B, tiny-qwen2-129m,
  SmolLM2-135M, and Llama-3.2-1B-Instruct; greedy diagnostics pass with
  `garbled=false`, `quality_ok=true`, and adapter-disabled output matching the
  base model. Training smoke runs (10-30 steps) have finite losses and
  gradients; short smoke runs are not a convergence or precision benchmark.
- Precision: local NPU smoke / merge-parity checks only; no GPU baseline
  comparison is performed or claimed.
- Performance: lightweight local smoke measurements on one Ascend 910B3 card
  (not a formal benchmark; tokens/s = processed tokens divided by wall time):
  Qwen2.5-0.5B LoRA SFT ~30 tokens/s
  per GPU (30 steps, 40.8 s wall time, 1.0 GiB peak active memory),
  Llama-3.2-1B LoRA SFT ~44 tokens/s per GPU (20 steps, 11.4 s, 2.4 GiB),
  SmolLM2-135M LoRA SFT ~13 tokens/s per GPU (30 steps, 47.6 s, 0.3 GiB), and
  official inference end-to-end wall time ~34-37 s per run including model load
  and startup. No GPU comparison is performed or claimed.

## Not validated / not claimed

- Other model architectures and unlisted model x feature combinations.
- 8-card DDP.
- Ascend A3/A5/B1/B2 and unknown devices (the plugin stays inactive with a
  warning unless `AXOLOTL_NPU_ENABLE_UNVALIDATED=1`).
- CUDA/GPU regression and mixed CUDA+NPU hosts.
- Strict merge-logit parity (for Qwen2.5-0.5B) and broad performance
  benchmarks / GPU comparisons.
- Full fine-tune training, FSDP/DeepSpeed, quantization, sample packing,
  tensor/context/sequence/expert parallelism, activation offloading,
  `layer_offloading`, `torch.compile`, and non-DPO RL objectives (including
  IPO/KTO), which are hard-rejected by the plugin config gate.

## Tests

Plugin CPU unit tests pass with 707 tests in the validation venv (repository
source with `AXOLOTL_NPU_TEST_SOURCE=1` against installed-wheel dependencies).
The installed-wheel state can also be verified with:

```bash
packages/axolotl-npu/scripts/run_local_tests.sh \
  --venv /path/to/venv \
  --repo /path/to/axolotl
```

The script asserts the installed non-editable wheel state, the
`axolotl.plugins` entry point, and that every installed `axolotl_npu` `.py`
file matches the repository source. The upstream validation tests
(`test_npu_config`, `test_config_validators`, `test_flash_attn_availability`)
pass with 181 tests on CPU-emulated validation. Static checks pass through
the repository pre-commit hooks (`ruff`, `ruff-format`, `mypy`, `bandit`, and
the YAML/EOF/whitespace checks).

The full 55-run NPU matrix recorded above was collected on the plugin
implementation before the final upstream `sdpa` allowance and validator-cleanup
change. After that change, the minimal NPU smoke matrix was re-run on validated
910B3: Qwen2.5-0.5B preprocess, LoRA SFT (`sdpa`), LoRA merge, base/merged
inference, strict inference, tiny-qwen2-129m `eager` SFT, and 2-card DDP all
passed; the negative config gates (FSDP rejection, full fine-tune,
activation offloading to CPU/disk, layer offloading, strict full fine-tune
training, YAML `inference: true` training, and IPO/KTO) also rejected as
expected. Sample packing rejection is covered by plugin CPU unit tests. The
IPO loss-type gate was additionally validated on 910B3: the canonical `rl: dpo` +
`dpo_loss_type: [ipo]` config is rejected by the plugin config gate, while a
2-step Qwen2.5-0.5B LoRA DPO run with standard DPO loss completes successfully.
