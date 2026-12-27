# Offline wheelhouse — axolotl-npu / Ascend NPU

The standard installation uses online uv (see `docs/npu.qmd`); this wheelhouse
is for air-gapped/offline hosts.

The installer consumes a persistent wheelhouse directory supplied via
`--wheelhouse <dir>` (not `/tmp`). The minimal-closure third-party artifact
manifest lives in the repository at
[`requirements/wheelhouse-manifest.txt`](wheelhouse-manifest.txt): each line is
`<sha256>  <filename>  <source-category>  <notes>`. The manifest keeps only
entries whose (package name, version) exactly matches
`requirements/lock-clean-py312.txt` (all same-version alias filenames included),
plus the build-time `setuptools_scm`, `vcs_versioning`, and `wheel` wheels required for local wheel
builds; entries not present in the lock closure are excluded. The artifact count is not hardcoded here: `prepare_wheelhouse.sh`
loads the manifest and reports the verified entry count dynamically. Local
`axolotl` / `axolotl-npu` build wheels and `SHA256SUMS` itself are not part of
the manifest.

## Preparing a wheelhouse from zero

This pinned offline wheelhouse/installer flow is the alternative for air-gapped
hosts; the standard installation uses online uv (see `docs/npu.qmd`). It
requires preparing a complete wheelhouse of roughly 1 GB. Populating the
wheelhouse requires a networked Linux aarch64 CPython 3.12 host; installing
requires a clean git checkout on the Linux aarch64 / Python 3.12 target.

Use a persistent wheelhouse directory outside `/tmp`:

```bash
mkdir -p <wheelhouse-dir>
```

First place the two non-PyPI Ascend release wheels in `<wheelhouse-dir>` using
the exact filenames and sha256 values from the `ascend-release` entries in
[`wheelhouse-manifest.txt`](wheelhouse-manifest.txt) (the manifest entries also
carry the acquisition source and notes; verify each sha256 before placing the
file, and the verifier enforces every manifest hash):

- `torch_npu-2.14.0-cp312-cp312-manylinux_2_28_aarch64.whl` — sha256
  `67c47e96a8fe83e299b3ef0bcd4310321901433b6970ad377e2aef37416d6db3`
- `triton_ascend-3.2.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl`
  — sha256 `3e7b638ef04c333fd3eeeec35076c6636b708480f01a01d0f5a4c005ccb95521`

On the networked Linux aarch64 CPython 3.12 host, populate all missing public
`pypi-mirror` and `pytorch-cpu` artifacts in default mode:

```bash
packages/axolotl-npu/scripts/prepare_wheelhouse.sh \
  --wheelhouse <wheelhouse-dir> \
  --python python3.12
```

Default mode downloads missing public artifacts with `pip download --no-deps`,
accepts a downloaded filename that differs when its sha256 matches exactly
(renaming/copying it to the manifest filename), and fills missing alias entries
from an already-verified same-sha256 artifact in the wheelhouse (logged). It
fails fast if either Ascend release wheel is missing or if any existing file's
sha256 mismatches. Copy the entire wheelhouse to the target host, verify it
offline with `--verify-only`, confirm the target git checkout is clean
(`git status --porcelain` must be empty; `install_npu.sh --allow-dirty` is
development-only and records the dirty state/diff hash), then run the
installer as documented in
[`../README.md`](../README.md#install).

## Verify an existing wheelhouse

Verify an existing wheelhouse offline (no network; missing files, tampered
hashes, and unlisted wheel/archive files all fail):

```bash
packages/axolotl-npu/scripts/prepare_wheelhouse.sh \
  --verify-only --wheelhouse /path/to/axolotl-npu-wheelhouse
```

The manifest retains same-sha256 alias entries (e.g. `Jinja2`/`jinja2`,
`PyYAML`/`pyyaml`, or alternate platform tag orderings) and same-version source
archives as separate entries so `--verify-only` covers every file in the
minimal wheelhouse; alias and manually repaired `py2.py3-none-any` entries are
included whenever their package/version matches the lock, and counts are
reported dynamically by `prepare_wheelhouse.sh`. Offline `--verify-only`
requires every manifest filename to exist, every sha256 to match, and no
unlisted wheel/archive files anywhere under the wheelhouse (recursive check
including hidden files and subdirectories); stale `.prepare_wheelhouse.*`
staging paths are cleaned first.

On a networked Linux aarch64 CPython 3.12 host, run the same script without
`--verify-only` to fill missing public artifacts by `name==version` from
PyPI/mirror (`pypi-mirror`) or the PyTorch CPU index (`pytorch-cpu`). A pip
download whose filename differs from the manifest is accepted when its sha256
matches exactly and is renamed/copied to the manifest filename (logged);
missing aliases are also filled from an already-verified same-sha artifact in
the wheelhouse. Missing non-public Ascend release wheels (`torch_npu`,
`triton_ascend`) fail fast with filename, sha256, and manual acquisition
instructions. Only `pypi-mirror`, `pytorch-cpu`, and `ascend-release` are
accepted manifest source categories (unknown categories fail validation). A
wheelhouse `SHA256SUMS` file is optional legacy metadata; the repository
manifest is authoritative.

Manifest source categories:

- `pytorch-cpu`: PyTorch CPU official index
  (`https://download.pytorch.org/whl/cpu`).
- `ascend-release`: Ascend release wheels (`torch_npu-2.14.0`,
  `triton_ascend-3.2.1`); not on PyPI, manual placement only.
- `pypi-mirror`: public PyPI/mirror wheels and source archives.

Only entries matching the lock's package/version closure (plus the build-time
`setuptools_scm`/`vcs_versioning`/`wheel` wheels) are listed; `constraints-npu.txt` controls the
validated selection.

## Build staging and source-tree cleanliness

`install_npu.sh` stages the repository source (and the plugin source when it
lives outside the repository) under `<venv>/.install_npu_dist/src`, excluding
`.git`, `build`, `outputs`, `*.egg-info`, `__pycache__`, `.pytest_cache`, and
`.ruff_cache`, and builds both wheels from the staged copies. Default clean
mode asserts that no new `build/`, `*.egg-info`, `__pycache__`, or
`.pytest_cache` artifacts are created in the repository or plugin source
directory. `--dev-editable` is the development
exception: it installs the plugin with `pip -e <plugin-dir>` and may create
ignored egg-info in the plugin source directory.

## Key wheels

| Wheel filename | Version | Platform / Python | SHA256 | Source |
|---|---|---|---|---|
| `torch-2.14.0+cpu-cp312-cp312-manylinux_2_28_aarch64.whl` | 2.14.0+cpu | Linux aarch64 / cp312 | `da8140c3d4a41500d29710e35bf8e66a4295ec31026487c69f54a3f583310f8d` | PyTorch CPU official index (`download.pytorch.org/whl/cpu`), offline copy |
| `torch_npu-2.14.0-cp312-cp312-manylinux_2_28_aarch64.whl` | 2.14.0 | Linux aarch64 / cp312 | `67c47e96a8fe83e299b3ef0bcd4310321901433b6970ad377e2aef37416d6db3` | Ascend `torch_npu` release wheel, offline copy |
| `triton-3.5.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl` | 3.5.0 | Linux aarch64 / cp312 | `7da21fccceafc163e3a5e857abe34351ef76345af06cabf9637a914742671f0b` | Upstream Triton wheel (PyPI mirror), offline copy |
| `triton_ascend-3.2.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl` | 3.2.1 | Linux aarch64 / cp312 | `3e7b638ef04c333fd3eeeec35076c6636b708480f01a01d0f5a4c005ccb95521` | Ascend `triton-ascend` release overlay wheel, offline copy |

**triton-ascend ordering:** install `triton==3.5.0` first, then install
`triton-ascend==3.2.1` **last with `--no-deps`**. The overlay overwrites the
`triton/` package files in place: distribution metadata remains `triton 3.5.0`
and `triton-ascend 3.2.1`, while runtime `triton.__version__` reports `3.2.0`.
Its stale exact pins (`attrs==24.2.0`, `decorator==5.1.1`, `numpy==1.26.4`,
`psutil==6.0.0`, `scipy==1.13.1`) are expected `pip check` whitelist entries.

## Key root / runtime dependency wheels present

| Wheel filename | Version | Platform / Python | SHA256 | Source |
|---|---|---|---|---|
| `transformers-5.27.0-py3-none-any.whl` | 5.27.0 | any | `ce1887eb0c67d2d2a9fb7638c3f979a4b0619845ac9343a88a0c3bf7068d3b84` | PyPI mirror, offline copy |
| `accelerate-1.16.0-py3-none-any.whl` | 1.16.0 | any | `180885b6d7b05a19dc2dd6f722c5ce930f615e81e9e5f79d3ca910ddb9e6859e` | PyPI mirror, offline copy |
| `peft-0.22.0-py3-none-any.whl` | 0.22.0 | any | `397f09710e3e1b6ad730211468839aa271732b51a50e99d4f44f2a6e8d9a9f0b` | PyPI mirror, offline copy |
| `trl-1.19.0-py3-none-any.whl` | 1.19.0 | any | `2c6c8d8c5a046a0026a8db7448f2542130bbaf5fe3d08977d082ba0c7eb318ae` | PyPI mirror, offline copy |
| `datasets-5.2.0-py3-none-any.whl` | 5.2.0 | any | `4be9e2882caaf5db13eadc39e93f3da2a995187b99acebac1595bf6c58dfa927` | PyPI mirror, offline copy |
| `tokenizers-0.23.3-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl` | 0.23.3 | Linux aarch64 / cp310-abi3 | `ec82e80e65a862275b97c3d90b7a523df8d9519ee48aeb4e9625b2cc909274e0` | PyPI mirror, offline copy |
| `numpy-2.3.5-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl` | 2.3.5 | Linux aarch64 / cp312 | `8b973c57ff8e184109db042c842423ff4f60446239bd585a5131cc47f06f789d` | PyPI mirror, offline copy (lock-pinned version) |
| `numba-0.68.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl` | 0.68.1 | Linux aarch64 / cp312 | `fc764aa37deab88718de20151af0f53aa72d1c5cb3b54c6eb648473323f80a5c` | PyPI mirror, offline copy |
| `scipy-1.18.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl` | 1.18.1 | Linux aarch64 / cp312 | `3c085faa2cfa879c5141df483f836f4d691045a078224a670fa570fa01612d89` | PyPI mirror, offline copy |
| `pyyaml-6.0.3-cp312-cp312-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl` | 6.0.3 | Linux aarch64 / cp312 | `9149cad251584d5fb4981be1ecde53a1ca46c891a79788c0df828d2f166bda28` | PyPI mirror, offline copy (lock-pinned version) |
| `packaging-26.3-py3-none-any.whl` | 26.3 | any | `d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c` | PyPI mirror, offline copy |
| `pydantic-2.13.5-py3-none-any.whl` | 2.13.5 | any | `346a034f080da3755d8e9cb5e00e8b07de1d39e4f6e2c87d8ab7cafa0b269a73` | PyPI mirror, offline copy |
| `pydantic_core-2.46.5-cp312-cp312-manylinux2014_aarch64.manylinux_2_17_aarch64.whl` | 2.46.5 | Linux aarch64 / cp312 | `4fdc8b93a41521988916eeaa271173fcca7fa0803d62f87675aac8dcec1c8e29` | PyPI mirror, offline copy (lock-pinned version; validated pydantic 2.13.5 stack) |
| `huggingface_hub-2.8.0-py3-none-any.whl` | 2.8.0 | any | `e70940e7dda7b2c49d5bfe521d380501322ba9b96c33745318ffd902793c5ad6` | PyPI mirror, offline copy (lock-pinned version) |
| `kernels-0.19.3-cp310-abi3-manylinux2014_aarch64.manylinux_2_17_aarch64.whl` | 0.19.3 | Linux aarch64 / cp310-abi3 | `72a9a2356860d5b18aebbce2a883361b3298655451b628043dbc1206a4e0fc17` | PyPI mirror, offline copy (lock-pinned version) |
| `axolotl_cut_cross_entropy-0.3.3-py3-none-any.whl` | 0.3.3 | any | `f76743764f224b70a5c761014d18ad7fcfa1d2c20a3869c89c176843563f8ccf` | PyPI mirror, offline copy |
| `evaluate-0.4.1-py3-none-any.whl` | 0.4.1 | any | `3ff079ab09572c0a2c1e6d749887c19f6783ab993320412cd39f6fe501d28510` | PyPI mirror, offline copy (lock-pinned root pin) |
| `python_dateutil-2.9.0.post0-py2.py3-none-any.whl` | 2.9.0.post0 | any (filename tag `py2.py3-none-any`; inside the wheel, `WHEEL` metadata declares two tags, `Tag: py2-none-any` and `Tag: py3-none-any`, which are equivalent to the compound `py2.py3-none-any` filename tag — not a single `py3-none-any` tag) | `a8b2bc7bffae282281c8140a97d3aa9c14da0b136dfe83f850eea9a5f7470427` | PyPI mirror, offline copy (manual filename/tag correction documented in `wheelhouse-manifest.txt`) |
| `bitsandbytes-0.50.2-py3-none-manylinux_2_24_aarch64.whl` | 0.50.2 | Linux aarch64 / py3 | `d5772560dd94c4d9c57f50c9b017450a1707f7687bfd4b3dc86f7342aafe721e` | PyPI mirror, offline copy |
| `hf_transfer-0.1.9-cp38-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl` | 0.1.9 | Linux aarch64 / cp38-abi3 | `8fd0167c4407a3bc4cdd0307e65ada2294ec04f1813d8a69a5243e379b22e9d8` | PyPI mirror, offline copy |
| `networkx-3.7-py3-none-any.whl` | 3.7 | any | `e3fd2c13a7814cee3746340d8d7f8598a67f16a58bf47fb7f8793fab6efca1b0` | PyPI mirror, offline copy |
| `zstandard-0.25.0-cp312-cp312-manylinux2014_aarch64.manylinux_2_17_aarch64.whl` | 0.25.0 | Linux aarch64 / cp312 | `6dffecc361d079bb48d7caef5d673c88c8988d3d33fb74ab95b7ee6da42652ea` | PyPI mirror, offline copy |
| `safetensors-0.8.0-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl` | 0.8.0 | Linux aarch64 / cp310-abi3 | `7a46e5ff292c356d6991e60942ba7f79817682d3a2cef0702136448cb9c4d235` | PyPI mirror, offline copy |
| `filelock-4.6.2-py3-none-any.whl` | 4.6.2 | any | `115d34506566898db8d5ff1e2a09a7a5714442ba3e85c9865bd8fa77d7ce3a05` | PyPI mirror, offline copy (lock-pinned version) |
| `fsspec-2026.9.0-py3-none-any.whl` | 2026.9.0 | any | `8dd6e646e99ea382bd85f97a45e6b526a442d79423a7dc673f1e2756d05fcb5f` | PyPI mirror, offline copy |
| `attrs-26.1.0-py3-none-any.whl` | 26.1.0 | any | `c647aa4a12dfbad9333ca4e71fe62ddc36f4e63b2d260a37a8b83d2f043ac309` | PyPI mirror, offline copy |
| `psutil-7.2.2-cp36-abi3-manylinux2014_aarch64.manylinux_2_17_aarch64.manylinux_2_28_aarch64.whl` | 7.2.2 | Linux aarch64 / cp36-abi3 | `b0726cecd84f9474419d67252add4ac0cd9811b04d61123054b9fb6f57df6e9e` | PyPI mirror, offline copy |
| `llvmlite-0.50.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl` | 0.50.0 | Linux aarch64 / cp312 | `6e8df54380110ea5e9127386e739d2b0829cc6dfa4a24a9195226336c91b06d5` | PyPI mirror, offline copy |
| `pyarrow-27.0.0-cp312-cp312-manylinux_2_28_aarch64.whl` | 27.0.0 | Linux aarch64 / cp312 | `445cf09ebd76cd75afa74d1950ad77b6cd74b3be6a0daa8eb454a186d0989001` | PyPI mirror, offline copy |
| `pandas-3.1.2-cp312-cp312-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl` | 3.1.2 | Linux aarch64 / cp312 | `ac731e4a1a9b03a8d155ea65171aa37124345ef16ec8370d751386b1f1e2dd62` | PyPI mirror, offline copy |

The complete list with per-file hashes and source notes is in
[`requirements/wheelhouse-manifest.txt`](wheelhouse-manifest.txt); its entry
count is reported dynamically by `scripts/prepare_wheelhouse.sh` (no fixed
count is hardcoded here), and `scripts/install_npu.sh` reads the same manifest
directly. Do not rely on a wheelhouse `SHA256SUMS` alone: `install_npu.sh`
verifies every manifest artifact and fails on missing files, sha256 mismatches,
and unlisted wheel/archive files in the minimal wheelhouse. The manifest is a
minimal closure of the lock snapshot (plus build-time `setuptools_scm`/`vcs_versioning`/`wheel`);
unrelated or alternate versions are not retained.

`requirements/lock-clean-py312.txt` is a reference snapshot of the 249
third-party `name==version` entries from the clean Python 3.12 venv for
upstream 0.22.1.dev0, with the locally installed `axolotl` and `axolotl-npu`
lines excluded. It is not a forced install lock; the clean-venv
freeze contains no `pip` or `wheel` entries, and `filelock==4.6.2` is the
installed version in the snapshot.

## Validation status

Installation, installed-wheel test results, and the NPU validation matrix are
recorded in [`../VALIDATION.md`](../VALIDATION.md).
This file documents wheelhouse contents and key wheel hashes only.
