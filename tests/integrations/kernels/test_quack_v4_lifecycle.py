# SPDX-License-Identifier: Apache-2.0
# Copyright (c) Axolotl AI
# Licensed under the Apache License, Version 2.0

"""The quack key policy on the quack 0.6.4 that sonic-moe kernel version 4 vendors.

quack 0.6.4 assigns ``Autotuner.nargs`` only after its cache membership test, and sonic-moe v4
wraps ``Autotuner.__call__`` in an M-bucket lookup that tests the cache before anything else. The
policy answers those tests by pruning for the call, and pruning reads ``nargs``.

The ``real`` cases import the hub kernel's own ``quack/autotuner.py`` (it needs no CUDA); the
``copy`` cases run a reduced copy of the same lifecycle, so the check survives an offline runner.
"""

import importlib
import inspect
import itertools
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from axolotl.integrations.kernels import (
    autotune_cache,
    autotune_profiles,
    quack_autotune_policy,
)
from axolotl.integrations.kernels.quack_default_profiles import (
    B200_SONICMOE_PROFILES,
    default_quack_profiles,
)
from axolotl.integrations.kernels.sonicmoe_autotune import _is_sonic_module

# The build transformers 5.25.1's `version: 4` resolved to when the B200 lane first loaded it
SONIC_MOE_V4_COMMIT = "b2f5982dcd24c552ca9d2735b4f97913b2f3eaa6"
PACKAGE = "_sonic_moe_cuda_740c4da"


@dataclass(frozen=True)
class GemmConfig:
    """The v4 ``GemmConfig`` fields, SM100 values."""

    tile_m: int = 128
    tile_n: int = 192
    tile_k: int | None = None
    num_warps: int | None = None
    pingpong: bool = False
    is_dynamic_persistent: bool = True
    cluster_m: int = 2
    cluster_n: int = 1
    cluster_k: int = 1
    split_k: int = 1
    swap_ab: bool = False
    max_swizzle_size: int = 8
    device_capacity: int = 10
    use_tma_gather: bool = False


def _real_autotuner_module():
    try:
        from huggingface_hub import snapshot_download

        root = snapshot_download(
            "kernels-community/sonic-moe",
            revision=SONIC_MOE_V4_COMMIT,
            repo_type="kernel",
            allow_patterns=["build/torch-cuda/quack/*.py"],
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        pytest.skip(f"sonic-moe v4 source unavailable: {exc}")
    build = f"{root}/build/torch-cuda"
    # the package __init__s resolve kernel dependencies and cutlass; the autotuner needs neither
    stubs = {}
    for name, path in (
        ("", build),
        (".quack", "quack"),
        (".quack.cache", "quack/cache"),
    ):
        stub = types.ModuleType(PACKAGE + name)
        stub.__path__ = [build if not name else f"{build}/{path}"]
        stubs[stub.__name__] = stub
    stubs[f"{PACKAGE}.quack"].__version__ = "0.6.4"
    with patch.dict(sys.modules, stubs):
        module = importlib.import_module(f"{PACKAGE}.quack.autotuner")
        # loaded with the kernel (quack.gemm imports quack.cache), so the policy can patch it
        importlib.import_module(f"{PACKAGE}.quack.cache.async_compile")
        loaded = {k: v for k, v in sys.modules.items() if k.startswith(PACKAGE)}
    return module, loaded


class _CopyAutotuner:
    """quack 0.6.4's ``Autotuner`` lifecycle (autotuner.py 297-452), without the GPU bench."""

    def __init__(self, fn, key, configs, prune_configs_by=None, **_):
        self.fn = fn
        self.keys = key
        self.configs = configs
        self.cache = {}
        self.arg_names = list(inspect.signature(fn).parameters)
        self._arg_name_set = frozenset(self.arg_names)
        self.early_config_prune = (prune_configs_by or {}).get("early_config_prune")
        self.perf_model = None
        self.cache_results = False

    def prune_configs(self, kwargs):
        configs = self.configs
        if self.early_config_prune:
            configs = self.early_config_prune(self.configs, self.nargs, **kwargs)
        return configs

    def _bench(self, *args, config, **meta):
        raise AssertionError("stubbed per test")

    def __call__(self, *args, **kwargs):
        key = [kwargs[k] for k in self.keys if k in kwargs]
        for arg in args:
            if isinstance(arg, torch.Tensor):
                key += [tuple(arg.shape), tuple(min(s, 2) for s in arg.stride())]
                key.append(arg.dtype)
        for name, arg in kwargs.items():
            if isinstance(arg, torch.Tensor) and name in self._arg_name_set:
                key += [tuple(arg.shape), tuple(min(s, 2) for s in arg.stride())]
                key.append(arg.dtype)
        key = tuple(key)
        if key not in self.cache:
            self.nargs = dict(zip(self.arg_names, args, strict=False))
            pruned = self.prune_configs(kwargs)
            timings = {c: self._bench(*args, config=c, **kwargs) for c in pruned}
            self.bench_time = 12.5
            self.cache[key] = min(timings, key=timings.get)
            self.configs_timings = timings
        config = self.cache[key]
        self.best_config = config
        return self.fn(*args, **kwargs, **config.all_kwargs())


class _CopyAutotuneConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def all_kwargs(self):
        return self.kwargs

    def __hash__(self):
        return hash(tuple(self.kwargs.items()))

    def __eq__(self, other):
        return self.kwargs == other.kwargs


def _with_sonic_m_buckets(autotuner_cls):
    """sonic-moe v4's ``functional/__init__.py`` M-bucket wrapper, on a subclass."""

    def _bucketize_m(m):
        if m <= 1:
            return 1 << 3
        level = ((m - 1).bit_length() - 1) // 3
        return 1 << (3 * (level + 1))

    def _bucket_key(self, args, kwargs):
        all_args = {**dict(zip(self.arg_names, args, strict=False)), **kwargs}
        named = {k: v for k, v in all_args.items() if k in self.arg_names}
        key = [str(named[k]) for k in self.keys if k in named]
        for arg in named.values():
            if isinstance(arg, torch.Tensor):
                shape = list(arg.shape)
                if shape:
                    shape[0] = _bucketize_m(shape[0])
                key.append(str(tuple(shape)))
                key.append(str([s if s in {0, 1} else 2 for s in arg.stride()]))
                key.append(str(arg.dtype))
        return tuple(key)

    orig = autotuner_cls.__call__

    def __call__(self, *args, **kwargs):
        if len(self.configs) > 1:
            bucket = _bucket_key(self, args, kwargs)
            if bucket in self.cache:
                config = self.cache[bucket]
                self.best_config = config
                self.nargs = dict(zip(self.arg_names, args, strict=False))
                ret = self.fn(*args, **kwargs, **config.all_kwargs())
                self.nargs = None
                return ret
        ret = orig(self, *args, **kwargs)
        if len(self.configs) > 1 and hasattr(self, "best_config"):
            self.cache[_bucket_key(self, args, kwargs)] = self.best_config
        return ret

    return type("Autotuner", (autotuner_cls,), {"__call__": __call__})


def _gemm_tuned(module):
    """A stand-in for v4's ``gemm_tuned`` with its leading parameters, defined in ``module``."""

    def gemm_tuned(
        A,
        B,
        out,
        C=None,
        bias=None,
        alpha=1.0,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        dynamic_scheduler=False,
        split_k=1,
        config=None,
    ):
        return config

    gemm_tuned.__module__ = module
    return gemm_tuned


def _grid(config_cls):
    return [
        config_cls(
            config=GemmConfig(
                tile_m=m,
                tile_n=n,
                cluster_m=cm,
                cluster_n=cn,
                is_dynamic_persistent=clc,
                use_tma_gather=tma,
            )
        )
        for (m, n, (cm, cn)), clc, tma in itertools.product(
            [(128, 128, (1, 2)), (256, 256, (2, 1)), (128, 256, (1, 2))],
            (True, False),
            (True, False),
        )
    ]


def _v4_grid(config_cls):
    """``get_all_configs()`` order with sonic-moe v4's reduced SM100 space.

    Other arches come first (here two SM90 entries); the SM100 part is v4
    ``functional/__init__.py``'s ``_fast_sm100_configs``: no 64-wide tiles, no 1x1 clusters.
    """
    sm90 = [GemmConfig(tile_n=n, pingpong=True, device_capacity=9) for n in (128, 192)]
    tile_mn_cluster = (
        [(128, n, (1, 2)) for n in (128, 160, 192, 256)]
        + [(128, n, (2, 1)) for n in (128, 160, 192, 256)]
        + [(256, n, (2, 1)) for n in (128, 160, 192, 256)]
        + [(256, 512, (2, 1))]
    )
    sm100 = [
        GemmConfig(
            tile_m=m,
            tile_n=n,
            cluster_m=cm,
            cluster_n=cn,
            swap_ab=swap,
            is_dynamic_persistent=clc,
            use_tma_gather=tma,
        )
        for (m, n, (cm, cn)), swap, clc, tma in itertools.product(
            tile_mn_cluster, (False, True), (True, False), (True, False)
        )
    ]
    return [config_cls(config=c) for c in sm90 + sm100]


@pytest.fixture(name="v4", params=["real", "copy"])
def fixture_v4(request, isolated_kernel_modules, monkeypatch):
    if request.param == "real":
        module, loaded = _real_autotuner_module()
        autotuner_cls, config_cls = module.Autotuner, module.AutotuneConfig
    else:
        module = types.ModuleType(f"{PACKAGE}.quack.autotuner")
        module._gpu_warmup = lambda duration_ms=200: None
        autotuner_cls, config_cls = _CopyAutotuner, _CopyAutotuneConfig
        loaded = {module.__name__: module}
    monkeypatch.setattr(
        autotune_cache, "_gpu_identity", lambda: {"gpu_name": "NVIDIA B200"}
    )
    monkeypatch.setattr(autotune_profiles, "_gpu_name", lambda: "NVIDIA B200")
    hidden = {
        k: None
        for k in sys.modules
        if _is_sonic_module(k) and not k.startswith("axolotl.")
    }
    interface = types.ModuleType(f"{PACKAGE}.quack.gemm_interface")
    pruned_for = []

    def prune(configs, named_args, **kwargs):
        # v4 prune_invalid_gemm_configs reads the device off A, a positional argument
        args = named_args | kwargs
        pruned_for.append(tuple(args["A"].shape))
        gather = args.get("A_idx") is not None
        configs = [c for c in configs if c.kwargs["config"].device_capacity == 10]
        return [c for c in configs if gather or not c.kwargs["config"].use_tma_gather]

    def make(sonic_wrapper=True, grid=_grid):
        cls = _with_sonic_m_buckets(autotuner_cls) if sonic_wrapper else autotuner_cls
        cls.__module__ = f"{PACKAGE}.quack.autotuner"
        tuner = cls(
            _gemm_tuned(interface.__name__),
            ["dynamic_scheduler", "split_k"],
            grid(config_cls),
            prune_configs_by={"early_config_prune": prune},
        )
        benched = []

        def _bench(*args, config, **meta):
            benched.append(config)
            inner = config.kwargs["config"]
            return [1000.0 / (inner.tile_m * inner.tile_n * inner.cluster_m)] * 3

        tuner._bench = _bench
        tuner.benched = benched
        interface.gemm_tuned = tuner
        return tuner

    with patch.dict(sys.modules, {**hidden, **loaded, interface.__name__: interface}):
        yield SimpleNamespace(make=make, pruned_for=pruned_for, kind=request.param)


def _t(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, device="meta", dtype=dtype)


def down(tuner, rows, n=5120, k=2560):
    """Varlen-M ``gemm_tuned`` the way v4's ``gemm()`` calls it: A, B, out positional."""
    return tuner(
        _t(rows, k),
        _t(8, k, n),
        _t(rows, n),
        C=None,
        bias=None,
        alpha=1.0,
        cu_seqlens_m=_t(9, dtype=torch.int32),
        A_idx=None,
        dynamic_scheduler=False,
        split_k=1,
    )


def _fields(config):
    return (config.tile_m, config.tile_n, config.cluster_m, config.cluster_n)


def test_no_sweep_picks_through_sonic_m_buckets(v4):
    """The B200 lane's failure: `AttributeError: 'Autotuner' object has no attribute 'nargs'`."""
    tuner = v4.make()
    assert quack_autotune_policy.install_quack_key_policy("pow2", tune=False) == 1
    # one row count per sonic-moe M bucket (8x wide): each misses it and prunes for itself
    for rows in (300, 600, 5000, 40_000):
        assert _fields(down(tuner, rows)) == (256, 256, 2, 1)
        assert v4.pruned_for[-1] == (rows, 2560)
    # a hit in sonic-moe's bucket reuses the pick without pruning, then leaves nargs None
    assert _fields(down(tuner, 700)) == (256, 256, 2, 1)
    assert v4.pruned_for[-1] == (40_000, 2560)
    assert tuner.nargs is None
    narrow = tuner(
        _t(900, 5120),
        _t(8, 5120, 128),
        _t(900, 128),
        cu_seqlens_m=_t(9, dtype=torch.int32),
        dynamic_scheduler=False,
        split_k=1,
    )
    # the narrow rule's (128, 64, 1, 1) is not in this grid; the policy adds it
    assert _fields(narrow) == (128, 64, 1, 1)
    assert v4.pruned_for[-1] == (900, 5120)
    assert tuner.benched == []


def test_pow2_buckets_read_this_calls_shapes(v4):
    """Without sonic-moe's wrapper the policy's own buckets serve a second M: one sweep."""
    tuner = v4.make(sonic_wrapper=False)
    assert quack_autotune_policy.install_quack_key_policy("pow2", tune=True) == 1
    first = down(tuner, 600_000)
    swept = len(tuner.benched)
    assert swept > 0
    assert down(tuner, 720_000) == first
    assert len(tuner.benched) == swept
    (bucket,) = [k for k in tuner.cache if k[-1] == "axolotl_bucket=pow2"]
    assert (1048576, 2560) in bucket


def _profile_fields(config):
    names = ("tile_m", "tile_n", "cluster_m", "cluster_n", "is_dynamic_persistent")
    names += ("use_tma_gather", "swap_ab")
    return {n: getattr(config.kwargs["config"], n) for n in names}


def _has(configs, wanted):
    return any(
        config.kwargs["config"].device_capacity == 10
        and all(getattr(config.kwargs["config"], k) == v for k, v in wanted.items())
        for config in configs
    )


@pytest.mark.parametrize(
    "kernel", ["gemm_tuned", "gemm_gated_tuned", "gemm_dgated_tuned"]
)
def test_every_rule_pick_is_listed(kernel):
    def m(*shape):
        return torch.empty(shape, device="meta")

    calls = [
        {"A": m(4096, 64), "B": m(64, 4096), "out": m(4096, 4096)},
        {"A": m(4096, 64), "B": m(8, 64, 4096), "out": m(4096, 4096), "cu_seqlens_m": m(9)},
        {"A": m(131072, 32), "B": m(8, 32, 4096), "out": m(131072, 4096), "cu_seqlens_m": m(9)},
        {"A": m(32, 131072), "B": m(131072, 4096), "out": m(8, 32, 4096), "cu_seqlens_k": m(9)},
        {"A": m(2048, 131072), "B": m(131072, 32), "out": m(8, 2048, 32), "cu_seqlens_k": m(9)},
        {"A": m(16384, 4096), "B": m(8, 4096, 32), "out": m(131072, 32), "cu_seqlens_m": m(9)},
        {"A": m(600, 5120), "B": m(8, 5120, 5120), "out": m(600, 5120), "cu_seqlens_m": m(9)},
    ]  # fmt: skip
    listed = quack_autotune_policy._rule_configs(kernel)
    for call in calls:
        for gather in (None, m(600)):
            fields = quack_autotune_policy.heuristic_fields(
                kernel, {**call, "A_idx": gather}
            )
            assert fields in listed


def test_measured_configs_fill_the_v4_sm100_gaps(v4):
    tuner = v4.make(grid=_v4_grid)
    before = list(tuner.configs)
    wanted = quack_autotune_policy._rule_configs("gemm_tuned") + [
        c
        for p in B200_SONICMOE_PROFILES
        if p["kernel"] == "gemm_tuned"
        for c in p["configs"]
    ]
    missing = [w for w in wanted if not _has(before, w)]
    assert missing  # the rank-r and narrow configs, as on the B200 lane

    added = quack_autotune_policy.add_measured_configs(tuner)
    assert added == len(tuner.configs) - len(before) > 0
    assert tuner.configs[: len(before)] == before
    new = tuner.configs[len(before) :]
    assert {c.kwargs["config"].device_capacity for c in new} == {10}
    assert all(type(c) is type(before[0]) for c in new)
    assert all(_has(tuner.configs, w) for w in wanted)
    assert quack_autotune_policy.add_measured_configs(tuner) == 0

    other = v4.make(grid=_v4_grid)
    other.fn.__name__ = "gemm_symmetric_tuned"
    assert quack_autotune_policy.add_measured_configs(other) == 0


def test_rank_r_rule_without_a_sweep_on_v4_candidates(v4):
    tuner = v4.make(grid=_v4_grid)
    quack_autotune_policy.install_quack_key_policy("pow2", tune=False)
    picked = tuner(
        _t(32, 131072),
        _t(131072, 4096),
        _t(8, 32, 4096),
        cu_seqlens_k=_t(9, dtype=torch.int32),
        dynamic_scheduler=False,
        split_k=1,
    )
    assert (picked.tile_m, picked.tile_n, picked.cluster_m, picked.cluster_n) == (
        256, 64, 2, 1,
    )  # fmt: skip
    assert (
        picked.swap_ab and picked.is_dynamic_persistent and picked.device_capacity == 10
    )
    assert tuner.benched == []


def test_builtin_rank_r_profile_sweeps_its_measured_configs(v4):
    tuner = v4.make(sonic_wrapper=False, grid=_v4_grid)
    autotune_profiles.apply_autotune_profiles(default_quack_profiles(None))
    quack_autotune_policy.install_quack_key_policy("pow2", tune=True)
    tuner(
        _t(32, 131072),
        _t(131072, 4096),
        _t(8, 32, 4096),
        cu_seqlens_k=_t(9, dtype=torch.int32),
        dynamic_scheduler=False,
        split_k=1,
    )
    (profile,) = [
        p for p in B200_SONICMOE_PROFILES if p["match"].get("out.dim-2") == {"le": 128}
    ]
    assert [_profile_fields(c) for c in tuner.benched] == profile["configs"]


@pytest.mark.parametrize("sonic_wrapper", [False, True])
def test_cache_file_seeds_the_next_run(v4, tmp_path, sonic_wrapper):
    """quack 0.6.4 keys hold shape tuples and dtypes, which the file stores as lists and str."""
    tuner = v4.make(sonic_wrapper=sonic_wrapper, grid=_v4_grid)
    autotune_cache.install_timing_capture()
    quack_autotune_policy.install_quack_key_policy("pow2", tune=True)
    winner = down(tuner, 600_000)
    assert tuner.benched
    path = str(tmp_path / "b200.json")
    quack_path = autotune_cache.quack_cache_path(path)
    autotune_cache.AutotuneCacheCallback(path, sonicmoe=True).on_save(None, None, None)

    fresh = v4.make(sonic_wrapper=sonic_wrapper, grid=_v4_grid)
    autotune_cache.install_timing_capture()
    assert autotune_cache.load_quack_cache(quack_path) == 1
    quack_autotune_policy.install_quack_key_policy("pow2", tune=True)
    assert down(fresh, 700_000) == winner
    assert fresh.benched == []
