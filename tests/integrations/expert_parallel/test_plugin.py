"""Tests for the Expert-Parallel (DeepEP) integration."""

import os
import queue as queue_mod
import socket
import time
from datetime import timedelta
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from axolotl.integrations.expert_parallel import (
    ExpertParallelArgs,
    ExpertParallelPlugin,
    experts_fn,
)
from axolotl.integrations.expert_parallel.experts_fn import (
    EXPERT_PARALLEL,
    REGISTRY,
    register_all,
)
from axolotl.integrations.expert_parallel.plugin import (
    DEPRECATED_EXPERTS_IMPLEMENTATIONS,
    expert_shard_axis,
)
from axolotl.integrations.expert_parallel.shard import (
    _detect_experts_modules,
    _slice_expert_lora_param,
    ep_adapter_load_local_shard,
    shard_expert_weights,
)


def _build_qwen3moe_block(num_experts: int = 16, top_k: int = 4):
    from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    cfg = Qwen3MoeConfig(
        hidden_size=512,
        moe_intermediate_size=1024,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
    )
    return Qwen3MoeSparseMoeBlock(cfg)


# --------------------------------------------------------------------------- #
# Args validation
# --------------------------------------------------------------------------- #


class TestExpertParallelArgs:
    def test_defaults(self):
        a = ExpertParallelArgs()
        assert a.expert_parallel_size == 1
        assert a.expert_parallel_backend == "auto"
        assert a.expert_parallel_fallback_on_unsupported is True

    def test_invalid_size(self):
        with pytest.raises(ValueError):
            ExpertParallelArgs(expert_parallel_size=0)

    def test_invalid_token_capacity(self):
        with pytest.raises(ValueError):
            ExpertParallelArgs(expert_parallel_token_capacity=0)

    def test_token_capacity_none_and_positive(self):
        assert ExpertParallelArgs().expert_parallel_token_capacity is None
        assert (
            ExpertParallelArgs(
                expert_parallel_token_capacity=1024
            ).expert_parallel_token_capacity
            == 1024
        )


class TestLocalImplementationInference:
    """Plugin records the user's local implementation before wrapping it."""

    def _infer(self, **cfg_kwargs):
        from types import SimpleNamespace

        return ExpertParallelPlugin._infer_local_implementation(
            SimpleNamespace(**cfg_kwargs)
        )

    def test_use_scattermoe_picks_scattermoe(self):
        assert self._infer(use_scattermoe=True) == "scattermoe"

    def test_experts_implementation_scattermoe_alone_does_NOT_pick_scattermoe(self):
        # use_scattermoe is the source of truth; bare experts_implementation=scattermoe
        # without the master flag falls through to the default implementation.
        assert self._infer(experts_implementation="scattermoe") == "grouped_mm"

    def test_use_scattermoe_overrides_experts_implementation_eager(self):
        # If kernels validator hasn't run yet, use_scattermoe still wins.
        assert (
            self._infer(use_scattermoe=True, experts_implementation="eager")
            == "scattermoe"
        )

    @pytest.mark.parametrize(
        "name", ["grouped_mm", "batched_mm", "deepgemm", "eager", "my_custom"]
    )
    def test_experts_implementation_passes_through(self, name):
        assert self._infer(experts_implementation=name) == name

    @pytest.mark.parametrize("name", [None, EXPERT_PARALLEL])
    def test_default_picks_grouped_mm(self, name):
        assert self._infer(experts_implementation=name) == "grouped_mm"

    def test_use_sonicmoe_picks_sonicmoe(self):
        assert self._infer(use_sonicmoe=True) == "sonicmoe"


class TestDeprecatedCompositeNames:
    @pytest.fixture
    def warnings(self, monkeypatch):
        import axolotl.integrations.expert_parallel.plugin as plugin_mod

        seen = []
        monkeypatch.setattr(plugin_mod.LOG, "warning", seen.append)
        return seen

    @staticmethod
    def _migrate(**kw):
        from types import SimpleNamespace

        cfg = SimpleNamespace(**{"expert_parallel_backend": "auto", **kw})
        ExpertParallelPlugin._migrate_deprecated_experts_implementation(cfg)
        return cfg

    @pytest.mark.parametrize(
        "name,local,flag",
        [
            ("deep_ep", "eager", None),
            ("deep_ep_grouped_mm", "grouped_mm", None),
            ("deep_ep_scattermoe", "scattermoe", "use_scattermoe"),
            ("deep_ep_sonicmoe", "sonicmoe", "use_sonicmoe"),
            ("torch_ep_eager", "eager", None),
            ("torch_ep_grouped_mm", "grouped_mm", None),
            ("torch_ep_scattermoe", "scattermoe", "use_scattermoe"),
            ("torch_ep_sonicmoe", "sonicmoe", "use_sonicmoe"),
        ],
    )
    def test_maps_to_local_keeping_backend(self, warnings, name, local, flag):
        assert DEPRECATED_EXPERTS_IMPLEMENTATIONS[name] == local
        cfg = self._migrate(experts_implementation=name)
        assert cfg.experts_implementation == local
        # the prefix never picked the backend, so `auto` keeps resolving by availability
        assert cfg.expert_parallel_backend == "auto"
        assert len(warnings) == 1 and "deprecated" in warnings[0]
        if flag:
            assert getattr(cfg, flag) is True
            assert f"{flag}: true" in warnings[0]
            assert ExpertParallelPlugin._infer_local_implementation(cfg) == local
        else:
            assert f"experts_implementation: {local}" in warnings[0]
            assert ExpertParallelPlugin._infer_local_implementation(cfg) == local

    def test_explicit_backend_kept(self, warnings):
        cfg = self._migrate(
            experts_implementation="deep_ep_grouped_mm", expert_parallel_backend="torch"
        )
        assert cfg.experts_implementation == "grouped_mm"
        assert cfg.expert_parallel_backend == "torch"
        assert len(warnings) == 1

    def test_existing_kernel_flag_wins(self, warnings):
        cfg = self._migrate(
            experts_implementation="deep_ep_sonicmoe", use_scattermoe=True
        )
        assert not getattr(cfg, "use_sonicmoe", False)
        assert ExpertParallelPlugin._infer_local_implementation(cfg) == "scattermoe"

    @pytest.mark.parametrize("name", [None, "grouped_mm", EXPERT_PARALLEL])
    def test_current_names_untouched(self, warnings, name):
        cfg = self._migrate(experts_implementation=name)
        assert cfg.experts_implementation == name
        assert cfg.expert_parallel_backend == "auto"
        assert not warnings


class TestKernelsValidation:
    @staticmethod
    def _validated(name, monkeypatch):
        import axolotl.integrations.kernels.args as kargs

        seen = []
        monkeypatch.setattr(kargs.LOG, "warning", seen.append)
        data = kargs.KernelsArgs.check_experts_implementation(
            {"experts_implementation": name}
        )
        return data["experts_implementation"], seen

    @pytest.mark.parametrize(
        "name",
        [
            EXPERT_PARALLEL,
            "batched_mm",
            *DEPRECATED_EXPERTS_IMPLEMENTATIONS,
        ],
    )
    def test_accepted(self, name, monkeypatch):
        assert self._validated(name, monkeypatch) == (name, [])

    def test_deepgemm_rejected(self):
        import axolotl.integrations.kernels.args as kargs

        with pytest.raises(ValueError, match="no backward"):
            kargs.KernelsArgs.check_experts_implementation(
                {"experts_implementation": "deepgemm"}
            )
        with pytest.raises(ValueError, match="no backward"):
            ExpertParallelPlugin._check_local_implementation("deepgemm")

    def test_registered_custom_name_accepted(self, monkeypatch):
        from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

        ALL_EXPERTS_FUNCTIONS.register("_test_registered_impl", lambda *a: None)
        try:
            assert self._validated("_test_registered_impl", monkeypatch) == (
                "_test_registered_impl",
                [],
            )
        finally:
            ALL_EXPERTS_FUNCTIONS._global_mapping.pop("_test_registered_impl", None)

    def test_ep_defers_unknown_name_to_plugin(self, monkeypatch):
        import axolotl.integrations.kernels.args as kargs

        monkeypatch.setattr(kargs.LOG, "warning", lambda *a: None)
        data = kargs.KernelsArgs.check_experts_implementation(
            {"experts_implementation": "registered_later", "expert_parallel_size": 2}
        )
        assert data["experts_implementation"] == "registered_later"

    @pytest.mark.parametrize(
        "name,flag",
        [
            ("deep_ep_scattermoe", "use_scattermoe"),
            ("torch_ep_sonicmoe", "use_sonicmoe"),
        ],
    )
    def test_kernel_composite_sets_flag(self, name, flag, monkeypatch):
        import axolotl.integrations.kernels.args as kargs

        monkeypatch.setattr(kargs.LOG, "warning", lambda *a: None)
        data = kargs.KernelsArgs.check_experts_implementation(
            {"experts_implementation": name}
        )
        assert data[flag] is True
        assert data["experts_implementation"] == name

    def test_unknown_name_rejected(self, monkeypatch):
        name, seen = self._validated("not_an_impl", monkeypatch)
        assert name == "eager"
        assert "not recognized" in seen[0]

    def test_plugin_rejects_unregistered_local(self):
        with pytest.raises(ValueError, match="not registered"):
            ExpertParallelPlugin._check_local_implementation("not_an_impl")
        for name in ("eager", "scattermoe", "sonicmoe", "grouped_mm", "batched_mm"):
            ExpertParallelPlugin._check_local_implementation(name)


class TestKernelFastpathPredicates:
    @staticmethod
    def _module(impl):
        from types import SimpleNamespace

        return SimpleNamespace(
            config=SimpleNamespace(_experts_implementation=impl),
            gate_up_proj=object(),
            num_experts=4,
        )

    @pytest.fixture(autouse=True)
    def _restore_local(self):
        yield
        experts_fn.set_local_implementation("grouped_mm")

    @pytest.mark.parametrize(
        "impl,local,scatter,sonic",
        [
            (EXPERT_PARALLEL, "scattermoe", True, False),
            (EXPERT_PARALLEL, "sonicmoe", False, True),
            (EXPERT_PARALLEL, "grouped_mm", False, False),
            ("scattermoe", "grouped_mm", True, False),
            ("sonicmoe", "grouped_mm", False, True),
            ("grouped_mm", "scattermoe", False, False),
        ],
    )
    def test_engages_on_effective_local(self, impl, local, scatter, sonic):
        from axolotl.integrations.kernels.libs.scattermoe_lora.experts_lora_fastpath import (
            _is_scattermoe_experts,
        )
        from axolotl.integrations.kernels.libs.sonicmoe.experts_lora_fastpath import (
            _is_sonicmoe_experts,
        )

        experts_fn.set_local_implementation(local)
        assert _is_scattermoe_experts(self._module(impl)) is scatter
        assert _is_sonicmoe_experts(self._module(impl)) is sonic


class TestSonicmoeEPPadding:
    @pytest.mark.parametrize("num_recv,padded", [(5, 1024), (1024, 1024), (1500, 2048)])
    def test_pads_to_pow2_with_sentinel_rows(self, monkeypatch, num_recv, padded):
        from types import SimpleNamespace

        import axolotl.integrations.kernels.libs.sonicmoe.experts as sonic

        seen = {}

        def fake_forward(module, x, idx, w, pairs=None):
            seen.update(x=x, idx=idx, w=w)
            return x * 2

        monkeypatch.setattr(sonic, "_sonicmoe_forward", fake_forward)
        module = SimpleNamespace(num_experts=4, num_experts_global=8, training=True)
        x = torch.randn(num_recv, 8)
        idx = torch.randint(0, 5, (num_recv, 2))
        w = torch.rand(num_recv, 2)
        out = sonic.sonicmoe_experts_forward_with_lora(module, x, idx, w)
        assert torch.equal(out, x * 2)
        assert seen["x"].shape[0] == padded
        assert (seen["idx"][num_recv:] == 4).all()
        assert (seen["w"][num_recv:] == 0).all()

    def test_not_ep_sharded_is_unpadded(self, monkeypatch):
        from types import SimpleNamespace

        import axolotl.integrations.kernels.libs.sonicmoe.experts as sonic

        seen = {}
        monkeypatch.setattr(
            sonic, "_sonicmoe_forward", lambda m, x, i, w: seen.setdefault("x", x)
        )
        x = torch.randn(5, 8)
        sonic.sonicmoe_experts_forward_with_lora(
            SimpleNamespace(num_experts=4), x, torch.zeros(5, 2), torch.rand(5, 2)
        )
        assert seen["x"] is x


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #


class TestRegistration:
    def test_single_registered_name(self):
        assert set(REGISTRY) == {EXPERT_PARALLEL}

    def test_register_all_idempotent(self):
        from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

        register_all()
        register_all()  # should not error
        assert (
            ALL_EXPERTS_FUNCTIONS.get_interface(EXPERT_PARALLEL, None)
            is REGISTRY[EXPERT_PARALLEL]
        )

    def test_whitelist_patch_accepts_expert_parallel(self):
        from transformers.modeling_utils import PreTrainedModel

        register_all()
        m = PreTrainedModel.__new__(PreTrainedModel)
        m.config = type("_C", (), {"_experts_implementation": EXPERT_PARALLEL})()
        assert (
            PreTrainedModel.get_correct_experts_implementation(m, EXPERT_PARALLEL)
            == EXPERT_PARALLEL
        )

    def test_whitelist_patch_rejects_garbage(self):
        from transformers.modeling_utils import PreTrainedModel

        register_all()
        m = PreTrainedModel.__new__(PreTrainedModel)
        m.config = type("_C", (), {"_experts_implementation": "garbage"})()
        with pytest.raises(ValueError):
            PreTrainedModel.get_correct_experts_implementation(m, "garbage")


# --------------------------------------------------------------------------- #
# Module detection
# --------------------------------------------------------------------------- #


class TestExpertModuleDetection:
    def test_detects_qwen3moe_experts(self):
        block = _build_qwen3moe_block()
        found = list(_detect_experts_modules(block))
        assert len(found) == 1
        name, module = found[0]
        assert module is block.experts
        assert module.gate_up_proj.dim() == 3
        assert module.down_proj.dim() == 3

    def test_skips_non_3d_modules(self):
        # A regular linear layer should not be detected as Experts
        m = torch.nn.Linear(8, 8)
        m.gate_up_proj = m.weight  # 2D, doesn't match
        m.down_proj = m.weight
        found = list(_detect_experts_modules(m))
        assert len(found) == 0


class _FakeExperts(torch.nn.Module):
    def __init__(self, num_experts=4, hidden=8):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(
            torch.randn(num_experts, 2 * hidden, hidden)
        )
        self.down_proj = torch.nn.Parameter(torch.randn(num_experts, hidden, hidden))

    def forward(self, x):
        return x


class _TopkRecorder(torch.nn.Module):
    """Asks the registry about ``topk`` from inside its own forward."""

    def __init__(self):
        super().__init__()
        self.seen: list = []

    def forward(self, x):
        import axolotl.monkeypatch.selective_checkpointing as sac

        self.seen.append(sac.registered_save_policy(torch.ops.aten.topk.default, {}))
        return x


class _FakeMoeBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = _TopkRecorder()
        self.experts = _FakeExperts()

    def forward(self, x):
        return self.experts(self.gate(x))


class _FakeLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _TopkRecorder()
        self.mlp = _FakeMoeBlock()

    def forward(self, x):
        return self.mlp(self.self_attn(x))


class TestCheckpointSaveScoping:
    @pytest.fixture(autouse=True)
    def _clean_registry(self):
        import axolotl.monkeypatch.selective_checkpointing as sac

        sac.clear_registered_saves()
        yield
        sac.clear_registered_saves()

    @staticmethod
    def _model(n_layers=2):
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([_FakeLayer() for _ in range(n_layers)])
        model.forward = lambda x: [layer(x) for layer in model.layers][-1]
        return model

    def test_topk_scoped_to_moe_block(self):
        from torch.utils.checkpoint import CheckpointPolicy

        import axolotl.monkeypatch.selective_checkpointing as sac
        from axolotl.integrations.expert_parallel.plugin import ExpertParallelPlugin

        model = self._model()
        blocks = ExpertParallelPlugin._routing_blocks(model)
        assert blocks == [layer.mlp for layer in model.layers]

        ExpertParallelPlugin._register_checkpoint_saves(
            SimpleNamespace(expert_parallel_save_dispatch=False), model
        )
        # the host counts are dispatched inside the MoE block too: every save is confined
        assert not sac._MANDATORY_SAVES.ops
        (scope,) = sac._MANDATORY_SAVES.scoped
        assert scope.saves.ops == {
            "aten::topk",
            "axolotl::ep_to_host",
            "optmoe::peer_count_to_host",
        }
        assert sac._confined_scope() == blocks
        model.forward(torch.zeros(2, 8))
        for layer in model.layers:
            assert layer.self_attn.seen == [None]
            assert layer.mlp.gate.seen == [CheckpointPolicy.MUST_SAVE]

    def test_falls_back_to_global_without_a_block(self):
        import axolotl.monkeypatch.selective_checkpointing as sac
        from axolotl.integrations.expert_parallel.plugin import ExpertParallelPlugin

        model = torch.nn.Module()
        model.experts = _FakeExperts()
        assert ExpertParallelPlugin._routing_blocks(model) == []
        for m in (model, None):
            sac.clear_registered_saves()
            ExpertParallelPlugin._register_checkpoint_saves(
                SimpleNamespace(expert_parallel_save_dispatch=False), m
            )
            assert "aten::topk" in sac._MANDATORY_SAVES.ops
            assert not sac._MANDATORY_SAVES.scoped

    def test_routing_block_skips_peft_param_wrapper(self):
        from axolotl.integrations.expert_parallel.plugin import ExpertParallelPlugin

        class _Wrapper(torch.nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base_layer = base

        model = self._model(1)
        block = model.layers[0].mlp
        block.experts = _Wrapper(block.experts)
        with patch(
            "axolotl.integrations.expert_parallel.shard._is_param_wrapper",
            lambda m: isinstance(m, _Wrapper),
        ):
            assert ExpertParallelPlugin._routing_blocks(model) == [block]


# --------------------------------------------------------------------------- #
# Sharding (single-rank == no-op)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("rank", [0, 1])
def test_sharding_marks_experts_parallel(fake_ep_sharder, rank):
    model = torch.nn.Module()
    model.experts = torch.nn.Module()
    model.experts.gate_up_proj = torch.nn.Parameter(torch.randn(4, 8, 4))
    model.experts.down_proj = torch.nn.Parameter(torch.randn(4, 4, 4))
    model.experts.num_experts = 4
    model.experts._is_expert_parallel = False
    model.dense = torch.nn.Linear(4, 4)
    original = model.experts.gate_up_proj.detach().clone()
    assert fake_ep_sharder(model, rank) == 1
    assert model.experts._is_expert_parallel is True
    assert model.experts.num_experts == model.experts.num_local_experts == 2
    torch.testing.assert_close(
        model.experts.gate_up_proj, original[rank * 2 : (rank + 1) * 2]
    )
    assert not getattr(model.dense, "_is_expert_parallel", False)


class TestShardingSingleRank:
    """At world_size=1, sharding is a no-op."""

    def setup_method(self):
        if not dist.is_initialized():
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29555")
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            dist.init_process_group(backend="gloo", rank=0, world_size=1)

    def teardown_method(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def test_no_op_at_world_size_1(self):
        block = _build_qwen3moe_block(num_experts=16)
        original_shape = tuple(block.experts.gate_up_proj.shape)
        n = shard_expert_weights(block, dist.group.WORLD)
        assert n == 0
        assert tuple(block.experts.gate_up_proj.shape) == original_shape
        assert not block.experts._is_expert_parallel

    def test_none_group_no_op(self):
        block = _build_qwen3moe_block(num_experts=16)
        n = shard_expert_weights(block, None)
        assert n == 0
        assert not block.experts._is_expert_parallel


# --------------------------------------------------------------------------- #
# Plugin lifecycle (no DeepEP needed for these)
# --------------------------------------------------------------------------- #


class TestPluginLifecycle:
    def test_get_input_args(self):
        plugin = ExpertParallelPlugin()
        assert (
            plugin.get_input_args()
            == "axolotl.integrations.expert_parallel.ExpertParallelArgs"
        )

    def _ep_cfg(self, **kw):
        from types import SimpleNamespace

        defaults = dict(
            expert_parallel_size=2,
            expert_parallel_backend="deep_ep",
            expert_parallel_fallback_on_unsupported=True,
            experts_implementation=None,
        )
        defaults.update(kw)
        return SimpleNamespace(**defaults)

    @pytest.fixture
    def _restore_ep_state(self):
        yield
        experts_fn.set_backend(None)
        experts_fn.set_local_implementation("grouped_mm")

    @pytest.mark.skipif(find_spec("deep_ep") is None, reason="deep_ep not installed")
    @pytest.mark.parametrize(
        "extra,local",
        [
            ({}, "grouped_mm"),
            (
                {"use_scattermoe": True, "experts_implementation": "scattermoe"},
                "scattermoe",
            ),
            ({"experts_implementation": "eager"}, "eager"),
        ],
    )
    def test_pre_model_load_wraps_local(
        self, monkeypatch, _restore_ep_state, extra, local
    ):
        registered = _record_kernel_registration(monkeypatch, local)
        cfg = self._ep_cfg(**extra)
        ExpertParallelPlugin().pre_model_load(cfg)
        assert cfg.experts_implementation == EXPERT_PARALLEL
        assert experts_fn.get_backend() == "deep_ep"
        assert experts_fn.get_local_implementation() == local
        assert registered == ([local] if local in _KERNEL_REGISTRATIONS else [])

    def test_disabled_by_default(self):
        """expert_parallel_size=1 (default) means EP is off — pre_model_load no-ops."""
        cfg = self._ep_cfg(expert_parallel_size=1)
        ExpertParallelPlugin().pre_model_load(cfg)
        assert cfg.experts_implementation is None

    def test_pre_model_load_enabled_no_deep_ep_falls_back(self, monkeypatch):
        import axolotl.integrations.expert_parallel.plugin as plugin_mod

        monkeypatch.setattr(plugin_mod, "find_spec", lambda name: None)
        cfg = self._ep_cfg()
        ExpertParallelPlugin().pre_model_load(cfg)
        assert cfg.experts_implementation is None

    @pytest.mark.parametrize("world_size,expect_init", [("2", True), ("1", False)])
    def test_resolve_ep_group_inits_process_group_when_launched_multi_rank(
        self, monkeypatch, world_size, expect_init
    ):
        """Pure EP builds no mesh before model load, so ``_resolve_ep_group`` must create the
        process group itself; returning None there silently disables EP (full experts per rank)."""
        import axolotl.utils.distributed as dist_utils

        calls = []
        monkeypatch.setattr(dist, "is_initialized", lambda: False)
        monkeypatch.setattr(
            dist_utils, "init_distributed_state", lambda: calls.append(True)
        )
        monkeypatch.setenv("WORLD_SIZE", world_size)
        assert ExpertParallelPlugin._resolve_ep_group(self._ep_cfg()) is None
        assert bool(calls) is expect_init

    def test_pre_model_load_no_fallback_raises(self, monkeypatch):
        import axolotl.integrations.expert_parallel.plugin as plugin_mod

        monkeypatch.setattr(plugin_mod, "find_spec", lambda name: None)
        cfg = self._ep_cfg(expert_parallel_fallback_on_unsupported=False)
        with pytest.raises(ImportError):
            ExpertParallelPlugin().pre_model_load(cfg)


# --------------------------------------------------------------------------- #
# Mesh-axis topology — rank assignments for EP+FSDP composition.
#
# The 4-rank case (ep=2 × dp_shard=2) is what we'll actually run on a 4× A100
# box. Tested here in single-process by spawning gloo workers; no GPUs needed.
# --------------------------------------------------------------------------- #


def _ep_topology_worker(rank, world_size, ep_size, dp_shard_size, port, q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )

    try:
        from types import SimpleNamespace

        cfg = SimpleNamespace(
            expert_parallel_size=ep_size,
            dp_shard_size=dp_shard_size,
            tensor_parallel_size=1,
            context_parallel_size=1,
            fsdp_config={"fsdp_version": 2},
        )
        ep_group = ExpertParallelPlugin._resolve_ep_group(cfg)
        ep_ranks = sorted(dist.get_process_group_ranks(ep_group))
        # Also peek at the dp_shard slice if a 2D mesh was built.
        mesh = ExpertParallelPlugin._device_mesh
        dp_ranks = (
            sorted(dist.get_process_group_ranks(mesh["dp_shard"].get_group()))
            if mesh is not None and "dp_shard" in mesh.mesh_dim_names
            else None
        )
        q.put((rank, ep_ranks, dp_ranks))
    finally:
        dist.destroy_process_group()
        ExpertParallelPlugin._device_mesh = None


def _ep_resolve_twice_worker(rank, world_size, port, q):
    """Resolve the EP x dp_shard group twice before any Accelerator exists, as the optmoe
    backend does (expert sharding, then the runtime), and report whether accelerate's shared
    state was left untouched."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    try:
        from accelerate.state import AcceleratorState

        cfg = SimpleNamespace(
            expert_parallel_size=2,
            dp_shard_size=2,
            tensor_parallel_size=1,
            context_parallel_size=1,
            fsdp_config={"fsdp_version": 2},
        )
        try:
            first = ExpertParallelPlugin._resolve_ep_group(cfg)
            second = ExpertParallelPlugin._resolve_ep_group(cfg)
            q.put((rank, first is second, dict(AcceleratorState._shared_state), None))
        except Exception as e:  # noqa: BLE001
            q.put((rank, False, {}, f"{type(e).__name__}: {e}"))
    finally:
        dist.destroy_process_group()
        ExpertParallelPlugin._device_mesh = None


def _ep_topology_worker_expects_error(
    rank, world_size, ep_size, dp_shard_size, port, q
):
    """Variant that captures any ValueError from `_resolve_ep_group`.

    Module-level so `mp.get_context("spawn")` can pickle it.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    try:
        # Keep rank zero's store alive until every rank finishes initialization.
        dist.barrier()
        from types import SimpleNamespace

        cfg = SimpleNamespace(
            expert_parallel_size=ep_size,
            dp_shard_size=dp_shard_size,
            tensor_parallel_size=1,
            context_parallel_size=1,
            fsdp_config={"fsdp_version": 2},
        )
        err = None
        try:
            ExpertParallelPlugin._resolve_ep_group(cfg)
        except ValueError as e:
            err = str(e)
        q.put((rank, err))
    finally:
        dist.destroy_process_group()


def _ep_cp_topology_worker(rank, world_size, ep_size, cp_size, dp_shard_size, port, q):
    """EP × CP (× dp_shard) topology probe: returns this rank's ep / cp / dp_shard group members."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=120)
    )
    try:
        from types import SimpleNamespace

        cfg = SimpleNamespace(
            expert_parallel_size=ep_size,
            dp_shard_size=dp_shard_size,
            tensor_parallel_size=1,
            context_parallel_size=cp_size,
            fsdp_config={"fsdp_version": 2},
        )
        ep_group = ExpertParallelPlugin._resolve_ep_group(cfg)
        ep_ranks = sorted(dist.get_process_group_ranks(ep_group))
        cp_group = ExpertParallelPlugin._resolve_cp_group(cfg)
        cp_ranks = (
            sorted(dist.get_process_group_ranks(cp_group))
            if cp_group is not None
            else None
        )
        mesh = ExpertParallelPlugin._device_mesh
        dp_ranks = (
            sorted(dist.get_process_group_ranks(mesh["dp_shard"].get_group()))
            if mesh is not None and "dp_shard" in (mesh.mesh_dim_names or ())
            else None
        )
        q.put((rank, ep_ranks, cp_ranks, dp_ranks))
    finally:
        dist.destroy_process_group()
        ExpertParallelPlugin._device_mesh = None
        ExpertParallelPlugin._device_mesh = None


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _collect_worker_results(procs, q, world_size, timeout=120):
    """Collect one result per worker, bailing out early if a worker dies.

    A bare ``q.get(timeout=...)`` blocks the full timeout even after a worker has
    crashed without reporting; here we stop once all workers have exited so an
    infra failure surfaces as a clear assertion instead of a silent hang.
    """
    results = []
    deadline = time.monotonic() + timeout
    while len(results) < world_size and time.monotonic() < deadline:
        try:
            results.append(q.get(timeout=5))
        except queue_mod.Empty:
            if all(not p.is_alive() for p in procs):
                break
    for p in procs:
        p.join(timeout=20)
    exitcodes = [p.exitcode for p in procs]
    assert len(results) == world_size, (
        f"only {len(results)}/{world_size} workers reported; exitcodes={exitcodes}"
    )
    assert all(code == 0 for code in exitcodes), f"worker exitcodes={exitcodes}"
    return results


def _spawn_topology_check(world_size, ep_size, dp_shard_size):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _find_free_port()
    procs = [
        ctx.Process(
            target=_ep_topology_worker,
            args=(r, world_size, ep_size, dp_shard_size, port, q),
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results = [q.get(timeout=120) for _ in range(world_size)]
    for p in procs:
        p.join(timeout=20)
        assert p.exitcode == 0, f"worker exited with {p.exitcode}"
    return sorted(results, key=lambda r: r[0])


def _spawn_ep_cp_check(world_size, ep_size, cp_size, dp_shard_size=1):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _find_free_port()
    procs = [
        ctx.Process(
            target=_ep_cp_topology_worker,
            args=(r, world_size, ep_size, cp_size, dp_shard_size, port, q),
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    results = [q.get(timeout=120) for _ in range(world_size)]
    for p in procs:
        p.join(timeout=20)
        assert p.exitcode == 0, f"worker exited with {p.exitcode}"
    return sorted(results, key=lambda r: r[0])


@pytest.mark.distributed_cpu
class TestMeshTopology:
    """The 4-rank EP+FSDP composition rank assignments."""

    def test_world4_ep2_cp2_orthogonal(self):
        """world=4, ep=2 × cp=2: experts shard on `ep`, sequence on `cp`. The two axes must be
        orthogonal — every rank is in exactly one ep group and one cp group that intersect only at
        that rank, and the groups tile the 4 ranks. (DeepEP not required — pure group topology.)"""
        results = _spawn_ep_cp_check(world_size=4, ep_size=2, cp_size=2)
        ep = {r: tuple(e) for r, e, c, d in results}
        cp = {r: tuple(c) for r, e, c, d in results}
        for r in range(4):
            assert len(ep[r]) == 2 and len(cp[r]) == 2, (ep, cp)
            assert set(ep[r]) & set(cp[r]) == {r}, (
                r,
                ep,
                cp,
            )  # orthogonal: meet only at self
        assert len(set(ep.values())) == 2 and len(set(cp.values())) == 2, (ep, cp)
        # union of all ep groups (and cp groups) tiles the world
        assert set().union(*ep.values()) == {0, 1, 2, 3}
        assert set().union(*cp.values()) == {0, 1, 2, 3}

    def test_world4_ep2_dp2_orthogonal(self):
        """At world=4 with ep=2 and dp_shard=2, `ep` is the inner axis: EP groups are
        consecutive ranks ({0,1}, {2,3}, node-local) and dp_shard groups strided ({0,2}, {1,3}).
        """
        results = _spawn_topology_check(world_size=4, ep_size=2, dp_shard_size=2)
        # Build per-rank groupings from results.
        ep_groups_by_rank = {r: tuple(eps) for r, eps, _ in results}
        dp_groups_by_rank = {r: tuple(dps) for r, _, dps in results}

        # EP groups (consecutive): {0,1} and {2,3}
        assert ep_groups_by_rank[0] == (0, 1), ep_groups_by_rank
        assert ep_groups_by_rank[1] == (0, 1), ep_groups_by_rank
        assert ep_groups_by_rank[2] == (2, 3), ep_groups_by_rank
        assert ep_groups_by_rank[3] == (2, 3), ep_groups_by_rank

        # dp_shard groups (strided): {0,2} and {1,3}
        assert dp_groups_by_rank[0] == (0, 2), dp_groups_by_rank
        assert dp_groups_by_rank[1] == (1, 3), dp_groups_by_rank
        assert dp_groups_by_rank[2] == (0, 2), dp_groups_by_rank
        assert dp_groups_by_rank[3] == (1, 3), dp_groups_by_rank

    def test_world4_ep2_dp2_resolves_twice_without_accelerator(self):
        """The optmoe backend resolves the group for expert sharding and again for its runtime,
        both before the trainer's Accelerator: the second call reuses the first mesh and neither
        leaves half-initialized AcceleratorState behind (a later Accelerator() would then lack
        mixed_precision)."""
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = _find_free_port()
        procs = [
            ctx.Process(target=_ep_resolve_twice_worker, args=(r, 4, port, q))
            for r in range(4)
        ]
        for p in procs:
            p.start()
        results = _collect_worker_results(procs, q, 4)
        for rank, same, shared, err in results:
            assert err is None, (rank, err)
            assert same, rank
            assert shared == {}, (rank, sorted(shared))

    def test_world4_ep4_dp1_uses_world(self):
        """ep_size == world_size short-circuits to dist.group.WORLD."""
        results = _spawn_topology_check(world_size=4, ep_size=4, dp_shard_size=1)
        for rank, ep_ranks, dp_ranks in results:
            assert ep_ranks == [0, 1, 2, 3], (rank, ep_ranks)
            assert dp_ranks is None  # no 2D mesh built

    def _spawn_expects_error(self, ep_size, dp_shard_size, world_size=4):
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = _find_free_port()
        procs = [
            ctx.Process(
                target=_ep_topology_worker_expects_error,
                args=(r, world_size, ep_size, dp_shard_size, port, q),
            )
            for r in range(world_size)
        ]
        for p in procs:
            p.start()
        return _collect_worker_results(procs, q, world_size)

    def test_world4_ep2_dp1_invalid_product_raises(self):
        """ep<world without dp_shard filling the rest must raise (product mismatch)."""
        results = self._spawn_expects_error(ep_size=2, dp_shard_size=1)
        for rank, err in results:
            assert err is not None, f"rank {rank} did not raise; expected PLAN-001"
            assert "PLAN-001" in err, err

    def test_mesh_axis_product_mismatch_raises(self):
        """world=4 with dp_shard_size=8 fits neither the dense nor the legacy spelling."""
        results = self._spawn_expects_error(ep_size=2, dp_shard_size=8)
        for rank, err in results:
            assert err is not None, f"rank {rank} did not raise"
            assert "PLAN-001" in err, err


class TestExpertLoraSlicing:
    """Routed-expert LoRA must be sliced so each EP rank gets ITS OWN experts' adapter blocks, and the
    sliced shape must imply the TRUE LoRA rank ``r`` (= sliced_packed_dim // E_local), not ``r*ep_size``.

    The pure-EP bug left the adapter global-sized while the base was E_local, so
    ``_unwrap_experts_lora`` read ``rank = lora_A.shape[0] // E_local = r*ep_size`` and reshaped the
    adapter into a scrambled expert/rank layout (harmless only at step 0, where lora_B == 0). These are
    pure tensor-op checks of the slice math — no dist / FSDP / DeepEP / NVFP4 / model needed.
    """

    @pytest.mark.parametrize(
        "e_global,ep_size,r", [(8, 2, 2), (256, 8, 16), (16, 4, 3)]
    )
    def test_lora_A_slice_picks_local_experts(self, e_global, ep_size, r):
        # lora_A peft layout [E*r, in], expert-major: expert e owns rows [e*r:(e+1)*r]; tag rows = e.
        e_local, in_features = e_global // ep_size, 5
        full = torch.zeros(e_global * r, in_features)
        for e in range(e_global):
            full[e * r : (e + 1) * r] = float(e)
        for ep_rank in range(ep_size):
            start, end = ep_rank * e_local, (ep_rank + 1) * e_local
            lin = torch.nn.Linear(in_features, e_global * r, bias=False)
            lin.weight = torch.nn.Parameter(full.clone())
            assert _slice_expert_lora_param(lin, 0, e_global, start, end) == r
            sl = lin.weight.data
            # the implied rank from the SLICED shape is the true r (the bug would give r*ep_size)
            assert sl.shape[0] // e_local == r
            tags = sl.reshape(e_local, r, in_features)[:, 0, 0].long()
            assert torch.equal(tags, torch.arange(start, end))

    @pytest.mark.parametrize(
        "e_global,ep_size,r", [(8, 2, 2), (256, 8, 16), (16, 4, 3)]
    )
    def test_lora_B_slice_picks_local_experts(self, e_global, ep_size, r):
        # lora_B peft layout [out, r*E], rank-major [out, r, E]; tag column (k, e) = e.
        e_local, out_features = e_global // ep_size, 5
        full = torch.zeros(out_features, r, e_global)
        for e in range(e_global):
            full[:, :, e] = float(e)
        full = full.reshape(out_features, r * e_global)
        for ep_rank in range(ep_size):
            start, end = ep_rank * e_local, (ep_rank + 1) * e_local
            lin = torch.nn.Linear(e_global * r, out_features, bias=False)
            lin.weight = torch.nn.Parameter(full.clone())
            assert _slice_expert_lora_param(lin, 1, e_global, start, end) == r
            sl = lin.weight.data
            assert sl.shape[1] // e_local == r
            tags = sl.reshape(out_features, r, e_local)[0, 0, :].long()
            assert torch.equal(tags, torch.arange(start, end))

    @pytest.mark.parametrize(
        "e_global,ep_size,r", [(8, 2, 2), (256, 8, 16), (16, 4, 3)]
    )
    def test_forward_slice_picks_local_experts_and_true_rank(
        self, e_global, ep_size, r
    ):
        """The FORWARD-time slice (used by the ParamWrapper fastpath and the _unwrap fallback) keeps
        the adapter global and takes each rank's expert block at use time, reporting rank=r — NOT the
        r*ep_size that the un-sliced global adapter would imply (the actual pure-EP bug path)."""
        from types import SimpleNamespace

        from axolotl.integrations.kernels.libs.scattermoe_lora.experts import (
            _ep_local_expert_lora,
        )

        e_local, in_f, out_f = e_global // ep_size, 5, 7
        A = torch.zeros(e_global * r, in_f)
        for e in range(e_global):
            A[e * r : (e + 1) * r] = float(e)
        B = torch.zeros(out_f, r, e_global)
        for e in range(e_global):
            B[:, :, e] = float(e)
        B = B.reshape(out_f, r * e_global)
        for ep_rank in range(ep_size):
            offset = ep_rank * e_local
            experts = SimpleNamespace(
                num_experts=e_local,
                num_experts_global=e_global,
                local_expert_offset=offset,
            )
            a, b, n_local, rank = _ep_local_expert_lora(A, B, experts)
            assert n_local == e_local and rank == r
            assert torch.equal(
                a.reshape(e_local, r, in_f)[:, 0, 0].long(),
                torch.arange(offset, offset + e_local),
            )
            assert torch.equal(
                b.reshape(out_f, r, e_local)[0, 0, :].long(),
                torch.arange(offset, offset + e_local),
            )

    def test_forward_slice_noop_when_not_ep_sharded(self):
        from types import SimpleNamespace

        from axolotl.integrations.kernels.libs.scattermoe_lora.experts import (
            _ep_local_expert_lora,
        )

        a_in, b_in = torch.randn(8 * 2, 5), torch.randn(7, 2 * 8)
        experts = SimpleNamespace(
            num_experts=8, num_experts_global=8, local_expert_offset=0
        )
        a, b, n_local, rank = _ep_local_expert_lora(a_in, b_in, experts)
        assert n_local == 8 and rank == 2
        assert a is a_in and b is b_in  # no slice / copy when E_local == E_global

    def test_forward_slice_keeps_local_sized_factors(self):
        """An adapter applied after the EP slice is already E_local-sized; the wrapper's rank
        (not E_global) identifies it, and a flagged wrapper passes through regardless."""
        from types import SimpleNamespace

        from axolotl.integrations.kernels.libs.scattermoe_lora.experts import (
            _ep_local_expert_lora,
        )

        e_global, e_local, r = 8, 4, 8
        a_in, b_in = torch.randn(e_local * r, 5), torch.randn(7, r * e_local)
        experts = SimpleNamespace(
            num_experts=e_local, num_experts_global=e_global, local_expert_offset=4
        )
        wrapper = SimpleNamespace(r={"default": r}, active_adapters=["default"])
        a, b, n_local, rank = _ep_local_expert_lora(a_in, b_in, experts, wrapper)
        assert (a is a_in and b is b_in) and n_local == e_local and rank == r

        flagged = SimpleNamespace(_ep_lora_sharded=True)
        a, b, n_local, rank = _ep_local_expert_lora(a_in, b_in, experts, flagged)
        assert a is a_in and b is b_in and n_local == e_local

        # a global adapter is still cut to this rank's block when the wrapper gives the rank
        r_g = 2
        a_g, b_g = torch.randn(e_global * r_g, 5), torch.randn(7, r_g * e_global)
        wrapper = SimpleNamespace(r={"default": r_g}, active_adapters=["default"])
        a, b, n_local, rank = _ep_local_expert_lora(a_g, b_g, experts, wrapper)
        assert a.shape == (e_local * r_g, 5) and b.shape == (7, r_g * e_local)
        assert rank == r_g
        assert torch.equal(a, a_g[4 * r_g : 8 * r_g])

    def test_ranks_reconstruct_global_adapter(self):
        # All EP ranks' slices, concatenated on the expert axis, must rebuild the global adapter
        # (no expert dropped or duplicated).
        e_global, ep_size, r, in_features, out_features = 8, 2, 2, 5, 7
        e_local = e_global // ep_size
        A = torch.randn(e_global * r, in_features)
        B = torch.randn(out_features, r * e_global)
        a_pieces, b_pieces = [], []
        for ep_rank in range(ep_size):
            start, end = ep_rank * e_local, (ep_rank + 1) * e_local
            la = torch.nn.Linear(in_features, e_global * r, bias=False)
            la.weight = torch.nn.Parameter(A.clone())
            _slice_expert_lora_param(la, 0, e_global, start, end)
            a_pieces.append(la.weight.data)
            lb = torch.nn.Linear(e_global * r, out_features, bias=False)
            lb.weight = torch.nn.Parameter(B.clone())
            _slice_expert_lora_param(lb, 1, e_global, start, end)
            # rank-major [out, r, E_local] per rank -> stack on the expert axis
            b_pieces.append(lb.weight.data.reshape(out_features, r, e_local))
        assert torch.equal(torch.cat(a_pieces, dim=0), A)
        assert torch.equal(
            torch.cat(b_pieces, dim=2).reshape(out_features, r * e_global),
            B.reshape(out_features, r, e_global).reshape(out_features, r * e_global),
        )


class TestExpertAdapterLoadSharding:
    """The cpu_ram_efficient load reconstructs each rank's local FSDP shard of the routed-expert LoRA
    adapter from rank-0's broadcast GLOBAL (all-experts) adapter — the inverse of shard_expert_lora +
    the dp/cp FSDP sharding (``ep_adapter_load_local_shard``). The ep slice must be EXPERT-aware:
    lora_B's experts are the last axis of its ``[out, r, E]`` view (NOT contiguous in the flat ``r*E``
    dim), so a plain chunk on dim 1 would load a rank-component instead of this ep-group's experts.
    The 1-step e2e loss can't catch this (lora_B is zero-initialized — wrong zeros are still zeros); it
    only bites a non-zero / resumed adapter. Pure tensor-op checks — no dist / FSDP / model needed.
    """

    @pytest.mark.parametrize(
        "e_global,ep_size,dp_size,r", [(8, 2, 2, 2), (256, 4, 2, 16), (16, 2, 1, 3)]
    )
    def test_lora_A_load_shards_match_forward_slice(
        self, e_global, ep_size, dp_size, r
    ):
        from torch.distributed.tensor import Shard

        in_features, e_local = 5, e_global // ep_size
        # global lora_A [E_global*r, in], expert-major; expert e's row block tagged = e
        g = torch.zeros(e_global * r, in_features)
        for e in range(e_global):
            g[e * r : (e + 1) * r] = float(e)
        placements = (Shard(0),)  # FSDP shards dim 0
        for ep_coord in range(ep_size):
            shards = [
                ep_adapter_load_local_shard(
                    g, 0, e_global, ep_coord, ep_size, placements, dp_size, dp
                )
                for dp in range(dp_size)
            ]
            ep_full = torch.cat(shards, dim=0)  # gather this ep-group's dp shards
            # == the forward E_local slice shard_expert_lora produces for this ep-group
            start, end = ep_coord * e_local, (ep_coord + 1) * e_local
            la = torch.nn.Linear(in_features, e_global * r, bias=False)
            la.weight = torch.nn.Parameter(g.clone())
            _slice_expert_lora_param(la, 0, e_global, start, end)
            assert torch.equal(ep_full, la.weight.data)
            tags = ep_full.reshape(e_local, r, in_features)[:, 0, 0].long()
            assert torch.equal(tags, torch.arange(start, end))

    @pytest.mark.parametrize(
        "e_global,ep_size,dp_size,r", [(8, 2, 2, 2), (256, 4, 2, 16), (16, 2, 1, 3)]
    )
    def test_lora_B_load_shards_match_forward_slice(
        self, e_global, ep_size, dp_size, r
    ):
        from torch.distributed.tensor import Shard

        out_features, e_local = 6, e_global // ep_size
        # global lora_B [out, r*E] viewed [out, r, E]; column (k, e) tagged = e
        g = torch.zeros(out_features, r, e_global)
        for e in range(e_global):
            g[:, :, e] = float(e)
        g = g.reshape(out_features, r * e_global)
        placements = (
            Shard(0),
        )  # FSDP shards dim 0 (out); the ep slice is on the expert axis
        for ep_coord in range(ep_size):
            shards = [
                ep_adapter_load_local_shard(
                    g, 1, e_global, ep_coord, ep_size, placements, dp_size, dp
                )
                for dp in range(dp_size)
            ]
            ep_full = torch.cat(shards, dim=0)  # gather the dp (out) shards back
            start, end = ep_coord * e_local, (ep_coord + 1) * e_local
            lb = torch.nn.Linear(e_global * r, out_features, bias=False)
            lb.weight = torch.nn.Parameter(g.clone())
            _slice_expert_lora_param(lb, 1, e_global, start, end)
            assert torch.equal(ep_full, lb.weight.data)
            tags = ep_full.reshape(out_features, r, e_local)[0, 0, :].long()
            assert torch.equal(tags, torch.arange(start, end))

    def test_lora_B_plain_chunk_would_load_wrong_experts(self):
        # Documents the bug the expert-aware slice fixes: a naive chunk(ep_size, dim=1) loads a
        # rank-component (all experts of one r-slice), not this ep-group's experts.
        from torch.distributed.tensor import Shard

        e_global, ep_size, r, out = 8, 2, 2, 6
        g = torch.zeros(out, r, e_global)
        for e in range(e_global):
            g[:, :, e] = float(e)
        g = g.reshape(out, r * e_global)
        correct = ep_adapter_load_local_shard(
            g, 1, e_global, 1, ep_size, (Shard(0),), 1, 0
        )
        naive = g.chunk(ep_size, dim=1)[1]
        assert not torch.equal(correct, naive)
        e_local = e_global // ep_size
        # correct loads ep-group 1's experts {4,5,6,7}; the naive chunk would not
        got = set(correct.reshape(out, r, e_local)[0, 0, :].long().tolist())
        assert got == {4, 5, 6, 7}


class TestExpertShardAxis:
    """`expert_shard_axis` picks the non-ep mesh axis the routed experts FSDP-shard on under EP
    composition: dp_shard when present, else cp, else None (pure EP / no ep axis). Pure logic on the
    mesh dim names — no dist / mesh object needed."""

    @pytest.mark.parametrize(
        "dim_names,expected",
        [
            (("ep", "dp_shard"), "dp_shard"),  # EP × dp_shard
            (("ep", "cp"), "cp"),  # EP × cp
            (("ep", "dp_shard", "cp"), "dp_shard"),  # both -> dp_shard preferred
            (("ep",), None),  # pure EP at world_size: no secondary axis to pre-wrap on
            (("dp_shard", "cp"), None),  # no ep axis -> not an EP composition
            (("ep", "tp"), None),  # tp is not an expert-shard axis (EP×TP unsupported)
            ((), None),
            (None, None),
        ],
    )
    def test_axis_selection(self, dim_names, expected):
        assert expert_shard_axis(dim_names) == expected

    def test_dp_shard_preferred_over_cp_regardless_of_order(self):
        # order in the tuple must not change the dp_shard preference
        assert expert_shard_axis(("ep", "cp", "dp_shard")) == "dp_shard"
        assert expert_shard_axis(("ep", "dp_shard", "cp")) == "dp_shard"


class TestEpLoraSaveGating:
    """save_ep_lora_adapter must EP-gather the routed-expert adapter ONLY when it was physically
    sliced to E_local (EP×dp_shard/cp composition, where shard_expert_lora sets _ep_lora_sharded).
    Pure EP keeps the adapter global, so gathering would duplicate every expert ep_size times. This
    checks the discriminator the save relies on: shard_expert_lora flags + slices composition adapters,
    and a non-sharded wrapper carries no flag (so the save leaves it as-is)."""

    def _make_wrapper_model(self, e_global, ep_size, r, ep_rank=0):
        e_local = e_global // ep_size

        class _Experts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.num_experts_global = e_global
                self.num_local_experts = e_local
                self.local_expert_offset = ep_rank * e_local

        class ParamWrapper(
            torch.nn.Module
        ):  # name matches _is_param_wrapper's fallback check
            def __init__(self):
                super().__init__()
                self.base_layer = _Experts()
                self.lora_A = torch.nn.ModuleDict(
                    {"default": torch.nn.Linear(5, e_global * r, bias=False)}
                )
                self.lora_B = torch.nn.ModuleDict(
                    {"default": torch.nn.Linear(e_global * r, 7, bias=False)}
                )

        class _Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.wrapper = ParamWrapper()

        return _Model()

    def test_seeded_expert_lora_init_is_layout_independent(self):
        """The EP-sharded adapter must hold exactly the rows of the global draw for its experts."""
        import torch.nn as nn
        from peft import LoraConfig
        from peft.tuners.lora.layer import ParamWrapper

        from axolotl.loaders.adapter import reinit_lora_from_seed

        e_global, ep_size, r, hidden, inter = 8, 2, 4, 16, 12

        class Experts(nn.Module):
            def __init__(self, e):
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.zeros(e, hidden, 2 * inter))

            def forward(self, x):
                return x

        class Holder(nn.Module):
            def __init__(self, e):
                super().__init__()
                self.experts = Experts(e)

        def wrap(e):
            m = Holder(e)
            m.experts = ParamWrapper(
                m.experts,
                "default",
                parameter_name="gate_up_proj",
                config=LoraConfig(r=r, lora_alpha=8, lora_dropout=0.0),
                r=r,
                lora_alpha=8,
            )
            return m

        full = wrap(e_global)
        reinit_lora_from_seed(full, 7)
        a_full = full.experts.lora_A["default"].weight.detach().clone()
        assert a_full.shape[0] == e_global * r
        assert a_full.abs().sum() > 0

        e_local = e_global // ep_size
        for ep_rank in range(ep_size):
            local = wrap(e_local)
            local.experts.get_base_layer().num_experts_global = e_global
            local.experts.get_base_layer().local_expert_offset = ep_rank * e_local
            reinit_lora_from_seed(local, 7)
            a_local = local.experts.lora_A["default"].weight.detach()
            expect = a_full[ep_rank * e_local * r : (ep_rank + 1) * e_local * r]
            assert torch.equal(a_local, expect)

        other = wrap(e_global)
        reinit_lora_from_seed(other, 8)
        assert not torch.equal(other.experts.lora_A["default"].weight, a_full)

    def test_already_local_adapter_is_flagged_not_sliced(self):
        """PEFT sizes the adapter from the already EP-sliced weight (adapters load after
        post_model_build), so a local-sized adapter must only be flagged; re-slicing it as if
        global would halve it."""
        from axolotl.integrations.expert_parallel.shard import shard_expert_lora

        e_global, ep_size, r = 8, 2, 2
        e_local = e_global // ep_size
        m = self._make_wrapper_model(e_local, 1, r)
        m.wrapper.base_layer.num_experts_global = e_global
        m.wrapper.r = {"default": r}
        a_before = m.wrapper.lora_A["default"].weight.detach().clone()
        n = shard_expert_lora(m, ep_size)
        assert n == 2
        assert m.wrapper._ep_lora_sharded is True
        assert m.wrapper.lora_A["default"].weight.shape[0] == e_local * r
        assert m.wrapper.lora_B["default"].weight.shape[1] == r * e_local
        assert torch.equal(m.wrapper.lora_A["default"].weight, a_before)

    def test_composition_slice_sets_flag(self):
        from axolotl.integrations.expert_parallel.shard import shard_expert_lora

        e_global, ep_size, r = 8, 2, 2
        e_local = e_global // ep_size
        m = self._make_wrapper_model(e_global, ep_size, r)
        n = shard_expert_lora(m, ep_size)
        assert n == 2  # lora_A + lora_B sliced
        assert (
            m.wrapper._ep_lora_sharded is True
        )  # the gather discriminator the save reads
        # sliced to E_local: gather (ep_size copies) is what reconstructs E_global
        assert m.wrapper.lora_A["default"].weight.shape[0] == e_local * r
        assert m.wrapper.lora_B["default"].weight.shape[1] == r * e_local

    def test_pure_ep_wrapper_has_no_flag(self):
        # Pure EP never runs shard_expert_lora -> no _ep_lora_sharded -> save_ep_lora_adapter must NOT
        # EP-gather (the adapter is already global E_global).
        m = self._make_wrapper_model(8, 2, 2)
        assert getattr(m.wrapper, "_ep_lora_sharded", False) is False
        # ep_size == 1 is a no-op and never flags either
        from axolotl.integrations.expert_parallel.shard import shard_expert_lora

        assert shard_expert_lora(m, 1) == 0
        assert getattr(m.wrapper, "_ep_lora_sharded", False) is False


# --------------------------------------------------------------------------- #
# torch all-to-all backend: names, resolution, checkpointing hooks
# --------------------------------------------------------------------------- #


def _torch_ep_cfg(**kw):
    from types import SimpleNamespace

    defaults = dict(
        expert_parallel_size=2,
        expert_parallel_backend="torch",
        expert_parallel_fallback_on_unsupported=True,
        expert_parallel_save_dispatch=False,
        expert_parallel_token_capacity=None,
        experts_implementation=None,
        dp_shard_size=None,
        activation_checkpointing={"enabled": True},
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def _forbid_find_spec(monkeypatch):
    import axolotl.integrations.expert_parallel.plugin as plugin_mod

    def _fail(name):
        raise AssertionError(
            f"find_spec({name!r}) called for an explicit torch backend"
        )

    monkeypatch.setattr(plugin_mod, "find_spec", _fail)


def _fake_find_spec(monkeypatch, deep_ep_installed):
    import axolotl.integrations.expert_parallel.plugin as plugin_mod

    monkeypatch.setattr(
        plugin_mod,
        "find_spec",
        lambda name: object() if (deep_ep_installed and name == "deep_ep") else None,
    )


_KERNEL_REGISTRATIONS = {
    "scattermoe": "axolotl.integrations.kernels.libs.scattermoe_lora.experts.register_scattermoe_experts",
    "sonicmoe": "axolotl.integrations.kernels.libs.sonicmoe.experts.register_sonicmoe_experts",
}


def _record_kernel_registration(monkeypatch, local):
    """The real scattermoe/sonicmoe registration patches transformers' experts registries,
    PreTrainedModel and PEFT's ParamWrapper for the rest of the process."""
    registered = []
    if local in _KERNEL_REGISTRATIONS:
        monkeypatch.setattr(
            _KERNEL_REGISTRATIONS[local], lambda: registered.append(local)
        )
    return registered


class TestBackendResolution:
    def test_args_accept_backends(self):
        for backend in ("auto", "deep_ep", "torch"):
            assert (
                ExpertParallelArgs(
                    expert_parallel_backend=backend
                ).expert_parallel_backend
                == backend
            )
        with pytest.raises(ValueError):
            ExpertParallelArgs(expert_parallel_backend="nccl")
        assert ExpertParallelArgs().expert_parallel_save_dispatch is False

    @pytest.mark.parametrize(
        "installed,expected", [(True, "deep_ep"), (False, "torch")]
    )
    def test_auto(self, monkeypatch, installed, expected):
        _fake_find_spec(monkeypatch, installed)
        cfg = _torch_ep_cfg(expert_parallel_backend="auto")
        assert ExpertParallelPlugin._resolve_backend(cfg) == expected
        assert cfg.expert_parallel_backend == expected
        assert ExpertParallelPlugin._uses_torch_backend(
            _torch_ep_cfg(expert_parallel_backend="auto")
        ) is (expected == "torch")

    def test_explicit_torch_never_looks_for_deep_ep(self, monkeypatch):
        _forbid_find_spec(monkeypatch)
        cfg = _torch_ep_cfg()
        assert ExpertParallelPlugin._resolve_backend(cfg) == "torch"
        assert ExpertParallelPlugin._uses_torch_backend(cfg)

    def test_explicit_deep_ep_without_deep_ep(self, monkeypatch):
        _fake_find_spec(monkeypatch, False)
        cfg = _torch_ep_cfg(expert_parallel_backend="deep_ep")
        assert ExpertParallelPlugin._resolve_backend(cfg) is None
        cfg = _torch_ep_cfg(
            expert_parallel_backend="deep_ep",
            expert_parallel_fallback_on_unsupported=False,
        )
        with pytest.raises(ImportError):
            ExpertParallelPlugin._resolve_backend(cfg)

    @pytest.fixture
    def _restore_ep_state(self):
        yield
        experts_fn.set_backend(None)
        experts_fn.set_local_implementation("grouped_mm")

    @pytest.mark.parametrize(
        "extra,local",
        [
            ({}, "grouped_mm"),
            ({"experts_implementation": "eager"}, "eager"),
            ({"experts_implementation": "batched_mm"}, "batched_mm"),
            ({"experts_implementation": "torch_ep_eager"}, "eager"),
            ({"experts_implementation": "deep_ep"}, "eager"),
            ({"use_scattermoe": True}, "scattermoe"),
            ({"use_sonicmoe": True}, "sonicmoe"),
        ],
    )
    def test_pre_model_load_torch(self, monkeypatch, _restore_ep_state, extra, local):
        _forbid_find_spec(monkeypatch)
        registered = _record_kernel_registration(monkeypatch, local)
        cfg = _torch_ep_cfg(**extra)
        ExpertParallelPlugin().pre_model_load(cfg)
        assert cfg.experts_implementation == EXPERT_PARALLEL
        assert cfg.expert_parallel_backend == "torch"
        assert experts_fn.get_backend() == "torch"
        assert experts_fn.get_local_implementation() == local
        assert registered == ([local] if local in _KERNEL_REGISTRATIONS else [])

    def test_pre_model_load_rejects_unregistered_local(self, monkeypatch):
        _forbid_find_spec(monkeypatch)
        with pytest.raises(ValueError, match="not registered"):
            ExpertParallelPlugin().pre_model_load(
                _torch_ep_cfg(experts_implementation="not_an_impl")
            )

    def test_pre_model_load_auto_without_deep_ep_uses_torch(
        self, monkeypatch, _restore_ep_state
    ):
        _fake_find_spec(monkeypatch, False)
        cfg = _torch_ep_cfg(expert_parallel_backend="auto")
        ExpertParallelPlugin().pre_model_load(cfg)
        assert cfg.expert_parallel_backend == "torch"
        assert cfg.experts_implementation == EXPERT_PARALLEL
        assert experts_fn.get_local_implementation() == "grouped_mm"

    @pytest.mark.parametrize("name", ["deep_ep", "deep_ep_grouped_mm"])
    def test_deprecated_composite_keeps_auto_resolution(
        self, monkeypatch, _restore_ep_state, name
    ):
        # a deep_ep-prefixed name must not force deep_ep on a host without it
        _fake_find_spec(monkeypatch, False)
        cfg = _torch_ep_cfg(
            expert_parallel_backend="auto",
            experts_implementation=name,
            expert_parallel_fallback_on_unsupported=False,
        )
        ExpertParallelPlugin().pre_model_load(cfg)
        assert cfg.expert_parallel_backend == "torch"
        assert experts_fn.get_backend() == "torch"
        assert (
            experts_fn.get_local_implementation()
            == DEPRECATED_EXPERTS_IMPLEMENTATIONS[name]
        )

    def test_torch_ep_composite_keeps_auto_resolution(
        self, monkeypatch, _restore_ep_state
    ):
        # the validator saw `auto` -> deep_ep, so runtime must not switch to torch
        _fake_find_spec(monkeypatch, True)
        cfg = _torch_ep_cfg(
            expert_parallel_backend="auto", experts_implementation="torch_ep_grouped_mm"
        )
        ExpertParallelPlugin().pre_model_load(cfg)
        assert cfg.expert_parallel_backend == "deep_ep"
        assert experts_fn.get_local_implementation() == "grouped_mm"

    def test_pre_model_load_rejects_deepgemm(self, monkeypatch):
        _forbid_find_spec(monkeypatch)
        with pytest.raises(ValueError, match="no backward"):
            ExpertParallelPlugin().pre_model_load(
                _torch_ep_cfg(experts_implementation="deepgemm")
            )


class TestTorchBackendCheckpointHooks:
    @pytest.fixture(autouse=True)
    def _clean(self):
        from axolotl.integrations.expert_parallel.experts_fn import set_token_capacity
        from axolotl.integrations.expert_parallel.torch_dispatch import set_ep_group
        from axolotl.monkeypatch.selective_checkpointing import clear_registered_saves

        clear_registered_saves()
        yield
        clear_registered_saves()
        set_token_capacity(None)
        set_ep_group(None)
        experts_fn.set_backend(None)

    @staticmethod
    def _policy(op, **kwargs):
        from axolotl.monkeypatch.selective_checkpointing import registered_save_policy

        return registered_save_policy(op, kwargs)

    @pytest.mark.parametrize("save_dispatch", [True, False])
    def test_post_model_build_registers_saves(self, monkeypatch, save_dispatch):
        from torch.utils.checkpoint import CheckpointPolicy

        from axolotl.integrations.expert_parallel import torch_dispatch

        _forbid_find_spec(monkeypatch)
        cfg = _torch_ep_cfg(expert_parallel_save_dispatch=save_dispatch)
        ExpertParallelPlugin().post_model_build(cfg, _build_qwen3moe_block())

        assert self._policy(torch.ops.aten.topk.default) == CheckpointPolicy.MUST_SAVE
        assert (
            self._policy(torch.ops.axolotl.ep_to_host.default)
            == CheckpointPolicy.MUST_SAVE
        )
        # a shared `_to_copy` key would replay FSDP's forward-only casts into its slot
        assert (
            self._policy(torch.ops.aten._to_copy.default, device=torch.device("cpu"))
            is None
        )
        assert self._policy(torch.ops.aten.mm.default) is None
        expected = CheckpointPolicy.PREFER_SAVE if save_dispatch else None
        assert torch_dispatch.OPS_REGISTERED
        for op in (
            torch.ops.axolotl.ep_all_to_all_single.default,
            torch.ops.axolotl.ep_all_to_all_single_equal.default,
            torch.ops._c10d_functional.all_to_all_single.default,
        ):
            assert self._policy(op) == expected
        # the wait aliases the collective's storage, so it is never saved on its own
        assert self._policy(torch.ops._c10d_functional.wait_tensor.default) is None

    def test_post_model_build_single_process_warns_about_rank_not_layout(
        self, monkeypatch, caplog
    ):
        _forbid_find_spec(monkeypatch)
        cfg = _torch_ep_cfg(expert_parallel_size=2)
        with caplog.at_level("WARNING"):
            ExpertParallelPlugin().post_model_build(cfg, _build_qwen3moe_block())
        msg = "\n".join(r.getMessage() for r in caplog.records)
        assert "EP group of size 1" in msg
        assert "non-canonical" not in msg and "canonical" not in msg

    @pytest.mark.parametrize("chunks", [1, 3])
    def test_post_model_build_sets_dispatch_chunks(self, monkeypatch, chunks):
        from axolotl.integrations.expert_parallel import experts_fn

        _forbid_find_spec(monkeypatch)
        cfg = _torch_ep_cfg(expert_parallel_dispatch_chunks=chunks)
        try:
            ExpertParallelPlugin().post_model_build(cfg, _build_qwen3moe_block())
            assert experts_fn._DISPATCH_CHUNKS == chunks
        finally:
            experts_fn.set_dispatch_chunks(1)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)
            self.seen_kwargs = None

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            self.seen_kwargs = gradient_checkpointing_kwargs

    class _PeftLike(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base_model = base

        def get_base_model(self):
            return self.base_model

    @staticmethod
    def _has_policy(model) -> bool:
        return getattr(model.gradient_checkpointing_enable, "_axolotl_sac", False)

    def test_policy_installed_without_selective_checkpointing(self):
        model = self._Model()
        ExpertParallelPlugin().post_model_load(_torch_ep_cfg(), model)
        assert self._has_policy(model)
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": True}
        )
        assert model.seen_kwargs["use_reentrant"] is False
        assert callable(model.seen_kwargs["context_fn"])

    def test_policy_installed_on_peft_base_model(self):
        base = self._Model()
        ExpertParallelPlugin().post_model_load(_torch_ep_cfg(), self._PeftLike(base))
        assert self._has_policy(base)

    @pytest.mark.parametrize(
        "extra",
        [
            {"activation_checkpointing": {"enabled": False}},
            {
                "activation_checkpointing": {
                    "enabled": True,
                    "selective": {"save": ["attention"]},
                }
            },
            {"expert_parallel_backend": "deep_ep"},
            {"expert_parallel_size": 1},
        ],
    )
    def test_policy_not_installed(self, monkeypatch, extra):
        _fake_find_spec(monkeypatch, True)
        model = self._Model()
        ExpertParallelPlugin().post_model_load(_torch_ep_cfg(**extra), model)
        assert not self._has_policy(model)


class TestDdpIgnoreListMirroring:
    """`post_model_load` must find every EP-sharded expert param on the PEFT wrapper."""

    def _model_with_ignored_experts(self):
        from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

        cfg = Qwen3MoeConfig(
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=64,
            num_experts=4,
            num_experts_per_tok=2,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=256,
        )
        model = Qwen3MoeForCausalLM(cfg)
        experts = model.model.layers[0].mlp.experts
        names = [
            "model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.0.mlp.experts.down_proj",
        ]
        model._ddp_params_and_buffers_to_ignore = list(names)
        model._ep_ignored_params = [experts.gate_up_proj, experts.down_proj]
        return model

    def _wrap_with_expert_lora(self, model):
        from peft import LoraConfig, get_peft_model

        return get_peft_model(
            model,
            LoraConfig(
                r=4,
                lora_alpha=8,
                target_modules=["q_proj"],
                target_parameters=["experts.gate_up_proj", "experts.down_proj"],
            ),
        )

    def test_param_wrapper_names_resolved_by_identity(self):
        model = self._wrap_with_expert_lora(self._model_with_ignored_experts())
        from types import SimpleNamespace

        cfg = SimpleNamespace(
            expert_parallel_size=2,
            expert_parallel_backend="torch",
            activation_checkpointing={"enabled": False},
        )

        ExpertParallelPlugin().post_model_load(cfg, model)

        resolved = model._ddp_params_and_buffers_to_ignore
        names = {n for n, _ in model.named_parameters()}
        assert len(resolved) == 2
        assert all(n in names for n in resolved)
        assert all("base_layer" in n for n in resolved)

    def test_unresolvable_param_raises(self):
        model = self._wrap_with_expert_lora(self._model_with_ignored_experts())
        inner = model.get_base_model()
        inner._ep_ignored_params.append(torch.nn.Parameter(torch.zeros(1)))
        from types import SimpleNamespace

        cfg = SimpleNamespace(
            expert_parallel_size=2,
            expert_parallel_backend="torch",
            activation_checkpointing={"enabled": False},
        )

        with pytest.raises(RuntimeError, match="broadcast"):
            ExpertParallelPlugin().post_model_load(cfg, model)


class TestTransformersDistributionRejected:
    """The plugin owns expert sharding; transformers' own tp/ep plan must not run alongside it."""

    @pytest.fixture
    def _restore_ep_state(self):
        yield
        experts_fn.set_backend(None)
        experts_fn.set_local_implementation("grouped_mm")

    @pytest.mark.parametrize(
        "overrides",
        [
            {"distributed_config": {"enable_expert_parallel": True}},
            {"tp_plan": "auto"},
            {"tp_size": 2},
            {"device_mesh": object()},
        ],
    )
    def test_model_kwargs_handing_sharding_to_transformers_raise(
        self, monkeypatch, overrides
    ):
        _forbid_find_spec(monkeypatch)
        cfg = _torch_ep_cfg(overrides_of_model_kwargs=overrides)
        with pytest.raises(ValueError, match="model_kwargs"):
            ExpertParallelPlugin().pre_model_load(cfg)

    def test_unrelated_model_kwargs_pass(self, monkeypatch, _restore_ep_state):
        _forbid_find_spec(monkeypatch)
        cfg = _torch_ep_cfg(
            overrides_of_model_kwargs={"trust_remote_code": True, "tp_plan": None}
        )
        ExpertParallelPlugin().pre_model_load(cfg)
        assert cfg.experts_implementation == EXPERT_PARALLEL

    def test_model_loaded_with_transformers_ep_raises(self):
        from types import SimpleNamespace

        model = SimpleNamespace(
            config=SimpleNamespace(
                distributed_config=SimpleNamespace(enable_expert_parallel=True)
            )
        )
        with pytest.raises(ValueError, match="enable_expert_parallel"):
            ExpertParallelPlugin._reject_transformers_distributed_model(model)

    def test_model_loaded_with_transformers_tp_raises(self):
        from types import SimpleNamespace

        model = SimpleNamespace(config=SimpleNamespace(), _tp_size=2)
        with pytest.raises(ValueError, match="tp_size=2"):
            ExpertParallelPlugin._reject_transformers_distributed_model(model)

    def test_plain_model_passes(self):
        from types import SimpleNamespace

        model = SimpleNamespace(
            config=SimpleNamespace(distributed_config=None), _tp_size=None
        )
        ExpertParallelPlugin._reject_transformers_distributed_model(model)
