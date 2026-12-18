"""The hub kernel registry and the kernels a config selects."""

import subprocess
import sys

import pytest

pytest.importorskip("kernels")

from axolotl.utils import hub_kernels  # noqa: E402
from axolotl.utils.hub_kernels import (  # noqa: E402
    CAUSAL_CONV1D,
    DEEP_GEMM,
    FLA_MAMBA_SSM,
    SONIC_MOE,
    TREE_ATTENTION_FALLBACK,
    TRL_TREE_ATTENTION,
    TRL_TREE_ATTENTION_SM100,
    HubKernel,
    KernelOp,
    KernelRequest,
    ModelFacts,
    config_kernels,
    effective_attention,
    model_facts,
    op_artifacts,
    select_ops,
)

PLUGIN = "axolotl.integrations.kernels.KernelsPlugin"
ASYNC_GRPO = {"rl": "grpo", "trl": {"async_prefetch": True}}


@pytest.fixture(autouse=True)
def _default_pins():
    yield
    hub_kernels.set_config_pins(None)
    hub_kernels._entry_point_pins.cache_clear()


def _entry_points(monkeypatch, **pins):
    import importlib.metadata
    from types import SimpleNamespace

    points = [
        SimpleNamespace(name=name, value=f"pkg{i}:PIN", load=lambda value=value: value)
        for i, (name, value) in enumerate(
            (name.rstrip("_").replace("_", "-"), value) for name, value in pins.items()
        )
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group: points if group == hub_kernels.PIN_ENTRY_POINT_GROUP else [],
    )
    hub_kernels._entry_point_pins.cache_clear()


@pytest.mark.parametrize(
    "value, expected",
    [
        ("me/deep-gemm@fix", HubKernel("me/deep-gemm", revision="fix")),
        (
            {"repo_id": "me/deep-gemm", "version": 3},
            HubKernel("me/deep-gemm", version=3),
        ),
        (HubKernel("me/deep-gemm", version=3), HubKernel("me/deep-gemm", version=3)),
    ],
)
def test_parse_pin(value, expected):
    assert hub_kernels.parse_pin(value) == expected


@pytest.mark.parametrize(
    "value",
    ["me/deep-gemm", "deep-gemm@v2", "me/deep-gemm@", {"repo": "me/x"}, 3],
)
def test_parse_pin_rejects(value):
    with pytest.raises(ValueError):
        hub_kernels.parse_pin(value)


def test_parse_pin_rejects_version_and_revision_together():
    with pytest.raises(ValueError, match="exactly one"):
        hub_kernels.parse_pin({"repo_id": "me/x", "version": 1, "revision": "a"})


def test_unknown_pin_name_lists_the_known_ones():
    with pytest.raises(ValueError, match="flash-attn2.*known pins: sonic-moe"):
        hub_kernels.set_config_pins({"flash-attn2": "me/fa2@v9"})


def test_pin_precedence_is_config_then_entry_point_then_default(monkeypatch):
    assert hub_kernels.kernel_pin("deep-gemm") == DEEP_GEMM
    _entry_points(monkeypatch, deep_gemm="ep/deep-gemm@a", mamba_ssm="ep/ssm@b")
    assert hub_kernels.kernel_pin("deep-gemm").repo_id == "ep/deep-gemm"
    hub_kernels.set_config_pins({"deep-gemm": "cfg/deep-gemm@c"})
    assert hub_kernels.kernel_pin("deep-gemm") == HubKernel(
        "cfg/deep-gemm", revision="c"
    )
    assert hub_kernels.kernel_pin("mamba-ssm").repo_id == "ep/ssm"
    assert hub_kernels.kernel_pin("causal-conv1d") == CAUSAL_CONV1D
    hub_kernels.set_config_pins(None)
    assert hub_kernels.kernel_pin("deep-gemm").repo_id == "ep/deep-gemm"


def test_entry_point_pin_errors_name_the_entry_point(monkeypatch):
    _entry_points(monkeypatch, flash_attn2="me/fa2@v9")
    with pytest.raises(ValueError, match="entry point pkg0:PIN: unknown"):
        hub_kernels.kernel_pin("deep-gemm")


def test_entry_points_that_disagree_fail(monkeypatch):
    _entry_points(monkeypatch, deep_gemm="a/deep-gemm@a", deep_gemm_="b/deep-gemm@b")
    with pytest.raises(ValueError, match="already pinned to a/deep-gemm@a"):
        hub_kernels.kernel_pin("deep-gemm")


def test_only_a_replaced_pin_is_put_on_the_trust_allowlist():
    assert hub_kernels.pin_load_kwargs("causal-conv1d") == {"version": 2}
    assert hub_kernels.pin_load_kwargs("deep-gemm") == {"revision": "v2"}
    hub_kernels.set_config_pins({"deep-gemm": "my-org/deep-gemm@mine"})
    assert hub_kernels.pin_load_kwargs("deep-gemm") == {
        "revision": "mine",
        "trust_remote_code": ["my-org/deep-gemm"],
    }
    assert hub_kernels.pin_load_kwargs("causal-conv1d") == {"version": 2}


def test_config_pins_reach_the_plan():
    hub_kernels.set_config_pins(
        {
            "sonic-moe": "me/sonic-moe@fix",
            "tree-attention-fallback": {"repo_id": "me/fa2", "version": 9},
        }
    )
    cfg = {"plugins": [PLUGIN], "use_sonicmoe": True, **ASYNC_GRPO}
    kernels = [r.kernel for r in config_kernels(cfg, capability="sm_90")]
    assert HubKernel("me/sonic-moe", revision="fix") in kernels
    assert HubKernel("me/fa2", version=9) in kernels
    assert SONIC_MOE not in kernels and TREE_ATTENTION_FALLBACK not in kernels
    assert hub_kernels.lazy_kernels()["sonic-moe"].repo_id == "me/sonic-moe"


VLLM_FA3 = "kernels-community/vllm-flash-attn3"


def _kernels(requests):
    return [request.kernel for request in requests]


def _ops(cfg, **kwargs):
    return [(op.op, op.impl) for op in select_ops(cfg, **kwargs)]


def test_import_is_light():
    code = (
        "import sys, axolotl\n"
        "before = set(sys.modules)\n"
        "import axolotl.utils.hub_kernels\n"
        "heavy = {'torch', 'transformers', 'kernels', 'trl', 'peft', 'triton'}\n"
        "print(sorted(m for m in set(sys.modules) - before"
        " if m.split('.')[0] in heavy))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_ref_and_load_kwargs():
    assert HubKernel("org/k", version=3).ref == "v3"
    assert HubKernel("org/k", version=3).load_kwargs == {"version": 3}
    assert HubKernel("org/k", revision="ep-support").ref == "ep-support"
    assert HubKernel("org/k", revision="ep-support").load_kwargs == {
        "revision": "ep-support"
    }


@pytest.mark.parametrize("kwargs", [{}, {"version": 1, "revision": "main"}])
def test_exactly_one_pin(kwargs):
    with pytest.raises(ValueError, match="exactly one"):
        HubKernel("org/k", **kwargs)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("sm80", "sm_80"),
        ("sm_89", "sm_89"),
        ("SM100", "sm_100"),
        ("sm120", "sm_120"),
        ("9.0", "sm_90"),
        ("10.3", "sm_103"),
        ("ampere", "sm_80"),
        ("ada", "sm_89"),
        ("hopper", "sm_90"),
        ("blackwell", "sm_100"),
        ("blackwell-rtx", "sm_120"),
        ("", None),
        (None, None),
    ],
)
def test_parse_target_gpu(value, expected):
    assert hub_kernels.parse_target_gpu(value) == expected


def test_parse_target_gpu_rejects_unknown():
    with pytest.raises(ValueError, match="unknown GPU"):
        hub_kernels.parse_target_gpu("h100")


def test_capability_tuple():
    assert hub_kernels.capability_tuple("sm_90") == (9, 0)
    assert hub_kernels.capability_tuple("sm_103") == (10, 3)
    assert hub_kernels.capability_tuple("sm_120") > (10, 0)
    assert hub_kernels.capability_tuple(None) is None
    with pytest.raises(ValueError, match="not a compute capability"):
        hub_kernels.capability_tuple("hopper")


def test_attention_kernel_follows_transformers():
    from transformers.modeling_flash_attention_utils import (
        FLASH_ATTN_KERNEL_FALLBACK,
        FLASH_ATTN_KERNEL_VERSIONS,
    )

    for name, repo_id in FLASH_ATTN_KERNEL_FALLBACK.items():
        assert hub_kernels.attention_kernel(name) == HubKernel(
            repo_id, version=FLASH_ATTN_KERNEL_VERSIONS[repo_id]
        )


@pytest.mark.parametrize(
    "attn, expected",
    [
        ("sdpa", None),
        ("sage", None),
        (None, None),
        ("org/name@some-branch", HubKernel("org/name", revision="some-branch")),
        ("org/name@some-branch:layer", HubKernel("org/name", revision="some-branch")),
        ("org/unlisted", HubKernel("org/unlisted", version=1)),
    ],
)
def test_attention_kernel_paths(attn, expected):
    assert hub_kernels.attention_kernel(attn) == expected


def test_model_facts():
    assert model_facts(None) == ModelFacts()
    assert model_facts("no_such_model") == ModelFacts(model_type="no_such_model")
    assert model_facts("llama") == ModelFacts(model_type="llama")

    mamba = model_facts("mamba2")
    assert mamba.has_causal_conv
    assert mamba.compatible_flash_implementations is None

    gpt_oss = model_facts("gpt_oss")
    assert not gpt_oss.has_causal_conv
    assert gpt_oss.compatible_flash_implementations[0] == VLLM_FA3
    assert "flash_attention_4" in gpt_oss.compatible_flash_implementations


def test_model_facts_reads_the_declaring_class():
    facts = model_facts("minimax_m3_vl")
    assert facts.compatible_flash_implementations == ("MiniMaxAI/msa",)


@pytest.mark.parametrize(
    "compatible, requested, expected",
    [
        (None, "flash_attention_2", "flash_attention_2"),
        ((VLLM_FA3, "flash_attention_4"), "flash_attention_2", VLLM_FA3),
        ((VLLM_FA3, "flash_attention_4"), "flash_attention_3", VLLM_FA3),
        ((VLLM_FA3, "flash_attention_4"), "flash_attention_4", "flash_attention_4"),
        ((VLLM_FA3, "flash_attention_4"), "sdpa", "sdpa"),
        ((VLLM_FA3, "flash_attention_4"), None, None),
        (("flash_attention_4",), "kernels-community/flash-attn2", "flash_attention_4"),
        (("MiniMaxAI/msa",), "flash_attention_2", "MiniMaxAI/msa"),
        # nothing ships a cuda build, so transformers takes the first entry
        (("kernels-community/aiter-flash-attn",), "flash_attention_2", None),
    ],
)
def test_effective_attention(compatible, requested, expected):
    facts = ModelFacts("m", compatible_flash_implementations=compatible)
    if expected is None and requested is not None:
        expected = compatible[0]
    assert effective_attention(requested, facts) == expected


def test_effective_attention_skips_kernels_without_a_cuda_build():
    facts = ModelFacts(
        "m",
        compatible_flash_implementations=(
            "kernels-community/metal-flash-sdpa",
            VLLM_FA3,
        ),
    )
    assert effective_attention("flash_attention_2", facts) == VLLM_FA3
    assert (
        effective_attention("flash_attention_2", facts, device="mps")
        == "kernels-community/metal-flash-sdpa"
    )


def test_gpt_oss_flash_attention_2_plans_the_model_kernel():
    cfg = {"attn_implementation": "flash_attention_2"}
    model, validation = config_kernels(cfg, model=model_facts("gpt_oss"))
    assert model.kernel == hub_kernels.attention_kernel(VLLM_FA3)
    assert model.op == "attention"
    assert model.required
    # the config validator still loads the requested kernel on the target
    assert validation.kernel == hub_kernels.attention_kernel("flash_attention_2")
    assert validation.op == "attention"
    assert validation.required
    assert _ops(cfg, model=model_facts("gpt_oss")) == [("attention", VLLM_FA3)]


@pytest.mark.parametrize(
    ("requested", "package"),
    [("flash_attention_2", "flash-attn"), ("flash_attention_3", "flash-attn-3")],
)
def test_flash_package_on_the_target_replaces_the_validation_kernel(requested, package):
    cfg = {"attn_implementation": requested}
    facts = model_facts("minimax_m3_vl")
    assert len(config_kernels(cfg, model=facts)) == 2
    assert len(config_kernels(cfg, model=facts, packages={"torch"})) == 2
    (request,) = config_kernels(cfg, model=facts, packages={package})
    assert request.kernel == HubKernel("MiniMaxAI/msa", version=1)


def test_unrewritten_flash_request_plans_one_kernel():
    cfg = {"attn_implementation": "flash_attention_2"}
    (op,) = hub_kernels.select_ops(cfg, model=model_facts("llama"))
    assert op.requested is None
    (request,) = config_kernels(cfg, model=model_facts("llama"))
    assert request.kernel == hub_kernels.attention_kernel("flash_attention_2")


def test_model_kernel_outside_kernels_community():
    cfg = {"attn_implementation": "flash_attention_2"}
    model, _validation = config_kernels(cfg, model=model_facts("minimax_m3_vl"))
    assert model.kernel == HubKernel("MiniMaxAI/msa", version=1)


def test_op_artifacts_apply_the_rewrite_to_a_requested_impl():
    facts = ModelFacts("m", compatible_flash_implementations=(VLLM_FA3,))
    (request,) = op_artifacts(KernelOp("attention", "flash_attention_2"), model=facts)
    assert request.kernel.repo_id == VLLM_FA3


def test_lazy_kernels_pin_sonic_moe():
    lazy = hub_kernels.lazy_kernels()
    assert lazy["sonic-moe"] == SONIC_MOE
    assert lazy["deep-gemm"].ref == DEEP_GEMM.ref


def test_sonic_moe_matches_the_plugin_entry(monkeypatch):
    pytest.importorskip("triton")
    from transformers.integrations.hub_kernels import _HUB_KERNEL_MAPPING

    from axolotl.integrations.kernels.plugin import _fix_sonicmoe_hub_version

    monkeypatch.setitem(_HUB_KERNEL_MAPPING, "sonic-moe", {"repo_id": "x/y"})
    assert _fix_sonicmoe_hub_version()
    assert _HUB_KERNEL_MAPPING["sonic-moe"] == {
        "repo_id": "kernels-community/sonic-moe",
        "revision": "ep-support",
    }

    hub_kernels.set_config_pins({"sonic-moe": "me/sonic-moe@fix"})
    assert _fix_sonicmoe_hub_version()
    assert _HUB_KERNEL_MAPPING["sonic-moe"] == {
        "repo_id": "me/sonic-moe",
        "revision": "fix",
    }


def test_kernelize_kernels_are_pinned_layer_repos():
    kernels = hub_kernels.kernelize_kernels()
    assert kernels
    assert len(set(kernels)) == len(kernels)
    assert all(kernel.repo_id.count("/") == 1 for kernel in kernels)


def test_plain_config_needs_no_kernels():
    assert select_ops({"base_model": "org/model"}) == []
    assert config_kernels({"base_model": "org/model"}) == []


def test_attention_without_a_hub_kernel_is_an_op_with_no_artifacts():
    cfg = {"attn_implementation": "sdpa"}
    assert select_ops(cfg) == [KernelOp("attention", "sdpa")]
    assert config_kernels(cfg) == []


def test_flash_attention_2():
    (request,) = config_kernels({"attn_implementation": "flash_attention_2"})
    assert request.kernel == hub_kernels.attention_kernel("flash_attention_2")
    assert request.required


@pytest.mark.parametrize(
    "capability, op, expected",
    [
        (
            "sm_90",
            KernelOp("tree_attention", "flash_attention_3", ("flash_attention_2",)),
            [TRL_TREE_ATTENTION, TREE_ATTENTION_FALLBACK],
        ),
        (
            "sm_100",
            KernelOp("tree_attention", "flash_attention_4", ("flash_attention_2",)),
            [TRL_TREE_ATTENTION_SM100, TREE_ATTENTION_FALLBACK],
        ),
        (
            None,
            KernelOp(
                "tree_attention",
                "flash_attention_3",
                ("flash_attention_4", "flash_attention_2"),
            ),
            [TRL_TREE_ATTENTION, TRL_TREE_ATTENTION_SM100, TREE_ATTENTION_FALLBACK],
        ),
    ],
)
def test_grpo_tree_attention_by_gpu(capability, op, expected):
    assert select_ops(ASYNC_GRPO, capability=capability) == [op]
    requests = config_kernels(ASYNC_GRPO, capability=capability)
    assert _kernels(requests) == expected
    assert not any(request.required for request in requests)


@pytest.mark.parametrize("capability", ["sm_90", "sm_100", "sm_120"])
def test_trl_loads_the_planned_tree_attention_kernel(monkeypatch, capability):
    """The plan's TRL pins are a copy; run TRL's loader to prove they agree."""
    trainer = pytest.importorskip("trl.trainer.async_grpo_trainer")
    import inspect

    import kernels
    import torch

    loader = inspect.unwrap(trainer._flash_attn)
    if loader.__module__ != trainer.__name__:
        pytest.skip("TRL's kernel loader is patched in this process")
    calls = []
    monkeypatch.setattr(
        kernels, "get_kernel", lambda repo_id, **kw: calls.append((repo_id, kw))
    )
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *args: hub_kernels.capability_tuple(capability),
    )
    loader()

    (op,) = select_ops(ASYNC_GRPO, capability=capability)
    planned = op_artifacts(op, capability=capability)[0].kernel
    assert calls == [(planned.repo_id, planned.load_kwargs)]


@pytest.mark.parametrize("rl", ["grpo", "gdpo"])
def test_async_grpo_and_gdpo_plan_tree_attention(rl):
    cfg = {"rl": rl, "trl": {"async_prefetch": True}}
    assert _ops(cfg, capability="sm_90") == [("tree_attention", "flash_attention_3")]


@pytest.mark.parametrize("rl", ["grpo", "gdpo"])
@pytest.mark.parametrize("trl", [None, {}, {"async_prefetch": False}])
def test_sync_grpo_and_gdpo_plan_no_tree_attention(rl, trl):
    assert select_ops({"rl": rl, "trl": trl}, capability="sm_90") == []


@pytest.mark.parametrize("ebft", [None, {}, {"mode": "structured"}])
def test_async_structured_ebft_plans_tree_attention(ebft):
    cfg = {"rl": "ebft", "ebft": ebft, "trl": {"async_prefetch": True}}
    assert _ops(cfg, capability="sm_90") == [("tree_attention", "flash_attention_3")]


@pytest.mark.parametrize(
    "cfg",
    [
        {"rl": "ebft", "ebft": {"mode": "strided"}, "trl": {"async_prefetch": True}},
        {"rl": "ebft", "ebft": {"mode": "structured"}},
    ],
)
def test_other_ebft_plans_no_tree_attention(cfg):
    assert _ops(cfg, capability="sm_90") == []


def test_async_prefetch_without_grpo_plans_no_tree_attention():
    assert select_ops({"rl": "dpo", "trl": {"async_prefetch": True}}) == []


@pytest.mark.parametrize(
    "capability, nvfp4, fp8",
    [
        ("sm_80", "marlin", "triton"),
        ("sm_90", "marlin", "deepgemm"),
        ("sm_100", "deepgemm", "deepgemm"),
        (None, "deepgemm", "deepgemm"),
    ],
)
def test_kernels_plugin(monkeypatch, capability, nvfp4, fp8):
    layer = HubKernel("kernels-community/fla", version=3)
    monkeypatch.setattr(hub_kernels, "kernelize_kernels", lambda **_: [layer])
    cfg = {"plugins": [PLUGIN], "use_sonicmoe": True, "use_kernels": True}
    assert _ops(cfg, capability=capability) == [
        ("experts", "sonicmoe"),
        ("expert_gemm_nvfp4", nvfp4),
        ("expert_gemm_fp8", fp8),
        ("layer_kernelize", "transformers"),
    ]
    requests = {r.kernel: r for r in config_kernels(cfg, capability=capability)}
    assert requests[SONIC_MOE].required
    assert not requests[layer].required
    assert (DEEP_GEMM in requests) is (fp8 == "deepgemm")
    if DEEP_GEMM in requests:
        assert not requests[DEEP_GEMM].required


@pytest.mark.parametrize(
    "impl, kernel", [("sonicmoe", SONIC_MOE), ("deepgemm", DEEP_GEMM)]
)
def test_experts_implementation_without_the_plugin(impl, kernel):
    cfg = {"experts_implementation": impl}
    assert _ops(cfg, capability="sm_100") == [("experts", impl)]
    (request,) = config_kernels(cfg, capability="sm_100")
    assert (request.kernel.repo_id, request.kernel.ref) == (kernel.repo_id, kernel.ref)
    assert request.required


def test_other_experts_implementations_load_no_hub_kernel():
    assert config_kernels({"experts_implementation": "grouped_mm"}) == []


def test_kernelize_kernels_follow_the_declared_capability(monkeypatch):
    from collections import namedtuple

    from kernels import LayerRepository

    import axolotl.monkeypatch.kernelize_fixes as fixes

    def repo(name):
        return LayerRepository(f"org/{name}", layer_name="L", version=1)

    Device = namedtuple("Device", "type properties")
    Properties = namedtuple("Properties", "min_capability max_capability")
    narrowed = Device("cuda", Properties(121, 121))
    other_device = Device("rocm", None)
    mapping = {
        "A": {"cuda": repo("any")},
        "B": {narrowed: repo("sm121"), other_device: repo("rocm")},
    }
    monkeypatch.setattr(fixes, "_with_compatible_kernel_versions", lambda m: m)
    monkeypatch.setattr(
        "transformers.integrations.hub_kernels.get_kernel_mapping_transformers",
        lambda: mapping,
    )

    def repos(capability):
        return [k.repo_id for k in hub_kernels.kernelize_kernels(capability=capability)]

    assert repos(None) == ["org/any", "org/sm121"]
    assert repos("sm_121") == ["org/any", "org/sm121"]
    assert repos("sm_90") == ["org/any"]


def test_colon_and_dotted_plugin_names_select_the_same_ops():
    colon = "axolotl.integrations.kernels:KernelsPlugin"
    cfgs = [{"plugins": [name], "use_sonicmoe": True} for name in (PLUGIN, colon)]
    dotted_ops, colon_ops = (_ops(cfg, capability="sm_100") for cfg in cfgs)
    assert colon_ops == dotted_ops
    assert ("experts", "sonicmoe") in colon_ops
    assert ("expert_gemm_nvfp4", "deepgemm") in colon_ops


@pytest.mark.parametrize("key", ["model_kwargs", "overrides_of_model_kwargs"])
def test_attention_under_model_kwargs(key):
    cfg = {key: {"attn_implementation": "flash_attention_3"}}
    (op,) = select_ops(cfg, model=model_facts("gpt_oss"))
    assert op == KernelOp("attention", VLLM_FA3)
    # config validation reads only the top-level key, so it loads nothing here
    assert _kernels(config_kernels(cfg, model=model_facts("gpt_oss"))) == [
        hub_kernels.attention_kernel(VLLM_FA3)
    ]


def test_top_level_attention_overrides_model_kwargs():
    top = {"attn_implementation": "flash_attention_2"}
    both = {**top, "model_kwargs": {"attn_implementation": "sdpa"}}
    assert select_ops(both) == select_ops(top)
    assert _kernels(config_kernels(both)) == [
        hub_kernels.attention_kernel("flash_attention_2")
    ]
    assert select_ops({"model_kwargs": {"attn_implementation": "sdpa"}}) == [
        KernelOp("attention", "sdpa")
    ]


@pytest.mark.parametrize(
    "cfg, kernelized",
    [
        ({"model_kwargs": {"use_kernels": True}}, True),
        ({"overrides_of_model_kwargs": {"use_kernels": True}}, True),
        ({"use_kernels": True}, True),
        ({"use_kernels": True, "model_kwargs": {"use_kernels": False}}, True),
        ({"use_kernels": False, "model_kwargs": {"use_kernels": True}}, True),
        ({"use_kernels": False, "model_kwargs": {"use_kernels": False}}, False),
    ],
)
def test_use_kernels_under_model_kwargs(cfg, kernelized):
    assert (("layer_kernelize", "transformers") in _ops(cfg)) is kernelized


def test_nested_use_kernels_keeps_the_causal_conv_kernel():
    facts = ModelFacts("qwen3_5", has_causal_conv=True)
    nested = {"use_kernels": False, "model_kwargs": {"use_kernels": True}}
    assert _ops(nested, model=facts) == [
        ("layer_kernelize", "transformers"),
        ("causal_conv", "hub"),
    ]
    assert _ops({"use_kernels": True}, model=facts) == [
        ("layer_kernelize", "transformers")
    ]


def test_attention_mapping_under_model_kwargs():
    nested = {"": "sdpa", "text_config": "flash_attention_2", "vision_config": 3}
    cfg = {"model_kwargs": {"attn_implementation": nested}}
    assert _ops(cfg) == [("attention", "sdpa"), ("attention", "flash_attention_2")]
    (request,) = config_kernels(cfg)
    assert request.kernel == hub_kernels.attention_kernel("flash_attention_2")


@pytest.mark.parametrize(
    "impl, package",
    [
        ("flash_attention_2", "flash-attn"),
        ("flash_attention_3", "flash-attn-3"),
        ("flash_attention_4", "flash-attn-4"),
    ],
)
def test_installed_flash_package_replaces_the_hub_kernel(impl, package):
    cfg = {"attn_implementation": impl}
    assert len(config_kernels(cfg, packages={"torch"})) == 1
    assert config_kernels(cfg, packages={package}) == []
    assert _ops(cfg, packages={package}) == [("attention", impl)]


def test_scattermoe_experts_load_no_hub_kernel():
    cfg = {"plugins": [PLUGIN], "use_scattermoe": True}
    assert ("experts", "scattermoe") in _ops(cfg, capability="sm_80")
    assert config_kernels(cfg, capability="sm_80") == []


def test_use_kernels_off_skips_the_layer_mapping(monkeypatch):
    monkeypatch.setattr(
        hub_kernels, "kernelize_kernels", lambda **_: pytest.fail("not kernelized")
    )
    cfg = {"plugins": [PLUGIN], "use_kernels": False, "use_sonicmoe": True}
    assert _kernels(config_kernels(cfg, capability="sm_80")) == [SONIC_MOE]


def test_causal_conv_model_without_use_kernels():
    facts = ModelFacts("mamba2", has_causal_conv=True)
    (request,) = config_kernels({}, model=facts)
    assert request == KernelRequest(
        CAUSAL_CONV1D, "mamba2 causal conv", op="causal_conv", required=False
    )
    assert config_kernels({}, model=ModelFacts("llama")) == []


@pytest.mark.parametrize("key", ["model_config", "overrides_of_model_config"])
def test_fla_mamba_backend(key):
    cfg = {key: {"mamba_backend": "fla"}}
    facts = ModelFacts("mamba2", has_causal_conv=True)
    assert _ops(cfg, model=facts) == [("causal_conv", "hub"), ("ssm_scan", "fla")]
    requests = config_kernels(cfg, model=facts)
    assert _kernels(requests) == [CAUSAL_CONV1D, FLA_MAMBA_SSM]
    assert all(request.required for request in requests)


def test_op_artifacts_rejects_an_unknown_op():
    with pytest.raises(ValueError, match="unknown kernel op"):
        op_artifacts(KernelOp("optimizer", "adamw"))


def test_merge_requests_keeps_the_required_one():
    kernel = HubKernel("org/k", version=1)
    (merged,) = hub_kernels.merge_requests(
        [
            KernelRequest(kernel, "a", required=False),
            KernelRequest(kernel, "b", op="attention"),
            KernelRequest(kernel, "a", required=False),
        ]
    )
    assert merged == KernelRequest(kernel, "a; b", op="attention", required=True)


def test_all_kernels_cover_the_registry():
    requests = hub_kernels.all_kernels("sm_100")
    kernels = _kernels(requests)
    for kernel in (
        SONIC_MOE,
        CAUSAL_CONV1D,
        FLA_MAMBA_SSM,
        TRL_TREE_ATTENTION_SM100,
        TREE_ATTENTION_FALLBACK,
        hub_kernels.attention_kernel("flash_attention_4"),
    ):
        assert kernel in kernels
    assert TRL_TREE_ATTENTION not in kernels
    assert not any(request.required for request in requests)
