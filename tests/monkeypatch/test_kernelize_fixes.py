"""Tests for the ``kernelize()`` repair in ``kernelize_fixes``."""

import pytest

pytest.importorskip("kernels", reason="kernelize fixes only matter with kernels")


@pytest.mark.parametrize(
    "repo,version,expected",
    [
        ("mamba-ssm", 3, 4),
        ("fla", 1, 2),
        ("mamba-ssm", 4, 4),
        ("mamba-ssm", 5, 5),
        ("finegrained-fp8", 4, 4),
    ],
)
def test_kernel_versions_preserve_original_mapping(repo, version, expected):
    from kernels import LayerRepository, Mode

    from axolotl.monkeypatch.kernelize_fixes import (
        _kernel_mapping_with_compatible_versions,
    )

    entry = LayerRepository(
        f"kernels-community/{repo}",
        layer_name="test_layer",
        version=version,
        trust_remote_code=True,
    )
    mapping = {"test_layer": {"cuda": {Mode.TRAINING: entry}}}
    wrapped = _kernel_mapping_with_compatible_versions(lambda: mapping)
    actual = wrapped()["test_layer"]["cuda"][Mode.TRAINING]
    assert actual._version == expected
    assert entry._version == version
    assert actual.layer_name == entry.layer_name
    assert actual._trust_remote_code is True
    assert wrapped() == wrapped()


def test_kernel_versions_preserve_explicit_revision():
    from kernels import LayerRepository

    from axolotl.monkeypatch.kernelize_fixes import _with_compatible_kernel_versions

    entry = LayerRepository(
        "kernels-community/mamba-ssm", layer_name="test_layer", revision="custom"
    )
    assert _with_compatible_kernel_versions(entry) is entry


def test_patch_restores_kernel_mapping(monkeypatch):
    from kernels import LayerRepository
    from transformers.integrations import hub_kernels

    from axolotl.monkeypatch.kernelize_fixes import (
        patch_kernelize_fixes,
        unpatch_kernelize_fixes,
    )

    entry = LayerRepository(
        "kernels-community/mamba-ssm", layer_name="test_layer", version=3
    )

    def get_mapping():
        return {"test_layer": {"cuda": entry}}

    def kernelize(model, **kwargs):
        return model

    monkeypatch.setattr(hub_kernels, "_kernels_kernelize", kernelize, raising=False)
    monkeypatch.setattr(
        hub_kernels, "get_kernel_mapping_transformers", get_mapping, raising=False
    )
    try:
        assert patch_kernelize_fixes() is True
        assert patch_kernelize_fixes() is True
        actual = hub_kernels.get_kernel_mapping_transformers()
        assert actual["test_layer"]["cuda"]._version == 4
        assert entry._version == 3
    finally:
        unpatch_kernelize_fixes()
    assert hub_kernels.get_kernel_mapping_transformers is get_mapping
    assert hub_kernels._kernels_kernelize is kernelize


@pytest.fixture
def kernelize_patch():
    """Install the patch, restore everything afterwards."""
    from transformers.utils.import_utils import is_kernels_available

    from axolotl.monkeypatch.kernelize_fixes import (
        patch_kernelize_fixes,
        unpatch_kernelize_fixes,
    )

    if not is_kernels_available():
        pytest.skip("transformers does not accept this kernels release")
    # canary: transformers renaming its kernels.kernelize binding no-ops the patch
    assert patch_kernelize_fixes() is True
    yield
    unpatch_kernelize_fixes()


def _tiny_gpt_oss():
    from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    cfg = GptOssConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    return GptOssForCausalLM(cfg)


def _tiny_gemma4():
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4AudioConfig,
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4ForConditionalGeneration,
    )

    text = Gemma4TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
        num_experts=4,
        num_experts_per_tok=2,
    )
    vis = Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    aud = Gemma4AudioConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4
    )
    return Gemma4ForConditionalGeneration(
        Gemma4Config(text_config=text, vision_config=vis, audio_config=aud)
    )


def test_kernelize_gets_a_device_it_can_index():
    """transformers passes kernels' own ``Device``, which kernels >= 0.18 reads an
    ``index`` off; a ``torch.device`` or a string goes through unchanged."""
    import torch
    from kernels import Device

    from axolotl.monkeypatch.kernelize_fixes import _kernelize_with_device_type

    seen = []
    kernelize = _kernelize_with_device_type(
        lambda model, *, device, mode: seen.append(device)
    )
    for device in (Device(type="cuda"), torch.device("cuda", 1), "cpu", None):
        kernelize(None, device=device, mode=None)
    assert seen == ["cuda", torch.device("cuda", 1), "cpu", None]


def test_kernelize_accepts_a_model_on_meta():
    """kernels rejects ``"meta"`` as a device string, but a model loaded with
    ``device_map="meta"`` (FSDP's CPU-RAM-efficient loading off rank 0) has kernelize
    called with ``Device(type="meta")``, which it takes."""
    import kernels
    import torch
    from kernels import Device, Mode

    from axolotl.monkeypatch.kernelize_fixes import _kernelize_with_device_type

    kernelize = _kernelize_with_device_type(kernels.kernelize)
    layer = torch.nn.Linear(2, 2, device="meta")
    assert kernelize(layer, mode=Mode.INFERENCE, device=Device(type="meta")) is layer


def test_patch_wraps_and_restores_transformers_kernelize(kernelize_patch):
    import kernels
    from transformers.integrations import hub_kernels

    from axolotl.monkeypatch.kernelize_fixes import (
        patch_kernelize_fixes,
        unpatch_kernelize_fixes,
    )

    assert hub_kernels._kernels_kernelize.__wrapped__ is kernels.kernelize
    assert patch_kernelize_fixes() is True
    unpatch_kernelize_fixes()
    assert hub_kernels._kernels_kernelize is kernels.kernelize
    unpatch_kernelize_fixes()


@pytest.mark.parametrize(
    "build", [_tiny_gpt_oss, _tiny_gemma4], ids=["gpt_oss", "gemma4"]
)
def test_set_use_kernels_leaves_weights_alone(kernelize_patch, build):
    import torch

    torch.manual_seed(0)
    model = build().train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.set_use_kernels(True)
    after = model.state_dict()

    assert before.keys() == after.keys()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_kernelize_takes_an_accelerator_index_device_map(monkeypatch):
    """DDP loads with ``device_map={"": local_rank}``; transformers' kernelize must
    resolve the integer index to a device on every rank."""
    import torch
    from transformers.integrations import hub_kernels

    if torch.accelerator.current_accelerator() is None:
        pytest.skip("torch.device(int) needs an accelerator backend")
    seen = []
    monkeypatch.setattr(
        hub_kernels,
        "_kernels_kernelize",
        lambda model, *, device, mode, use_fallback: seen.append(device),
    )
    model = torch.nn.Linear(2, 2)
    model.kernels_mode = None
    model.kernel_config = None

    hub_kernels.kernelize(model, device_map={"": 1})

    # an integer index resolves to the current accelerator (cuda, xpu, mps)
    expected = torch.device(1)
    assert model._kernels_device == expected and expected.index == 1
    assert seen == [expected.type]


def test_qwen3_5_packing_patch_drops_the_hub_gdn_layer(kernelize_patch, monkeypatch):
    from transformers.integrations import hub_kernels
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    from axolotl.monkeypatch import kernelize_fixes
    from axolotl.monkeypatch.models.qwen3_5.modeling import (
        patch_qwen3_5_modeling_packing,
    )

    monkeypatch.setattr(kernelize_fixes, "_SKIPPED_HUB_LAYERS", set())
    for cls in (modeling.Qwen3_5DecoderLayer, modeling.Qwen3_5GatedDeltaNet):
        monkeypatch.setattr(cls, "forward", cls.forward)
    assert "Qwen3_5GatedDeltaNet" in hub_kernels.get_kernel_mapping_transformers()

    patch_qwen3_5_modeling_packing()
    mapping = hub_kernels.get_kernel_mapping_transformers()
    assert "Qwen3_5GatedDeltaNet" not in mapping
    assert "RMSNorm" in mapping
