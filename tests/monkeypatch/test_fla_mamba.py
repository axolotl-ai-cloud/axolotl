"""FLA Mamba loading and packed-training compatibility."""

import copy

import pytest
import torch
from transformers import Mamba2Config, MambaConfig

from tests.accelerator import DEVICE_TYPE, device_module, gpu_available
from tests.monkeypatch._mamba_model import MambaModelLoader


def _config(family):
    cls = MambaConfig if family == "mamba" else Mamba2Config
    return cls(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        state_size=8,
        expand=2,
        num_heads=2,
        head_dim=32,
        n_groups=1,
        chunk_size=16,
        use_cache=False,
        tie_word_embeddings=True,
        mamba_backend="fla",
        time_step_rank=3,
        layer_norm_epsilon=1e-4,
    )


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
@pytest.mark.parametrize("tied", [False, True])
def test_fla_checkpoint_roundtrip(family, tied, tmp_path, monkeypatch):
    pytest.importorskip("fla")
    from axolotl.loaders.utils import load_model_config
    from axolotl.utils.dict import DictDefault

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = _config(family)
    config.tie_word_embeddings = tied
    model = MambaModelLoader(config)
    assert model.config.layer_norm_epsilon == 1e-4
    if family == "mamba":
        assert model.backbone.layers[0].mixer.fla_mixer.dt_rank == 3
    cloned = copy.deepcopy(model)
    mixer = cloned.backbone.layers[0].mixer
    assert mixer.fla_mixer._owner is mixer
    assert mixer.fla_mixer.in_proj is mixer.in_proj
    mixer._hf_hook = object()
    assert not hasattr(mixer.fla_mixer, "_hf_hook")
    assert not any("fla_mixer" in key for key in model.state_dict())
    model.save_pretrained(tmp_path)
    config = load_model_config(DictDefault(base_model=str(tmp_path)))
    restored = MambaModelLoader.from_pretrained(
        tmp_path, config=config, use_kernels=False
    )
    assert restored.config.mamba_backend == "fla"
    assert (restored.lm_head.weight is restored.backbone.embeddings.weight) is tied
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)


@pytest.mark.slow
@pytest.mark.skipif(not gpu_available(), reason="FLA kernels require a GPU")
@pytest.mark.parametrize("family", ["mamba", "mamba2"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_fla_packing_gradients_and_cache(family, batch_size):
    pytest.importorskip("fla")
    torch.manual_seed(5)
    model = MambaModelLoader(_config(family)).to(DEVICE_TYPE).to(torch.bfloat16)
    ids = torch.randint(0, 64, (batch_size, 48), device=DEVICE_TYPE)
    position_ids = (
        torch.cat([torch.arange(17), torch.arange(31)])
        .to(DEVICE_TYPE)[None]
        .expand(batch_size, -1)
    )
    denominator = batch_size * 46
    actual = model(
        input_ids=ids,
        position_ids=position_ids,
        labels=ids,
        num_items_in_batch=denominator,
    )
    tuple_output = model(
        input_ids=ids,
        position_ids=position_ids,
        labels=ids,
        num_items_in_batch=denominator,
        return_dict=False,
    )
    torch.testing.assert_close(tuple_output[0], actual.loss)
    torch.testing.assert_close(tuple_output[1], actual.logits)
    actual.loss.backward()
    gradients = {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    model.zero_grad(set_to_none=True)
    pieces = [
        model(input_ids=part, labels=part, num_items_in_batch=denominator)
        for part in (ids[:, :17], ids[:, 17:])
    ]
    torch.testing.assert_close(
        actual.logits, torch.cat([p.logits for p in pieces], 1), atol=0.01, rtol=0.02
    )
    torch.testing.assert_close(
        actual.loss, sum(p.loss for p in pieces), atol=0.01, rtol=0.01
    )
    sum(p.loss for p in pieces).backward()
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(
                parameter.grad, gradients[name], atol=0.002, rtol=0.03
            )
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    checkpointed = model(
        input_ids=ids,
        position_ids=position_ids,
        labels=ids,
        num_items_in_batch=denominator,
    )
    checkpointed.loss.backward()
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(
                parameter.grad, gradients[name], atol=0.002, rtol=0.03
            )
    model.gradient_checkpointing_disable()
    model.eval()
    with torch.no_grad():
        prefix = model(input_ids=ids[:, :17], use_cache=True)
        next_token = model(
            input_ids=ids[:, 17:18],
            cache=prefix.cache,
            use_cache=True,
        )
        dense = model(input_ids=ids[:, :18], use_cache=False)
        torch.testing.assert_close(
            next_token.logits, dense.logits[:, -1:], atol=0.01, rtol=0.02
        )
        model.generation_config.eos_token_id = None
        generated = model.generate(
            ids[:, :17], max_new_tokens=2, do_sample=False, use_cache=True
        )
        assert generated.shape == (batch_size, 19)


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
def test_model_support_keeps_native_default(family):
    from transformers import AutoModelForCausalLM

    from axolotl.model_support import get_model_support

    config = _config(family)
    del config.mamba_backend
    loader = get_model_support(family).get_auto_model_cls()
    assert loader is AutoModelForCausalLM
    model = MambaModelLoader(config)
    assert type(model).__module__.startswith("transformers.models.")


@pytest.mark.parametrize("packing", [False, True])
def test_native_mamba2_cp_kernel_wiring(packing, monkeypatch):
    ringmaster = pytest.importorskip("ringmaster.mamba")
    from ringmaster.strategies.state_passing import recurrent_plan
    from transformers.models.mamba2 import modeling_mamba2 as native

    from axolotl.monkeypatch.models.mamba import modeling as packing_patches

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(native.Mamba2Mixer, "forward", native.Mamba2Mixer.forward)
    if packing:
        packing_patches._patch_mixer(
            native, native.Mamba2Mixer, packing_patches._FAMILIES["mamba2"], "mamba2"
        )
    config = _config("mamba2")
    del config.mamba_backend
    model = MambaModelLoader(config)
    mixer = model.backbone.layers[0].mixer
    assert recurrent_plan([model], 2)[2] == [mixer]
    ids = torch.randint(0, config.vocab_size, (1, 7))
    expected = model(input_ids=ids).logits
    calls = []
    original_scan = native.mamba2_chunk_scan

    def scan(*args, **kwargs):
        calls.append(True)
        return original_scan(*args, **kwargs)

    monkeypatch.setattr(
        ringmaster, "_bindings", lambda raw, group: {"mamba2_chunk_scan": scan}
    )
    original_forward = mixer.forward
    restore = ringmaster.wire_mamba2([mixer], object())
    try:
        torch.testing.assert_close(model(input_ids=ids).logits, expected)
        assert calls == [True]
        assert native.mamba2_chunk_scan is original_scan
    finally:
        restore()
    assert mixer.forward == original_forward
    calls.clear()
    torch.testing.assert_close(model(input_ids=ids).logits, expected)
    assert not calls


def test_invalid_backend_fails_before_fla_loading():
    from axolotl.model_support.mamba.modeling import MambaMixer

    config = _config("mamba")
    config.mamba_backend = "invalid"
    with pytest.raises(ValueError, match="mamba_backend"):
        MambaMixer(config, 0)


def test_fla_rejects_triton_convolution(monkeypatch):
    from axolotl.model_support.mamba.modeling import Mamba2Mixer

    pytest.importorskip("fla")
    monkeypatch.setenv("FLA_CONV_BACKEND", "triton")
    with pytest.raises(ValueError, match="FLA_CONV_BACKEND=cuda"):
        Mamba2Mixer(_config("mamba2"), 0)


@pytest.mark.parametrize("target", ["in_proj", "out_proj", "x_proj"])
def test_fla_adapter_target_validation(target, monkeypatch):
    pytest.importorskip("fla")
    from peft import LoraConfig, get_peft_model

    from axolotl.model_support import get_model_support
    from axolotl.utils.dict import DictDefault

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base = MambaModelLoader(_config("mamba"))
    support = get_model_support("mamba")
    cfg = DictDefault(
        adapter="lora", overrides_of_model_config={"mamba_backend": "fla"}
    )
    support.validate_cfg(cfg)
    if target == "x_proj":
        with pytest.raises(ValueError, match="targets must be"):
            get_peft_model(
                base, LoraConfig(task_type="CAUSAL_LM", r=2, target_modules=[target])
            )
    else:
        model = get_peft_model(
            base, LoraConfig(task_type="CAUSAL_LM", r=2, target_modules=[target])
        )
        support.post_model_load(cfg, model)
    from transformers import MambaForCausalLM

    native_config = _config("mamba")
    native_config.mamba_backend = "transformers"
    native = MambaForCausalLM(native_config)
    with pytest.raises(ValueError, match="incompatible"):
        get_peft_model(
            native, LoraConfig(task_type="CAUSAL_LM", r=2, target_modules=["out_proj"])
        )


@pytest.mark.slow
@pytest.mark.skipif(not gpu_available(), reason="FLA kernels require a GPU")
@pytest.mark.parametrize("family", ["mamba", "mamba2"])
@pytest.mark.parametrize(
    "targets", [["in_proj"], ["out_proj"], ["in_proj", "out_proj"]]
)
def test_fla_lora_gradients_packing_and_reload(family, targets, tmp_path):
    pytest.importorskip("fla")
    from peft import LoraConfig, PeftModel, get_peft_model

    torch.manual_seed(42)
    base = MambaModelLoader(_config(family)).to(DEVICE_TYPE).to(torch.bfloat16)
    original = copy.deepcopy(base)
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM", r=4, target_modules=targets, lora_dropout=0.1
        ),
    )
    for module in model.modules():
        if hasattr(module, "lora_dropout"):
            module.lora_dropout["default"].p = 0.0
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.05)
    ids = torch.randint(0, 64, (2, 48), device=DEVICE_TYPE)
    positions = (
        torch.cat([torch.arange(17), torch.arange(31)])
        .to(DEVICE_TYPE)[None]
        .expand(2, -1)
    )
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    actual = model(
        input_ids=ids, position_ids=positions, labels=ids, num_items_in_batch=92
    )
    actual.loss.backward()
    gradients = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all() and parameter.grad.norm() > 0, (
                name
            )
            gradients[name] = parameter.grad.clone()
        else:
            assert parameter.grad is None, name
    model.zero_grad(set_to_none=True)
    parts = [
        model(input_ids=x, labels=x, num_items_in_batch=92)
        for x in (ids[:, :17], ids[:, 17:])
    ]
    sum(x.loss for x in parts).backward()
    torch.testing.assert_close(
        actual.logits, torch.cat([x.logits for x in parts], 1), atol=0.02, rtol=0.03
    )
    reference_logits = torch.cat([x.logits for x in parts], 1).float()
    assert (
        actual.logits.float() - reference_logits
    ).norm() / reference_logits.norm() < 0.02
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(
                parameter.grad, gradients[name], atol=0.002, rtol=0.04
            )
    model.gradient_checkpointing_disable()
    if len(targets) == 2:
        dropouts = [
            module.lora_dropout["default"]
            for module in model.modules()
            if hasattr(module, "lora_dropout")
        ]
        for dropout in dropouts:
            dropout.p = 0.5
        with torch.no_grad():
            first = model(input_ids=ids).logits
            second = model(input_ids=ids).logits
        assert not torch.equal(first, second)
        for dropout in dropouts:
            dropout.p = 0.0
    model.eval()
    with torch.no_grad():
        expected = model(input_ids=ids).logits
        with model.disable_adapter():
            disabled = model(input_ids=ids).logits
        assert (expected - disabled).float().norm() > 0.01
        prefix = model(input_ids=ids[:, :17], use_cache=True)
        decoded = model(
            input_ids=ids[:, 17:18],
            cache=prefix.cache,
            use_cache=True,
        ).logits
        torch.testing.assert_close(
            decoded, model(input_ids=ids[:, :18]).logits[:, -1:], atol=0.01, rtol=0.03
        )
        model.save_pretrained(tmp_path)
        restored = PeftModel.from_pretrained(original, tmp_path).eval()
        torch.testing.assert_close(restored(input_ids=ids).logits, expected)
        merged = restored.merge_and_unload().eval()
        merged_logits = merged(input_ids=ids).logits
        torch.testing.assert_close(merged_logits, expected, atol=0.02, rtol=0.03)
        assert (
            merged_logits.float() - expected.float()
        ).norm() / expected.float().norm() < 0.02


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
@pytest.mark.parametrize("dtype_key", ["dtype", "torch_dtype"])
def test_fla_from_config_loader_options(family, dtype_key, monkeypatch):
    pytest.importorskip("fla")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    previous = torch.get_default_dtype()
    model = MambaModelLoader.from_config(
        _config(family),
        trust_remote_code=False,
        attn_implementation="eager",
        experts_implementation="eager",
        **{dtype_key: torch.bfloat16},
    )
    assert model.get_input_embeddings().weight.dtype == torch.bfloat16
    assert model.config.dtype == torch.bfloat16
    assert torch.get_default_dtype() == previous


@pytest.mark.parametrize("mapping", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {"adapter": "qlora"},
        {"adapter": "lora", "lora_target_parameters": ["in_proj.weight"]},
    ],
)
def test_saved_fla_config_validates_before_model_load(mapping, options):
    from axolotl.model_support import get_model_support
    from axolotl.model_support.profile import (
        ModelHookContext,
        ModelHookPhase,
        run_model_support_hooks,
    )
    from axolotl.utils.dict import DictDefault

    config = _config("mamba")
    if mapping:
        config = config.to_dict()
    with pytest.raises(ValueError, match="FLA Mamba"):
        run_model_support_hooks(
            get_model_support("mamba"),
            ModelHookPhase.CONFIGURE_RUN,
            ModelHookContext(cfg=DictDefault(options), model_config=config),
        )


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
@pytest.mark.parametrize("mapping", [False, True])
@pytest.mark.parametrize(
    "source",
    [
        "qlora",
        "load_in_4bit",
        "load_in_8bit",
        "gptq",
        "model_quantization_config",
        "checkpoint",
        "override",
        "loaded",
    ],
)
def test_fla_rejects_quantized_weights(family, mapping, source):
    from types import SimpleNamespace

    from axolotl.model_support import get_model_support
    from axolotl.model_support.profile import (
        ModelHookContext,
        ModelHookPhase,
        run_model_support_hooks,
    )
    from axolotl.utils.dict import DictDefault

    config = _config(family)
    options = {"adapter": "lora"}
    model = None
    quantization = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    if source == "checkpoint":
        config.quantization_config = quantization
        options = {}
    elif source == "override":
        options = {"overrides_of_model_config": {"quantization_config": quantization}}
    elif source == "loaded":
        model = SimpleNamespace(config=config, is_quantized=True)
    elif source == "qlora":
        options["adapter"] = "qlora"
    else:
        options[source] = (
            "Mxfp4Config" if source == "model_quantization_config" else True
        )
    if mapping:
        config = config.to_dict()
    phase = ModelHookPhase.AFTER_ADAPTER_LOAD if model else ModelHookPhase.CONFIGURE_RUN
    context = ModelHookContext(
        cfg=DictDefault(options), model_config=config, model=model
    )
    with pytest.raises(ValueError, match="FLA Mamba does not support QLoRA"):
        run_model_support_hooks(get_model_support(family), phase, context)
    if model:
        model.config.mamba_backend = "transformers"
    elif mapping:
        config["mamba_backend"] = "transformers"
    else:
        config.mamba_backend = "transformers"
    run_model_support_hooks(get_model_support(family), phase, context)


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
@pytest.mark.parametrize("with_labels", [False, True])
@pytest.mark.parametrize("selection", [0, 2, torch.tensor([0, 3])])
def test_fla_logits_selection_and_output_order(
    family, with_labels, selection, monkeypatch
):
    pytest.importorskip("fla")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = MambaModelLoader(_config(family))
    ids = torch.randint(0, model.config.vocab_size, (1, 5))
    logits = model(input_ids=ids).logits
    calls = []
    model.lm_head.register_forward_pre_hook(
        lambda module, args: calls.append(args[0].shape[1])
    )
    labels = ids if with_labels else None
    indices = (
        selection if isinstance(selection, torch.Tensor) else slice(-selection, None)
    )
    shifted = torch.nn.functional.pad(ids, (0, 1), value=-100)[:, 1:][:, indices]
    output = model(
        input_ids=ids, labels=labels, shift_labels=shifted, logits_to_keep=selection
    )
    as_tuple = model(
        input_ids=ids,
        labels=labels,
        shift_labels=shifted,
        logits_to_keep=selection,
        return_dict=False,
    )
    expected = (
        logits[:, selection]
        if isinstance(selection, torch.Tensor)
        else logits[:, -selection:]
    )
    torch.testing.assert_close(output.logits, expected)
    assert calls == [expected.shape[1], expected.shape[1]]
    assert list(output)[0] == ("loss" if with_labels else "logits")
    for value, tuple_value in zip(output.to_tuple(), as_tuple, strict=True):
        torch.testing.assert_close(value, tuple_value)
    if with_labels:
        torch.testing.assert_close(
            output[0],
            model.loss_function(
                logits=expected,
                labels=ids,
                shift_labels=shifted,
                vocab_size=model.config.vocab_size,
            ),
        )


@pytest.mark.parametrize("family,groups", [("mamba", 1), ("mamba2", 1), ("mamba2", 2)])
def test_mixer_mapping_preserves_native_weights_and_math(family, groups, monkeypatch):
    pytest.importorskip("fla")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = _config(family)
    config.n_groups = groups
    config.mamba_backend = "transformers"
    torch.manual_seed(17)
    native = MambaModelLoader(config)
    config = copy.deepcopy(config)
    config.mamba_backend = "fla"
    torch.manual_seed(17)
    model = MambaModelLoader(config)
    assert type(model) is type(native)
    assert model.state_dict().keys() == native.state_dict().keys()
    for name, value in native.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)
    ids = torch.randint(0, config.vocab_size, (2, 17))
    actual = model(input_ids=ids, labels=ids)
    expected = native(input_ids=ids, labels=ids)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(actual.loss, expected.loss)
    actual.loss.backward()
    expected.loss.backward()
    for (_, parameter), (_, reference) in zip(
        model.named_parameters(), native.named_parameters(), strict=True
    ):
        torch.testing.assert_close(parameter.grad, reference.grad, atol=1e-5, rtol=1e-4)
    config.mamba_backend = "transformers"
    restored_native = MambaModelLoader(config)
    assert not hasattr(restored_native.backbone.layers[0].mixer, "fla_mixer")


def test_mixer_mapping_does_not_match_hybrid_mixers():
    from transformers.monkey_patching import _find_replacement_class

    from axolotl.model_support.mamba import _patch_mappings

    mapping = _patch_mappings()
    assert _find_replacement_class("MambaMixer", mapping) is not None
    assert _find_replacement_class("Mamba2Mixer", mapping) is not None
    assert _find_replacement_class("FalconMambaMixer", mapping) is None
    assert _find_replacement_class("Zamba2MambaMixer", mapping) is None


def test_native_packing_after_mixer_registration(monkeypatch):
    from axolotl.loaders.patch_manager import PatchManager
    from axolotl.utils.dict import DictDefault

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = _config("mamba")
    config.mamba_backend = "transformers"
    manager = PatchManager(DictDefault(model_config_type="mamba"), config)
    manager._apply_model_support_registrations()
    manager._apply_ssm_packing_patches()
    model = MambaModelLoader(config)
    ids = torch.randint(0, config.vocab_size, (1, 13))
    positions = torch.cat((torch.arange(5), torch.arange(8)))[None]
    packed = model(input_ids=ids, position_ids=positions, labels=ids)
    first = model(input_ids=ids[:, :5], labels=ids[:, :5], num_items_in_batch=11)
    second = model(input_ids=ids[:, 5:], labels=ids[:, 5:], num_items_in_batch=11)
    torch.testing.assert_close(
        packed.logits, torch.cat((first.logits, second.logits), 1)
    )
    torch.testing.assert_close(packed.loss, first.loss + second.loss)
    pytest.importorskip("fla")
    config.mamba_backend = "fla"
    fla = MambaModelLoader(config)
    fla.load_state_dict(model.state_dict())
    torch.testing.assert_close(
        fla(input_ids=ids, position_ids=positions).logits, packed.logits
    )


@pytest.mark.slow
@pytest.mark.skipif(not gpu_available(), reason="FLA kernels require a GPU")
@pytest.mark.parametrize("family,groups", [("mamba", 1), ("mamba2", 1), ("mamba2", 2)])
def test_fla_mixer_cuda_matches_native_reference(family, groups):
    pytest.importorskip("fla")
    config = _config(family)
    config.n_groups = groups
    config.mamba_backend = "transformers"
    torch.manual_seed(19)
    reference = MambaModelLoader(config)
    config = copy.deepcopy(config)
    config.mamba_backend = "fla"
    model = MambaModelLoader(config)
    model.load_state_dict(reference.state_dict())
    model = model.to(DEVICE_TYPE)
    ids = torch.randint(0, config.vocab_size, (2, 31))
    expected = reference(input_ids=ids, labels=ids)
    actual = model(input_ids=ids.to(DEVICE_TYPE), labels=ids.to(DEVICE_TYPE))
    torch.testing.assert_close(
        actual.logits.float().cpu(), expected.logits, atol=1e-4, rtol=1e-4
    )
    logits_error = (
        actual.logits.float().cpu() - expected.logits
    ).norm() / expected.logits.norm()
    assert logits_error < 1e-4
    torch.testing.assert_close(
        actual.loss.float().cpu(), expected.loss, atol=1e-5, rtol=1e-4
    )
    actual.loss.backward()
    expected.loss.backward()
    for (name, parameter), (_, baseline) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        error = (
            parameter.grad.float().cpu() - baseline.grad
        ).norm() / baseline.grad.norm().clamp_min(1e-6)
        # Triton's default FP32 dot products use TF32's ten-bit mantissa.
        assert error < 4 * 2**-10, (name, error.item())


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
def test_fla_native_cache_rejects_unsupported_inputs(family, monkeypatch):
    pytest.importorskip("fla")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = MambaModelLoader(_config(family)).eval()
    ids = torch.randint(0, model.config.vocab_size, (1, 5))
    with torch.no_grad():
        cache = model(input_ids=ids, use_cache=True).cache_params
        with pytest.raises(ValueError, match="single-token"):
            model(input_ids=ids[:, :2], cache_params=cache, use_cache=True)
        with pytest.raises(ValueError, match="Packed Mamba requires uncached"):
            model(
                input_ids=ids[:, :2],
                cache_params=cache,
                position_ids=torch.zeros(1, 2, dtype=torch.long),
            )
        cache.layers[0].record_past = True
        with pytest.raises(ValueError, match="record_past"):
            model(input_ids=ids[:, :1], cache_params=cache, use_cache=True)


def test_legacy_fla_mamba2_norm_survives_native_checkpoint_roundtrip(
    monkeypatch, tmp_path
):
    pytest.importorskip("fla")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = _config("mamba2")
    config.n_groups = 2
    config.architectures = ["FlaMamba2ForCausalLM"]
    model = MambaModelLoader(config)
    norm = model.backbone.layers[0].mixer.norm
    hidden = torch.randn(2, 5, norm.weight.numel())
    gate = torch.randn_like(hidden)
    grouped = (hidden * torch.nn.functional.silu(gate)).reshape(2, 5, 2, -1)
    expected = (
        grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + norm.eps)
    ).reshape_as(hidden)
    torch.testing.assert_close(norm(hidden, gate), expected)
    ids = torch.randint(0, config.vocab_size, (1, 9))
    before = model(input_ids=ids).logits
    model.save_pretrained(tmp_path)
    from axolotl.loaders.utils import load_model_config
    from axolotl.utils.dict import DictDefault

    restored_config = load_model_config(DictDefault(base_model=str(tmp_path)))
    assert restored_config.architectures == ["Mamba2ForCausalLM"]
    assert restored_config.fla_mamba_legacy_norm
    restored = MambaModelLoader.from_pretrained(
        tmp_path, config=restored_config, use_kernels=False
    )
    torch.testing.assert_close(restored(input_ids=ids).logits, before)


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
def test_native_unpatched_mixer_rejects_packed_boundaries(family, monkeypatch):
    from axolotl.model_support.mamba import modeling
    from axolotl.monkeypatch.models.mamba.modeling import PackedSegments

    config = _config(family)
    config.mamba_backend = "transformers"
    native = (
        modeling.NativeMambaMixer if family == "mamba" else modeling.NativeMamba2Mixer
    )
    replacement = modeling.MambaMixer if family == "mamba" else modeling.Mamba2Mixer
    calls = []

    def forward(self, hidden_states, **kwargs):
        calls.append(kwargs)
        return hidden_states

    monkeypatch.setattr(native, "forward", forward)
    mixer = replacement(config, 0)
    inputs = torch.randn(1, 5, config.hidden_size)
    with pytest.raises(ValueError, match="require the packing patches"):
        mixer(inputs, segments=PackedSegments(torch.tensor([[0, 0, 1, 1, 1]])))
    assert not calls
    mixer(inputs, segments=PackedSegments(torch.zeros(1, 5, dtype=torch.int32)))
    assert "segments" not in calls[-1]


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
def test_fla_offloaded_child_weights_are_loaded_for_raw_access(family, monkeypatch):
    pytest.importorskip("fla")
    from accelerate import cpu_offload

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = MambaModelLoader(_config(family))
    mixer = model.backbone.layers[0].mixer
    names = (
        ("conv1d", "x_proj", "dt_proj", "out_proj")
        if family == "mamba"
        else ("conv1d", "norm", "out_proj")
    )
    expected = sum(getattr(mixer, name).weight.detach().sum() for name in names)

    def raw_weights(hidden_states, **kwargs):
        weights = [getattr(mixer, name).weight for name in names]
        assert all(weight.device.type == "cpu" for weight in weights)
        return hidden_states + sum(weight.sum() for weight in weights), None, None

    monkeypatch.setattr(mixer.fla_mixer, "forward", raw_weights)
    cpu_offload(mixer, execution_device=torch.device("cpu"))
    inputs = torch.zeros(1, 5, model.config.hidden_size)
    with torch.no_grad():
        for _ in range(2):
            assert all(getattr(mixer, name).weight.is_meta for name in names)
            torch.testing.assert_close(mixer(inputs), inputs + expected)
            assert all(getattr(mixer, name).weight.is_meta for name in names)


@pytest.mark.slow
@pytest.mark.skipif(not gpu_available(), reason="FLA kernels require a GPU")
@pytest.mark.parametrize("family", ["mamba", "mamba2"])
def test_fla_cpu_offload_cuda_parity(family):
    pytest.importorskip("fla")
    from accelerate import cpu_offload

    model = MambaModelLoader(_config(family)).to(DEVICE_TYPE).to(torch.bfloat16).eval()
    ids = torch.randint(0, model.config.vocab_size, (1, 17), device=DEVICE_TYPE)
    with torch.no_grad():
        expected = model(input_ids=ids).logits
        cpu_offload(
            model.cpu(),
            execution_device=torch.device(
                DEVICE_TYPE, device_module().current_device()
            ),
        )
        for _ in range(2):
            torch.testing.assert_close(model(input_ids=ids).logits, expected)


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
@pytest.mark.parametrize("prompt_len", [2, 9])
def test_fla_cache_counts_prompt_and_decoded_tokens(family, prompt_len):
    pytest.importorskip("fla")
    torch.manual_seed(0)
    model = MambaModelLoader(_config(family)).eval()
    model.generation_config.eos_token_id = None
    ids = torch.randint(0, 64, (1, prompt_len))
    with torch.no_grad():
        cache = model(input_ids=ids, use_cache=True).cache
        assert int(cache.get_seq_length()) == prompt_len
        model(input_ids=ids[:, :1], cache=cache, use_cache=True)
        assert int(cache.get_seq_length()) == prompt_len + 1

        # with a reused cache, generate feeds only the tokens past the cache length
        mask = torch.ones_like(ids)
        fresh = model.generate(
            ids, attention_mask=mask, max_new_tokens=3, do_sample=False, use_cache=True
        )
        prefilled = model(input_ids=ids[:, :-1], use_cache=True).cache
        reused = model.generate(
            ids,
            attention_mask=mask,
            cache=prefilled,
            max_new_tokens=3,
            do_sample=False,
            use_cache=True,
        )
    torch.testing.assert_close(reused, fresh)
