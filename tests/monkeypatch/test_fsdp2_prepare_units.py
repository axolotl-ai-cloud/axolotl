"""FSDP2 unit layout and full-state loading in axolotl's copy of accelerate's FSDP2 prepare."""

import functools
from types import SimpleNamespace

import torch
from torch import nn


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )


def _transformer_plugin():
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    return SimpleNamespace(
        auto_wrap_policy=functools.partial(
            transformer_auto_wrap_policy, transformer_layer_cls={LlamaDecoderLayer}
        ),
        transformer_cls_names_to_wrap=["LlamaDecoderLayer"],
        activation_checkpointing=True,
        activation_checkpointing_offload=False,
        reshard_after_forward=True,
        cpu_offload=None,
        mixed_precision_policy=None,
        cpu_ram_efficient_loading=False,
        set_auto_wrap_policy=lambda _model: None,
    )


def _accelerator(plugin):
    return SimpleNamespace(
        state=SimpleNamespace(
            fsdp_plugin=plugin, device_mesh=None, parallelism_config=None
        ),
        is_main_process=True,
        device=torch.device("cpu"),
    )


def test_checkpointed_layer_is_sharded_through_its_wrapper(monkeypatch):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    from axolotl.monkeypatch.accelerate import fsdp2

    sharded = []
    monkeypatch.setattr(
        torch.distributed.fsdp,
        "fully_shard",
        lambda module, **_: sharded.append(module) or module,
    )
    model = _tiny_llama()
    accelerator = _accelerator(_transformer_plugin())
    fsdp2.fsdp2_apply_ac(accelerator, model)
    fsdp2.fsdp2_prepare_model(accelerator, model)

    wrappers = [m for m in model.modules() if isinstance(m, CheckpointWrapper)]
    assert len(wrappers) == 2
    assert all(w in sharded for w in wrappers)
    assert not any(isinstance(m, LlamaDecoderLayer) for m in sharded)
    assert sharded[-1] is model


def test_shared_checkpointed_layer_keeps_its_own_unit(monkeypatch):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    from axolotl.monkeypatch.accelerate import fsdp2

    model = _tiny_llama()
    layer = model.model.layers[0]
    model.model.layers[0] = checkpoint_wrapper(layer)
    # a second registration of the same layer, outside the wrapper
    model.model.shared_layer = layer
    policy = lambda module: isinstance(  # noqa: E731
        getattr(module, "_checkpoint_wrapped_module", module), LlamaDecoderLayer
    )
    assert fsdp2._checkpointed_layers_to_skip(model, policy) == {}

    del model.model.shared_layer
    assert fsdp2._checkpointed_layers_to_skip(model, policy) == {
        layer: model.model.layers[0]
    }


def test_checkpointed_layer_override_goes_on_its_wrapper(monkeypatch):
    """A mixed-precision override that names a checkpointed layer applies to the
    wrapper, since the wrapper is the unit."""
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from axolotl.monkeypatch.accelerate import fsdp2

    policies = {}
    monkeypatch.setattr(
        torch.distributed.fsdp,
        "fully_shard",
        lambda module, **kwargs: (
            policies.setdefault(module, kwargs["mp_policy"]) and module
        ),
    )
    model = _tiny_llama()
    model._axolotl_fsdp2_mp_policy = {
        "overrides": [{"modules": ["model.layers.0"], "param_dtype": "float32"}]
    }
    plugin = _transformer_plugin()
    plugin.mixed_precision_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    accelerator = _accelerator(plugin)
    fsdp2.fsdp2_apply_ac(accelerator, model)
    fsdp2.fsdp2_prepare_model(accelerator, model)

    first, second = model.model.layers
    assert policies[first].param_dtype == torch.float32
    assert policies[second].param_dtype == torch.bfloat16
    assert first._checkpoint_wrapped_module not in policies
    assert second._checkpoint_wrapped_module not in policies


def test_offloaded_load_keeps_unsharded_tensors_on_device(monkeypatch):
    """Under CPU offload only FSDP-managed (sharded) parameters move to the CPU: FSDP's
    offload policy never brings buffers or ignored parameters back to the device."""
    from axolotl.monkeypatch.accelerate import fsdp2

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones(3))

    model = Model().to("meta")
    monkeypatch.setattr(fsdp2.dist, "broadcast", lambda *_args, **_kwargs: None)
    # meta stands in for the accelerator device, so a stray `.cpu()` shows
    accelerator = SimpleNamespace(is_main_process=True, device=torch.device("meta"))
    fsdp2.fsdp2_load_full_state_dict(
        accelerator, model, {"scale": torch.full((3,), 2.0)}, offload_to_cpu=True
    )
    assert model.scale.device == torch.device("meta")


def test_unsharded_tensors_are_broadcast_contiguous(monkeypatch):
    from axolotl.monkeypatch.accelerate import fsdp2

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.zeros(4, 3))

    def broadcast(tensor, *_args, **_kwargs):
        assert tensor.is_contiguous()

    model = Model().to("meta")
    monkeypatch.setattr(fsdp2.dist, "broadcast", broadcast)
    accelerator = SimpleNamespace(is_main_process=True, device=torch.device("cpu"))
    expanded = torch.arange(3.0).expand(4, 3)
    assert not expanded.is_contiguous()
    fsdp2.fsdp2_load_full_state_dict(accelerator, model, {"table": expanded})
    torch.testing.assert_close(model.table, expanded)


def test_override_follows_nested_wrappers_to_the_sharded_one():
    """Offload around checkpointing nests two wrappers; when both match the wrap policy
    (size-based), the outer one is the unit and takes the layer's override."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
        offload_wrapper,
    )

    from axolotl.monkeypatch.accelerate import fsdp2

    model = _tiny_llama()
    layer = model.model.layers[0]
    model.model.layers[0] = offload_wrapper(checkpoint_wrapper(layer))
    outer = model.model.layers[0]
    inner = outer._checkpoint_wrapped_module

    def size_policy(module):
        return sum(p.numel() for p in module.parameters()) >= sum(
            p.numel() for p in layer.parameters()
        )

    wrappers = fsdp2._checkpointed_layers_to_skip(model, size_policy)
    assert wrappers == {layer: inner, inner: outer}
    assert fsdp2._outermost_wrapper(layer, wrappers) is outer
    plain = model.model.layers[1]
    assert fsdp2._outermost_wrapper(plain, wrappers) is plain


def test_offloaded_checkpointed_layer_override_goes_on_its_unit(monkeypatch):
    """With transformer-based wrapping the offload wrapper is not a unit, so the
    checkpoint wrapper inside it keeps the layer's override."""
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from axolotl.monkeypatch.accelerate import fsdp2

    policies = {}
    monkeypatch.setattr(
        torch.distributed.fsdp,
        "fully_shard",
        lambda module, **kwargs: (
            policies.setdefault(module, kwargs["mp_policy"]) and module
        ),
    )
    model = _tiny_llama()
    model._axolotl_fsdp2_mp_policy = {
        "overrides": [{"modules": ["model.layers.0"], "param_dtype": "float32"}]
    }
    plugin = _transformer_plugin()
    plugin.activation_checkpointing_offload = True
    plugin.mixed_precision_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    accelerator = _accelerator(plugin)
    fsdp2.fsdp2_apply_ac(accelerator, model)
    fsdp2.fsdp2_prepare_model(accelerator, model)

    first = model.model.layers[0]
    unit = first._checkpoint_wrapped_module
    assert first not in policies
    assert policies[unit].param_dtype == torch.float32
    assert unit._checkpoint_wrapped_module not in policies


def _record_fully_shard(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.distributed.fsdp,
        "fully_shard",
        lambda module, **kwargs: calls.append((module, kwargs)) or module,
    )
    return calls


def test_trained_root_leaves_reshard_after_forward_to_torch(monkeypatch):
    """torch keeps a root unit without ``reshard_after_forward`` gathered after forward,
    so backward does not start with an all-gather it cannot overlap."""
    from axolotl.monkeypatch.accelerate import fsdp2

    calls = _record_fully_shard(monkeypatch)
    model = _tiny_llama()
    fsdp2.fsdp2_prepare_model(_accelerator(_transformer_plugin()), model)

    (root_kwargs,) = [kwargs for module, kwargs in calls if module is model]
    assert "reshard_after_forward" not in root_kwargs
    layer_kwargs = [kwargs for module, kwargs in calls if module is not model]
    assert layer_kwargs
    assert all(kwargs["reshard_after_forward"] is True for kwargs in layer_kwargs)


def test_frozen_root_keeps_the_plugin_reshard_after_forward(monkeypatch):
    """A reference or teacher model never runs backward; keeping its root gathered would
    only hold the embedding and head between forwards."""
    from axolotl.monkeypatch.accelerate import fsdp2

    calls = _record_fully_shard(monkeypatch)
    model = _tiny_llama().requires_grad_(False)
    fsdp2.fsdp2_prepare_model(_accelerator(_transformer_plugin()), model)

    (root_kwargs,) = [kwargs for module, kwargs in calls if module is model]
    assert root_kwargs["reshard_after_forward"] is True


def test_trained_root_keeps_its_root_precision_override(monkeypatch):
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from axolotl.monkeypatch.accelerate import fsdp2

    calls = _record_fully_shard(monkeypatch)
    model = _tiny_llama()
    model._axolotl_fsdp2_mp_policy = {
        "overrides": [{"modules": ["$root"], "output_dtype": "float32"}]
    }
    plugin = _transformer_plugin()
    plugin.mixed_precision_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    fsdp2.fsdp2_prepare_model(_accelerator(plugin), model)

    (root_kwargs,) = [kwargs for module, kwargs in calls if module is model]
    assert "reshard_after_forward" not in root_kwargs
    assert root_kwargs["mp_policy"].output_dtype == torch.float32
    assert root_kwargs["mp_policy"].param_dtype == torch.bfloat16
