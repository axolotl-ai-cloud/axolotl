"""patch_remote loads the remote model on the meta device only to import its modeling module."""

import pytest
import transformers.models.llama.modeling_llama  # noqa: F401  # imported by patch_remote
from transformers import LlamaConfig

from axolotl.monkeypatch import multipack


def test_patch_remote_does_not_kernelize_meta_model(monkeypatch):
    seen = {}

    def fake_from_pretrained(name, **kwargs):
        seen.update(kwargs)
        # transformers >= 5.25 kernelizes by default, which rejects the meta device
        if kwargs.get("use_kernels", True):
            raise ValueError("Unsupported device type 'meta'")

    monkeypatch.setattr(
        multipack.AutoConfig, "from_pretrained", lambda *a, **k: LlamaConfig()
    )
    monkeypatch.setattr(
        multipack.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained
    )

    multipack.patch_remote("some/remote-model")

    assert seen == {"trust_remote_code": True, "use_kernels": False}


def test_meta_from_pretrained_needs_kernels_off(tmp_path):
    """The pinned transformers kernelizes by default, and kernelize rejects meta."""
    from accelerate import init_empty_weights
    from transformers import AutoModelForCausalLM

    config = LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=64,
    )
    AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)

    with init_empty_weights():
        with pytest.raises(ValueError, match="meta"):
            AutoModelForCausalLM.from_pretrained(tmp_path)
        model = AutoModelForCausalLM.from_pretrained(tmp_path, use_kernels=False)
    assert model.model.embed_tokens.weight.device.type == "meta"
