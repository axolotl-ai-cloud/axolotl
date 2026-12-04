"""ScatterMoE refuses experts whose ``_apply_gate`` its gated path would not reproduce."""

import inspect

import pytest
import torch

from axolotl.integrations.kernels.libs.scattermoe_lora.epilogue import (
    check_scattermoe_epilogues,
    scattermoe_epilogue_mismatch,
)


def _experts(cls, config, **kwargs):
    with torch.device("meta"):
        return cls(config, **kwargs)


def _qwen3_moe():
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    return _experts(Qwen3MoeExperts, Qwen3MoeConfig())


def _step3p7(limit):
    from transformers.models.step3p7.configuration_step3p7 import Step3p7TextConfig
    from transformers.models.step3p7.modeling_step3p7 import Step3p7Experts

    kwargs = {}
    if "layer_idx" in inspect.signature(Step3p7Experts.__init__).parameters:
        kwargs["layer_idx"] = 0
    experts = _experts(Step3p7Experts, Step3p7TextConfig(), **kwargs)
    experts.limit = limit
    return experts


def test_plain_swiglu_matches():
    assert scattermoe_epilogue_mismatch(_qwen3_moe()) is None


def _clamp_before(self, gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    gate = gate.clamp(max=self.limit)
    up = up.clamp(min=-self.limit, max=self.limit)
    return self.act_fn(gate) * up


def test_clamp_before_activation_matches():
    experts = _qwen3_moe()
    experts.__class__ = type(
        "ClampBeforeExperts", (type(experts),), {"_apply_gate": _clamp_before}
    )
    experts.limit = 7.0
    assert scattermoe_epilogue_mismatch(experts) is None


def test_limit_the_gate_ignores_is_refused():
    # scattermoe would clamp where the model's own gate does not
    experts = _qwen3_moe()
    experts.limit = 7.0
    assert scattermoe_epilogue_mismatch(experts) is not None


def test_clamp_after_activation_is_refused():
    assert "not act_fn" in scattermoe_epilogue_mismatch(_step3p7(4.0))


def test_clamp_after_a_saturated_silu_matches():
    # silu(L) = L - L*sigmoid(-L): at Step-3.7-Flash's L=16 the order changes the
    # output by ~3e-5, so its checkpoints keep scattermoe
    assert scattermoe_epilogue_mismatch(_step3p7(16.0)) is None


def test_softcapped_fp8_experts_are_refused():
    # scattermoe would silently run plain silu(gate) * up
    from transformers.integrations.finegrained_fp8 import FP8Experts

    experts = FP8Experts.__new__(FP8Experts)
    torch.nn.Module.__init__(experts)
    experts.act_fn = torch.nn.SiLU()
    experts.limit = None
    experts.gate_softcap = experts.up_softcap = 30.0
    assert scattermoe_epilogue_mismatch(experts) is not None


def test_unbounded_clamp_after_activation_matches():
    # layers without a clamp carry limit=inf, where the order cannot matter
    assert scattermoe_epilogue_mismatch(_step3p7(float("inf"))) is None


def test_swiglu_limit_that_scattermoe_ignores_is_refused():
    from transformers.models.hy_v4.configuration_hy_v4 import HYV4Config
    from transformers.models.hy_v4.modeling_hy_v4 import HYV4Experts

    experts = _experts(HYV4Experts, HYV4Config())
    assert scattermoe_epilogue_mismatch(experts) is not None


def test_gpt_oss_layout_has_its_own_path():
    from transformers import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    assert scattermoe_epilogue_mismatch(_experts(GptOssExperts, GptOssConfig())) is None


def test_model_check_names_the_refused_class():
    model = torch.nn.ModuleList([_qwen3_moe(), _step3p7(4.0)])
    with pytest.raises(ValueError, match="Step3p7Experts"):
        check_scattermoe_epilogues(model)
    assert check_scattermoe_epilogues(torch.nn.ModuleList([_qwen3_moe()])) == 1


def test_plugin_checks_before_registering(monkeypatch):
    from axolotl.integrations.kernels import plugin as kernels_plugin
    from axolotl.integrations.kernels.libs.scattermoe_lora import experts
    from axolotl.utils.dict import DictDefault

    registered = []
    monkeypatch.setattr(
        experts, "register_scattermoe_model_interfaces", registered.append
    )
    cfg = DictDefault(use_scattermoe=True)
    model = torch.nn.ModuleList([_step3p7(4.0)])
    with pytest.raises(ValueError, match="use_scattermoe"):
        kernels_plugin.KernelsPlugin().post_model_load(cfg, model)
    assert not registered
