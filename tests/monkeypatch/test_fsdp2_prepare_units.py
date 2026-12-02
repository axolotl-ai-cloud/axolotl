"""FSDP2 unit layout and full-state loading in axolotl's copy of accelerate's FSDP2 prepare."""

from types import SimpleNamespace

import torch
from torch import nn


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
