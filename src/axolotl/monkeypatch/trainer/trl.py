"""Monkeypatch for TRL trainer FSDP preparation."""

from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)


def prepare_fsdp(model, accelerator):
    from torch.distributed.fsdp import FSDPModule

    from axolotl.monkeypatch.accelerate.fsdp2 import fsdp2_prepare_model

    # TRL runs these only under no_grad; frozen, their root reshards after each forward
    model.requires_grad_(False)
    model = fsdp2_prepare_model(accelerator, model)
    model.eval()
    LOG.info(
        "fsdp2: sharded TRL %s into %d FSDP units",
        type(model).__name__,
        sum(isinstance(module, FSDPModule) for module in model.modules()),
    )
    return model


def patch_trl_prepare_fsdp2():
    import trl.models.utils

    trl.models.utils.prepare_fsdp = prepare_fsdp
