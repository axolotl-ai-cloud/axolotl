"""Route TRL's FSDP preparation of reference, teacher and reward models through Axolotl's
FSDP2 path, so they are sharded like the trained model."""

import sys

from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)

_trl_prepare_fsdp = None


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
    """TRL's trainers bind ``prepare_fsdp`` at import, so rebinding its defining module
    alone misses every trainer imported before the patch."""
    import trl.models.utils

    global _trl_prepare_fsdp
    if _trl_prepare_fsdp is None:
        _trl_prepare_fsdp = trl.models.utils.prepare_fsdp

    trl.models.utils.prepare_fsdp = prepare_fsdp
    # set on the lazy package too, so modules imported later resolve to this one
    trl.models.prepare_fsdp = prepare_fsdp
    for name, module in list(sys.modules.items()):
        if module is None or name.partition(".")[0] != "trl":
            continue
        for attr, value in list(vars(module).items()):
            if value is _trl_prepare_fsdp:
                setattr(module, attr, prepare_fsdp)
