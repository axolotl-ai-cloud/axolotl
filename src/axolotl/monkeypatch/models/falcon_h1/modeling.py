"""Sample-packing patch for Falcon-H1 (parallel Mamba2/Attention hybrid).

FalconH1Mixer passes ``**kwargs`` to its module-level conv / scan / fused kernels,
which take ``seq_idx`` (and raise on it without mamba-ssm), but FalconH1Model never
derives it from ``position_ids``. Every Falcon-H1 layer runs a Mamba2 branch, so a
packed row always needs it.
"""

import importlib

from axolotl.monkeypatch.models.mamba_utils import patch_model_forward_seq_idx
from axolotl.monkeypatch.models.nemotron_h.modeling import guard_nemotron_h_fused_scan
from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)


def patch_falcon_h1_modeling_packing():
    """Patch Falcon-H1 for sample packing: seq_idx into its Mamba2 kernels."""
    try:
        mod = importlib.import_module(
            "transformers.models.falcon_h1.modeling_falcon_h1"
        )
    except ImportError:
        LOG.warning("falcon_h1 not found in transformers, skipping packing patches")
        return

    patch_model_forward_seq_idx(mod.FalconH1Model)
    # the same Mamba2 layout as Nemotron-H's: the fused kernel cannot take a
    # quantized out_proj or return the state context parallelism needs
    guard_nemotron_h_fused_scan(mod)
    LOG.info("Applied Falcon-H1 sample packing patch (seq_idx)")
