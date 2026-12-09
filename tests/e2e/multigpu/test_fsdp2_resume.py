"""FSDP2 resume from a mid-epoch checkpoint must continue the uninterrupted run."""

from pathlib import Path

import pytest
import torch
import yaml
from accelerate.test_utils import execute_subprocess_async
from tbparse import SummaryReader
from transformers.testing_utils import get_torch_dist_unique_port

from axolotl.utils.dict import DictDefault

from tests.e2e.multigpu.utils import fsdp2_training_config
from tests.e2e.utils import most_recent_subdir

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        torch.cuda.device_count() < 2, reason="requires two CUDA devices"
    ),
]

# Repeat runs differ by under 1e-3 per step (non-deterministic backward); resuming onto
# a stale packing plan, which replays already-trained samples, moved them by 0.05-0.58.
LOSS_ATOL = 1e-2


def _train(cfg, output_dir: Path):
    cfg = DictDefault({**cfg, "output_dir": str(output_dir)})
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.yaml"
    config_path.write_text(yaml.dump(cfg.to_dict(), Dumper=yaml.Dumper))
    execute_subprocess_async(
        [
            "axolotl",
            "train",
            str(config_path),
            "--num-processes",
            "2",
            "--main-process-port",
            f"{get_torch_dist_unique_port()}",
        ]
    )
    scalars = SummaryReader(str(most_recent_subdir(output_dir / "runs"))).scalars
    losses = scalars[scalars.tag == "train/loss"]
    return dict(zip(losses.step.tolist(), losses.value.tolist(), strict=True))


def test_packed_resume_matches_continuous_run(temp_dir):
    cfg = fsdp2_training_config(
        {
            "base_model": "axolotl-ai-co/tiny-qwen2-129m",
            "sequence_len": 1024,
            "datasets": [
                {
                    "path": "tatsu-lab/alpaca",
                    "type": "alpaca",
                    "split": "train[:2%]",
                },
            ],
            "val_set_size": 0,
            "dataset_prepared_path": str(Path(temp_dir) / "prepared"),
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "max_steps": 12,
            "save_strategy": "steps",
            "save_steps": 6,
            "learning_rate": 2e-4,
            "optimizer": "adamw_torch_fused",
            "lr_scheduler": "cosine",
            "sdp_attention": True,
            "sample_packing": True,
            "pad_to_sequence_len": True,
            "bf16": True,
            "logging_steps": 1,
            "use_tensorboard": True,
            "fsdp_version": 2,
            "fsdp_config": {
                "cpu_ram_efficient_loading": True,
                "transformer_layer_cls_to_wrap": "Qwen2DecoderLayer",
                "state_dict_type": "FULL_STATE_DICT",
                "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
                "reshard_after_forward": True,
            },
            "activation_checkpointing": {"enabled": True, "implementation": "fsdp"},
        }
    )
    continuous_dir = Path(temp_dir) / "continuous"
    continuous = _train(cfg, continuous_dir)
    resumed = _train(
        {**cfg, "resume_from_checkpoint": str(continuous_dir / "checkpoint-6")},
        Path(temp_dir) / "resumed",
    )

    assert sorted(resumed) == list(range(7, 13))
    for step, loss in resumed.items():
        assert loss == pytest.approx(continuous[step], abs=LOSS_ATOL), (
            f"step {step}: resumed {resumed} vs continuous {continuous}"
        )
