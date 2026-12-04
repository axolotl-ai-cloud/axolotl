"""The root unit's `output_dtype` decides whether TRL DPO log-probs stay fp32 under FSDP2."""

import os
from pathlib import Path

import pytest
import torch
import yaml
from accelerate.test_utils import execute_subprocess_async
from tbparse import SummaryReader
from transformers.testing_utils import get_torch_dist_unique_port

from tests.e2e.multigpu.utils import fsdp2_training_config
from tests.e2e.utils import most_recent_subdir

pytestmark = [pytest.mark.gpu]


def _logged(run_dir: str, tag: str) -> list[float]:
    log_dir = most_recent_subdir(run_dir)
    event_file = os.path.join(log_dir, sorted(os.listdir(log_dir))[0])
    scalars = SummaryReader(event_file).scalars
    return [float(v) for v in scalars[scalars.tag == tag].value.values]


@pytest.mark.parametrize(
    "mixed_precision_policy, bf16_exact",
    [
        (None, False),
        ({"overrides": [{"modules": ["$root"], "output_dtype": "bfloat16"}]}, True),
        ({"overrides": [{"modules": ["$root"], "output_dtype": "float32"}]}, False),
        ({"output_dtype": "float32"}, False),
    ],
    ids=["default", "root_bf16_output", "root_fp32_output", "top_level_fp32_output"],
)
def test_dpo_lora_root_output_dtype(temp_dir, mixed_precision_policy, bf16_exact):
    fsdp_config = {
        "transformer_layer_cls_to_wrap": "Qwen2DecoderLayer",
        "state_dict_type": "FULL_STATE_DICT",
        "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
        "reshard_after_forward": True,
    }
    if mixed_precision_policy is not None:
        fsdp_config["mixed_precision_policy"] = mixed_precision_policy
    cfg = fsdp2_training_config(
        {
            "base_model": "axolotl-ai-co/tiny-qwen2-129m",
            "sequence_len": 512,
            "rl": "dpo",
            "chat_template": "chatml",
            "datasets": [
                {
                    "path": "fozziethebeat/alpaca_messages_2k_dpo_test",
                    "split": "train[:50]",
                    "type": "chat_template.default",
                    "field_messages": "conversation",
                    "field_chosen": "chosen",
                    "field_rejected": "rejected",
                    "message_field_role": "role",
                    "message_field_content": "content",
                    "roles": {
                        "system": ["system"],
                        "user": ["user"],
                        "assistant": ["assistant"],
                    },
                },
            ],
            "adapter": "lora",
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "lora_target_linear": True,
            "max_steps": 4,
            "warmup_steps": 0,
            "logging_steps": 1,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "val_set_size": 0.0,
            "output_dir": temp_dir,
            "dataset_prepared_path": temp_dir + "/last_run_prepared",
            "learning_rate": 1e-4,
            "optimizer": "adamw_torch_fused",
            "lr_scheduler": "constant",
            "bf16": True,
            "use_tensorboard": True,
            "save_first_step": False,
            "fsdp_version": 2,
            "fsdp_config": fsdp_config,
        }
    )
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(temp_dir) / "config.yaml", "w", encoding="utf-8") as fout:
        fout.write(yaml.dump(cfg.to_dict(), Dumper=yaml.Dumper))

    execute_subprocess_async(
        [
            "axolotl",
            "train",
            str(Path(temp_dir) / "config.yaml"),
            "--num-processes",
            "2",
            "--main-process-port",
            f"{get_torch_dist_unique_port()}",
        ]
    )

    margins = _logged(temp_dir + "/runs", "train/rewards/margins")
    assert len(margins) == 4
    in_bf16 = [torch.tensor(m).to(torch.bfloat16).float().item() == m for m in margins]
    assert all(in_bf16) is bf16_exact, margins
