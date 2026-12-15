"""multigpu e2e test for tensor parallelism."""

import os
from pathlib import Path

import pytest
import torch
import yaml
from accelerate.test_utils import execute_subprocess_async, get_torch_dist_unique_port

from axolotl.utils.dict import DictDefault

from tests.e2e.utils import most_recent_subdir, requires_flash_attn

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        torch.cuda.device_count() < 2, reason="requires two CUDA devices"
    ),
]


def _train(cfg: DictDefault, num_processes: int) -> None:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as fout:
        fout.write(yaml.dump(cfg.to_dict(), Dumper=yaml.Dumper))
    env = os.environ.copy()
    if num_processes == 1:
        # the HF Trainer wraps a lone process that sees several GPUs in nn.DataParallel
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    execute_subprocess_async(
        [
            "axolotl",
            "train",
            str(out / "config.yaml"),
            "--num-processes",
            str(num_processes),
            "--main-process-port",
            f"{get_torch_dist_unique_port()}",
        ],
        env=env,
    )


def _scalars(output_dir: Path, tag: str) -> list[float]:
    from tbparse import SummaryReader

    run_dir = most_recent_subdir(str(output_dir / "runs"))
    event_file = os.path.join(run_dir, sorted(os.listdir(run_dir))[0])
    scalars = SummaryReader(event_file).scalars
    return scalars[scalars.tag == tag].sort_values("step").value.tolist()


class TestTensorParallel:
    """Test class for Tensor Parallel functionality."""

    @pytest.mark.parametrize(
        ("precision_cfg", "loss_rel", "grad_norm_rel"),
        [
            # fp32 SDPA matched one GPU to 1.7e-7 (loss) and 4.8e-6 (grad norm)
            pytest.param(
                {"attn_implementation": "sdpa", "bf16": False, "tf32": False},
                1e-4,
                1e-3,
                id="fp32",
            ),
            # bf16 rounds TP's partial sums and logs grad norm in bf16 (one ulp is up
            # to 0.8%); measured 4.3e-4 (loss) and 5.9e-3 (grad norm)
            pytest.param(
                {"flash_attention": True, "bf16": True},
                5e-3,
                2e-2,
                id="bf16",
                marks=requires_flash_attn,
            ),
        ],
    )
    def test_fft_sft(self, temp_dir, precision_cfg, loss_rel, grad_norm_rel):
        """tp=2 trains step for step like one GPU on the same batches."""
        runs = {}
        for name, tp_size in (("single", 1), ("tp", 2)):
            runs[name] = Path(temp_dir) / name
            cfg = DictDefault(
                {
                    "base_model": "axolotl-ai-co/tiny-qwen2-129m",
                    "sequence_len": 2048,
                    "val_set_size": 0.0,
                    "datasets": [
                        {
                            "path": "tatsu-lab/alpaca",
                            "type": "alpaca",
                            "split": "train[:10%]",
                        },
                    ],
                    "dataset_prepared_path": str(Path(temp_dir) / "prepared"),
                    "num_epochs": 1,
                    "max_steps": 10,
                    "micro_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "output_dir": str(runs[name]),
                    "seed": 42,
                    "learning_rate": 2e-4,
                    "optimizer": "adamw_torch",
                    "lr_scheduler": "cosine",
                    "logging_steps": 1,
                    "use_tensorboard": True,
                    "save_only_model": True,
                    "sample_packing": True,
                    "pad_to_sequence_len": True,
                    "tensor_parallel_size": tp_size,
                    **precision_cfg,
                }
            )
            _train(cfg, num_processes=tp_size)

        ref_loss = _scalars(runs["single"], "train/loss")
        tp_loss = _scalars(runs["tp"], "train/loss")
        assert len(ref_loss) == 10
        assert all(0 < loss < 5.0 for loss in ref_loss)
        assert tp_loss == pytest.approx(ref_loss, rel=loss_rel)
        ref_grad_norm = _scalars(runs["single"], "train/grad_norm")
        assert len(ref_grad_norm) == 10
        assert _scalars(runs["tp"], "train/grad_norm") == pytest.approx(
            ref_grad_norm, rel=grad_norm_rel
        )
