"""Module for customized trainers"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import inspect
import json
import math
import os
import time
from collections import defaultdict
from functools import partial, wraps
from typing import Any, Callable, Literal, Optional

import datasets
import safetensors
import torch
from accelerate.state import AcceleratorState, PartialState
from accelerate.utils.memory import clear_device_cache
from datasets import Dataset
from peft import PeftModel
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    RandomSampler,
    Sampler,
    SequentialSampler,
)
from transformers import (
    DataCollatorForSeq2Seq as HFDataCollatorForSeq2Seq,
    DataCollatorWithFlattening,
    PreTrainedModel,
    Trainer,
    TrainerState,
)
from transformers.trainer import TRAINING_ARGS_NAME
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, has_length
from transformers.utils import SAFE_WEIGHTS_NAME, is_peft_available
from trl.experimental.utils import pad_to_length
from typing_extensions import override

from axolotl.core.checkpoint_retry import retry_call
from axolotl.core.trainers.constants import TOKENS_STATE_FILE
from axolotl.core.trainers.mixins import (
    ActivationOffloadingMixin,
    CheckpointSaveMixin,
    CheckpointWriteRetryMixin,
    DistributedParallelMixin,
    LayerOffloadingMixin,
    OptimizerMixin,
    PackingMixin,
    RngLoaderMixin,
    SchedulerMixin,
    ShardedAdapterSaveMixin,
    with_checkpoint_write_retry,
)
from axolotl.core.trainers.utils import (
    sanitize_kwargs_for_ds_tagging,
    sanitize_kwargs_for_tagging,
    trainable_tokens_per_sec_per_gpu,
)
from axolotl.loaders.utils import host_resident_no_placement_params
from axolotl.utils import get_not_null
from axolotl.utils.bench import get_gpu_memory_usage
from axolotl.utils.collators import DataCollatorForSeq2Seq
from axolotl.utils.dict import DictDefault
from axolotl.utils.distributed import (
    get_world_size,
    is_distributed,
    is_main_process,
)
from axolotl.utils.label_dropout import LabelDropout
from axolotl.utils.logging import get_logger
from axolotl.utils.samplers import (
    LabelBalancedRandomSampler,
    MultipackBatchSampler,
    get_dataset_lengths,
)
from axolotl.utils.samplers.utils import get_dataset_label_counts
from axolotl.utils.schemas.fp8 import DEFAULT_FP8_RECIPE
from axolotl.utils.worker_seed import seed_worker

LOG = get_logger(__name__)


def _write_json(path: str, data: Any, **kwargs) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(data, stream, **kwargs)


def model_loss_accepts_num_items_in_batch(model) -> bool:
    """Whether ``model``'s loss function consumes ``num_items_in_batch``.

    The kwarg is a parameter of ``loss_function``, not of ``forward()``, which only
    receives it through ``**kwargs``, so inspecting ``forward()`` never finds it.
    PEFT wrappers are unwrapped via ``get_base_model()`` rather than by walking
    ``.base_model``, which is a property on every ``PreTrainedModel`` and would
    descend from e.g. ``LlamaForCausalLM`` into the ``LlamaModel`` that computes no
    loss at all.
    """
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()

    loss_fn = getattr(model, "loss_function", None)
    if loss_fn is None:
        return True

    try:
        params = inspect.signature(loss_fn).parameters
    except (TypeError, ValueError):
        # Un-introspectable callable: leave the transformers default alone.
        return True

    return "num_items_in_batch" in params


REDUCTION_FNS = {
    "mean": torch.mean,
    "min": torch.min,
    "max": torch.max,
    "sum": torch.sum,
}


class AxolotlTrainer(
    CheckpointWriteRetryMixin,
    PackingMixin,
    SchedulerMixin,
    OptimizerMixin,
    RngLoaderMixin,
    CheckpointSaveMixin,
    LayerOffloadingMixin,
    ActivationOffloadingMixin,
    ShardedAdapterSaveMixin,
    DistributedParallelMixin,
    Trainer,
):
    """Extend the base Trainer for axolotl helpers"""

    args = None  # type: "AxolotlTrainingArguments"  # type: ignore[name-defined]
    tag_names = ["axolotl"]
    reports_token_perplexity = True
    _axolotl_cfg: DictDefault | None = None

    @property
    def axolotl_cfg(self):
        return self._axolotl_cfg

    @axolotl_cfg.setter
    def axolotl_cfg(self, cfg):
        self._axolotl_cfg = cfg

    @classmethod
    def requires_all_columns(cls, cfg: DictDefault) -> bool:
        """Whether the collator needs dataset columns the model forward does not take."""
        return False

    def post_set_axolotl_cfg(self):
        """Finish configuration that depends on ``axolotl_cfg``."""

    def __init__(
        self,
        *_args,
        bench_data_collator=None,
        eval_data_collator=None,
        dataset_tags=None,
        **kwargs,
    ):
        self.bench_data_collator = bench_data_collator
        self.eval_data_collator = eval_data_collator
        self.dataset_tags = dataset_tags
        self._signature_columns = None  # workaround for pylint

        super().__init__(*_args, **kwargs)

        # Resolved once: accelerate's unwrap_model walks every module, and
        # DDP/FSDP wrappers don't proxy .config.
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        self._model_type = getattr(
            getattr(unwrapped_model, "config", None), "model_type", None
        )
        self._inject_mm_token_type_ids = self._model_type in (
            "gemma4",
            "gemma4_unified",
        )

        # Gemma4-style models declare **kwargs in forward(), which HF Trainer reads as
        # "handles num_items_in_batch internally". Only override when the loss really
        # does not take it: a wrong False mis-normalises the loss under gradient
        # accumulation and moves the gradient, not just the logged value.
        if self.model_accepts_loss_kwargs:
            if not model_loss_accepts_num_items_in_batch(unwrapped_model):
                self.model_accepts_loss_kwargs = False

        self.train_data_collator = self.data_collator
        self._tkps_prev_trainable: float | None = None
        self._tkps_prev_time: float | None = None
        # Per-rank token counters stay on device between logs; see _sync_token_counts.
        self._tkps_trainable_acc: torch.Tensor | None = None
        self._tkps_total_acc: int = 0
        self._tkps_restored: tuple[int, int] = (0, 0)
        self._tkps_state: TrainerState | None = None
        self._stored_metrics = defaultdict(
            lambda: defaultdict(lambda: {"values": [], "reduction": "mean"})
        )
        if self.args.orpo_alpha:
            self.loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        label_keep_prob = getattr(self.args, "label_keep_prob", None)
        self._label_dropout = (
            LabelDropout(label_keep_prob, seed=self.args.seed)
            if label_keep_prob
            else None
        )

    def _init_training_state(
        self,
        max_steps,
        num_update_steps_per_epoch,
        num_train_epochs,
        resume_from_checkpoint,
        trial,
    ):
        epochs, steps = super()._init_training_state(
            max_steps,
            num_update_steps_per_epoch,
            num_train_epochs,
            resume_from_checkpoint,
            trial,
        )
        if (
            self._resumes_from_state_epoch()
            and resume_from_checkpoint is not None
            and self.state.epoch is not None
        ):
            # Packing is repeatable within an epoch, but its length can differ across epochs.
            epochs = int(self.state.epoch)
        return epochs, steps

    def _resumes_from_state_epoch(self) -> bool:
        return (
            getattr(self.args, "balance_labels", False)
            or getattr(self.args, "sample_packing", False)
        ) and not self.args.pretraining

    def _run_epoch(self, model, epoch, train_dataloader, **kwargs):
        samplers = self._set_sampler_epoch(train_dataloader, epoch)
        if getattr(self.args, "balance_labels", False) and not self.args.pretraining:
            if "steps_in_epoch" in kwargs:
                self._balanced_sampler_state = {
                    "version": 1,
                    "settings": [self._balanced_sampler_settings(s) for s in samplers],
                    "dataset_fingerprint": getattr(
                        self.train_dataset, "_fingerprint", None
                    ),
                    "steps_in_epoch": kwargs["steps_in_epoch"],
                    "epoch": epoch,
                }
            if (
                kwargs.get("resume_from_checkpoint") is not None
                and epoch == kwargs["epochs_trained"]
                and not self.args.ignore_data_skip
                and self.state.epoch is not None
            ):
                manifest = os.path.join(
                    kwargs["resume_from_checkpoint"], "balanced_sampler.json"
                )
                if os.path.isfile(manifest):
                    with open(manifest, encoding="utf-8") as stream:
                        saved = json.load(stream)
                    current = self._balanced_sampler_state
                    if saved.get("replay_error"):
                        raise ValueError(
                            "Balanced sampler checkpoint cannot restore exact data replay: "
                            f"{saved['replay_error']}. Set ignore_data_skip: true to resume "
                            "without restoring the previous data position."
                        )
                    for key in ("version", "settings"):
                        if saved[key] != current[key]:
                            raise ValueError(
                                f"Balanced sampler resume changed {key}; exact data replay is not possible. "
                                "Settings include data-parallel size, batch size, and accumulation steps. "
                                "Set ignore_data_skip: true to resume without restoring the previous data position."
                            )
                    if (
                        saved.get("dataset_fingerprint")
                        != current["dataset_fingerprint"]
                    ):
                        LOG.warning(
                            "Balanced sampler dataset fingerprint changed, but sampler settings "
                            "and length/label metadata match. Replaying the same index order; "
                            "this does not verify identical dataset contents."
                        )
                    if saved["resume_epoch"] != epoch or (
                        saved["consumed_batches"]
                        and saved["steps_in_epoch"] != current["steps_in_epoch"]
                    ):
                        raise ValueError(
                            "Balanced sampler resume changed epoch length or position. "
                            "Set ignore_data_skip: true to resume without restoring the previous data position."
                        )
                    skipped = saved["consumed_batches"]
                else:
                    skipped = (self.state.epoch - epoch) * kwargs["steps_in_epoch"]
                kwargs["steps_trained_in_current_epoch"] = (
                    self._validated_balanced_offset(skipped, kwargs["steps_in_epoch"])
                )
        elif (
            self._resumes_from_state_epoch()
            and kwargs.get("resume_from_checkpoint") is not None
            and epoch == kwargs["epochs_trained"]
            and not self.args.ignore_data_skip
            and self.state.epoch is not None
        ):
            kwargs["steps_trained_in_current_epoch"] = self._packed_resume_offset(
                epoch, kwargs["steps_in_epoch"]
            )
        return super()._run_epoch(
            model=model, epoch=epoch, train_dataloader=train_dataloader, **kwargs
        )

    @staticmethod
    def _set_sampler_epoch(train_dataloader, epoch):
        # Transformers forwards the epoch one wrapper deep, missing these behind resume's
        # SkipBatchSampler + BatchSamplerShard, so they would replay a stale cached plan.
        pending = [train_dataloader]
        visited = set()
        samplers = []
        while pending:
            current = pending.pop()
            if id(current) in visited:
                continue
            visited.add(id(current))
            if isinstance(current, (MultipackBatchSampler, LabelBalancedRandomSampler)):
                current.set_epoch(epoch)
                samplers.append(current)
            for attribute in ("batch_sampler", "sampler"):
                child = getattr(current, attribute, None)
                if child is not None:
                    pending.append(child)
        return samplers

    @staticmethod
    def _balanced_sampler_settings(sampler):
        names = (
            "seed",
            "batch_size",
            "batch_max_len",
            "bin_size",
            "group_size",
            "sequential",
            "padding_multiple",
            "dp_count",
            "batches_per_optimizer_step",
            "length_mode",
            "drop_last",
        )
        settings = {name: getattr(sampler, name, None) for name in names}
        window = getattr(sampler, "label_balance_window_optim_steps", 1)
        if window != 1:
            settings["label_balance_window_optim_steps"] = window
        settings["type"] = type(sampler).__name__
        digest = hashlib.sha256()
        for name in ("lengths", "label_counts", "label_start_counts"):
            values = getattr(sampler, name, None)
            if values is not None:
                digest.update(name.encode("ascii"))
                digest.update(values.astype("<i8").tobytes())
        settings["metadata_sha256"] = digest.hexdigest()
        return settings

    def _validated_balanced_offset(self, offset, steps_in_epoch):
        rounded = round(offset)
        if (
            not math.isclose(offset, rounded, abs_tol=1e-6, rel_tol=0)
            or not 0 <= rounded <= steps_in_epoch
            or (
                rounded != steps_in_epoch
                and rounded % self.args.gradient_accumulation_steps
            )
        ):
            raise ValueError(
                "Balanced sampler resume must land on an optimizer-step boundary. "
                "Set ignore_data_skip: true to resume without restoring the previous data position."
            )
        return rounded

    def _packed_resume_offset(self, epoch, steps_in_epoch):
        # An earlier packed epoch may have run short of len(), so global_step
        # modulo the steps per epoch no longer locates the in-epoch position.
        offset = (self.state.epoch - epoch) * steps_in_epoch
        try:
            return self._validated_balanced_offset(offset, steps_in_epoch)
        except ValueError:
            accumulation = self.args.gradient_accumulation_steps
            skipped = int(offset) // accumulation * accumulation
            LOG.warning(
                "Packed resume position (%.3f batches into epoch %d) is not an optimizer-step "
                "boundary, so data-parallel size, batch size or accumulation steps likely "
                "changed. Skipping %d batches; the previous data order is not restored.",
                offset,
                epoch,
                skipped,
            )
            return skipped

    def _data_parallel_size(self) -> int:
        replicas = getattr(self.args, "world_size", 1)
        parallelism = getattr(
            getattr(self, "accelerator", None), "parallelism_config", None
        )
        if parallelism is not None:
            replicas = parallelism.dp_replicate_size * parallelism.dp_shard_size
        return replicas

    def _batches_per_optimizer_step(self) -> int:
        return self._data_parallel_size() * getattr(
            self.args, "gradient_accumulation_steps", 1
        )

    def _create_multipack_sampler(
        self, base_sampler: Sampler, dataset: Dataset, *, is_training: bool = True
    ) -> MultipackBatchSampler:
        """
        Helper method to create a `MultipackBatchSampler` for multipacking sequences
        for training.

        Args:
            base_sampler: Sampler to wrap with `MultipackBatchSampler`.
            dataset: Dataset to sample from.

        Returns:
            Multipack (sample packing) batch sampler.
        """
        payload_batch_size = (
            self._train_batch_size if is_training else self.args.eval_batch_size
        )
        if self.args.multipack_real_batches:
            batch_size = payload_batch_size
            batch_max_len = self.args.max_seq_length
        else:
            batch_size = 1
            batch_max_len = payload_batch_size * self.args.max_seq_length

        label_counts = label_start_counts = None
        if is_training and getattr(self.args, "balance_labels", False):
            tokenizer = getattr(getattr(self, "data_collator", None), "tokenizer", None)
            if getattr(tokenizer, "padding_side", "right") != "right":
                raise ValueError("Label-balanced packing requires right padding")
            label_counts, label_start_counts = get_dataset_label_counts(
                dataset, shift_labels=getattr(self, "_loss_shifts_labels", True)
            )
        sampler = MultipackBatchSampler(
            base_sampler,
            lengths=get_dataset_lengths(dataset),
            label_counts=label_counts,
            label_start_counts=label_start_counts,
            seed=self.args.data_seed
            if getattr(self.args, "data_seed", None) is not None
            else self.args.seed,
            dp_count=self._data_parallel_size() if is_training else 1,
            batches_per_optimizer_step=self._batches_per_optimizer_step(),
            label_balance_window_optim_steps=getattr(
                self.args, "label_balance_window_optim_steps", 1
            ),
            padding_multiple=getattr(
                getattr(self, "data_collator", None), "pad_to_multiple_of", None
            )
            or 1,
            packing_efficiency_estimate=self.args.sample_packing_efficiency,
            batch_max_len=batch_max_len,
            batch_size=batch_size,
            group_size=self.args.sample_packing_group_size,
            bin_size=self.args.sample_packing_bin_size,
            sequential=self.args.sample_packing_sequentially,
            drop_last=True,
            num_processes=self.args.dataset_num_proc,
            mp_start_method=self.args.sample_packing_mp_start_method,
        )

        len(sampler)
        return sampler

    def _get_train_sampler(
        self, train_dataset: Dataset | None = None
    ) -> Sampler | None:
        """
        Helper method to get the sampler for training. Handles cases for sample packing
        and curriculum sampling (sequential).

        Returns:
            If the dataset is non-empty, a sampler is returned, the type of which
                depends on the passed training args.
        """
        # from https://github.com/huggingface/transformers/blob/2166b6b4ff09f6dd3867ab982f262f66482aa968/src/transformers/trainer.py#L969C1-L972C24
        if train_dataset is None:
            train_dataset = self.train_dataset
        if train_dataset is None or not has_length(train_dataset):
            return None

        use_sample_packing = self.args.sample_packing and not self.args.pretraining

        if getattr(self.args, "balance_labels", False) and not use_sample_packing:
            flattened = getattr(self.args, "batch_flattening", False)
            collator = self.data_collator
            if flattened:
                if (
                    not isinstance(collator, DataCollatorWithFlattening)
                    or collator.separator_id != -100
                ):
                    raise ValueError(
                        "Label balancing requires the standard flattening collator with separator_id=-100"
                    )
            elif (
                type(collator) not in (DataCollatorForSeq2Seq, HFDataCollatorForSeq2Seq)
                or collator.label_pad_token_id != -100
                or collator.tokenizer.padding_side != "right"
                or collator.padding not in (True, "longest")
            ):
                raise ValueError(
                    "Padded label balancing requires a standard right-padding seq2seq collator "
                    "with longest padding and label_pad_token_id=-100"
                )
            lengths = get_dataset_lengths(train_dataset)
            if "labels" in train_dataset.column_names:
                counts, starts = get_dataset_label_counts(
                    train_dataset.select_columns(["labels"]),
                    shift_labels=flattened
                    or getattr(self, "_loss_shifts_labels", True),
                )
                counts = counts - starts
            elif flattened:
                counts = lengths - 1
            else:
                raise ValueError("Padded label balancing requires tokenized labels")
            return LabelBalancedRandomSampler(
                lengths,
                counts,
                batch_size=self._train_batch_size,
                dp_count=self._data_parallel_size(),
                seed=self.args.data_seed
                if self.args.data_seed is not None
                else self.args.seed,
                batches_per_optimizer_step=self._batches_per_optimizer_step(),
                label_balance_window_optim_steps=getattr(
                    self.args, "label_balance_window_optim_steps", 1
                ),
                length_mode="flattened" if flattened else "padded",
                padding_multiple=getattr(collator, "pad_to_multiple_of", None) or 1,
            )

        # Determine the base sampler first
        if self.args.curriculum_sampling:
            base_sampler = SequentialSampler(train_dataset)
        elif use_sample_packing:
            base_sampler = RandomSampler(train_dataset)
        else:
            # Default to parent class implementation for standard random sampling
            return super()._get_train_sampler(train_dataset)

        # Apply multipack wrapper if needed
        if use_sample_packing:
            return self._create_multipack_sampler(
                base_sampler=base_sampler,
                dataset=train_dataset,
            )

        return base_sampler

    def _get_eval_sampler(self, eval_dataset: Dataset | None = None) -> Sampler | None:
        """
        Helper method to get the sampler for evaluation. Handles sample packing case.

        Returns:
            If the dataset is non-empty, a sampler is returned, the type of which
                depends on the passed training args.
        """
        # from https://github.com/huggingface/transformers/blob/2166b6b4ff09f6dd3867ab982f262f66482aa968/src/transformers/trainer.py#L1065C9-L1066C24
        if eval_dataset is None or not has_length(eval_dataset):
            return None

        # Multipacking enabled if training is enabled and eval is not explicitly disabled
        use_multipack = (
            self.args.sample_packing and self.args.eval_sample_packing is not False
        )

        # Determine the base sampler
        if use_multipack:
            base_sampler = SequentialSampler(eval_dataset)
        else:
            return super()._get_eval_sampler(eval_dataset)

        # Apply multipack wrapper if needed
        if use_multipack:
            return self._create_multipack_sampler(
                base_sampler=base_sampler,
                dataset=eval_dataset,
                is_training=False,
            )

        return base_sampler

    def _get_dataloader(
        self,
        dataset: Dataset,
        description: str,
        batch_size: int,
        sampler_fn: Optional[Callable[[Dataset], torch.utils.data.Sampler]] = None,
        is_training: bool = False,
        dataloader_key: Optional[str] = None,
    ) -> DataLoader:
        """Create a [`~torch.utils.data.DataLoader`] from the given dataset."""

        if (
            getattr(self.args, "balance_labels", False)
            and is_training
            and not self.args.sample_packing
            and isinstance(dataset, torch.utils.data.IterableDataset)
        ):
            raise ValueError("Fixed-count label balancing requires a map-style dataset")

        data_collator = self.data_collator if is_training else self.eval_data_collator

        if isinstance(dataset, datasets.Dataset):
            if is_training:
                if not self.args.sample_packing or self.args.pretraining:
                    dataset = self._remove_unused_columns(
                        dataset, description="training"
                    )
            elif (
                not is_training
                and self.args.sample_packing
                and self.args.eval_sample_packing is not False
            ):
                batch_size = (
                    batch_size
                    if self.args.sample_packing
                    else self.args.per_device_eval_batch_size
                )
            else:
                dataset = self._remove_unused_columns(dataset, description=description)
        else:
            data_collator = self._get_collator_with_removed_columns(
                self.data_collator, description=description
            )

        dataloader_params = {
            "batch_size": batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(dataset, torch.utils.data.IterableDataset):
            dataloader_params["drop_last"] = get_not_null(
                self.args.dataloader_drop_last, True
            )
            if sampler_fn is not None:
                sampler = sampler_fn(dataset)
                if isinstance(sampler, BatchSampler):
                    # batch_size and batch_sampler are mutually exclusive
                    dataloader_params["batch_sampler"] = sampler
                    del dataloader_params["batch_size"]
                    del dataloader_params["drop_last"]
                else:
                    dataloader_params["sampler"] = sampler

            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor
            if is_training:
                dataloader_params["worker_init_fn"] = partial(
                    seed_worker,
                    num_workers=self.args.dataloader_num_workers,
                    rank=self.args.process_index,
                )
        if self.args.sample_packing and (
            (is_training and not self.args.pretraining)
            or (not is_training and self.args.eval_sample_packing is not False)
        ):
            self.accelerator.even_batches = False

        if dataset.column_names and "length" in dataset.column_names:
            dataset = dataset.remove_columns(["length"])

        if (
            dataset.column_names
            and "position_ids" in dataset.column_names
            and "attention_mask" in dataset.column_names
            and self.args.sample_packing
            and self.args.sample_packing_drop_attention_mask
        ):
            dataset = dataset.remove_columns(["attention_mask"])

        dataloader = DataLoader(dataset, **dataloader_params)

        # Accelerator.free_memory() will destroy the references, so
        # we need to store the non-prepared version for eval dataloaders.
        # fmt: off
        if dataloader_key is not None and self.args.dataloader_persistent_workers:
            if hasattr(self, "_eval_dataloaders"):
                self._eval_dataloaders[dataloader_key] = dataloader  # type: ignore
            else:
                self._eval_dataloaders = {dataloader_key: dataloader}
        # fmt: on

        return self.accelerator.prepare(dataloader)

    def _get_bench_sampler(
        self, bench_dataset: Dataset
    ) -> torch.utils.data.Sampler | None:
        if self.args.world_size <= 1:
            return SequentialSampler(bench_dataset)
        return None

    def get_bench_dataloader(
        self,
        bench_dataset: Dataset,
    ) -> DataLoader:
        dataloader_params = {
            "batch_size": self.args.eval_batch_size,
            "collate_fn": self.bench_data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
        }
        if self.args.dataloader_prefetch_factor:
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        if not isinstance(bench_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_bench_sampler(bench_dataset)
            dataloader_params["drop_last"] = self.args.dataloader_drop_last

        return DataLoader(bench_dataset, **dataloader_params)
        # return self.accelerator.prepare(DataLoader(bench_dataset, **dataloader_params))

    def _deepspeed_sequence_parallel_group(self):
        """DeepSpeed Ulysses (ALST) SP group, or ``None`` when CP is not mapped onto it."""
        pc = getattr(self.accelerator, "parallelism_config", None)
        if (
            pc is None
            or getattr(pc, "sp_backend", None) != "deepspeed"
            or (getattr(pc, "sp_size", 1) or 1) <= 1
        ):
            return None
        from deepspeed.utils import groups

        return groups._get_sequence_parallel_group()

    @override
    def get_batch_samples(self, epoch_iterator, num_batches, device):
        dropout = self._label_dropout
        if dropout is None:
            return super().get_batch_samples(epoch_iterator, num_batches, device)
        step, rank = self.state.global_step, self.args.process_index
        if self.args.label_keep_prob_normalize == "original":
            # count trained tokens before masking so other tokens' weights are unchanged
            batch_samples, num_items_in_batch = super().get_batch_samples(
                epoch_iterator, num_batches, device
            )
            for micro_step, batch in enumerate(batch_samples):
                dropout.apply(batch, dropout.generator(step, rank, micro_step))
            return batch_samples, num_items_in_batch
        return super().get_batch_samples(
            dropout.iter_applied(epoch_iterator, num_batches, step, rank),
            num_batches,
            device,
        )

    @override
    def _get_num_items_in_batch(self, batch_samples, device):
        count = super()._get_num_items_in_batch(batch_samples, device)
        pc = getattr(self.accelerator, "parallelism_config", None)
        if self._deepspeed_sequence_parallel_group() is not None:
            return None  # transformers' Ulysses loss already weights by valid tokens
        if (
            count is None
            or pc is None
            or getattr(pc, "tp_size", 1) <= 1
            or self.args.average_tokens_across_devices
        ):
            return count
        # transformers floors the count by tp*cp expecting a gradient all-reduce over the TP
        # ranks; here TP ranks never reduce with each other (FSDP shards on the data axes
        # only), so recount and keep only the CP share
        labels_for_count = [
            batch["shift_labels"]
            if "shift_labels" in batch
            else batch["labels"][..., 1:]
            if getattr(self, "_loss_shifts_labels", False)
            else batch["labels"]
            for batch in batch_samples
        ]
        count = sum(labels.ne(-100).sum() for labels in labels_for_count)
        if torch.is_tensor(count):
            count = count.to(device)
        cp_size = pc.non_data_parallel_size // pc.tp_size
        return count // cp_size if cp_size > 1 else count

    def _accumulate_token_counts(self, inputs):
        tokens = inputs["labels"] if "labels" in inputs else inputs["input_ids"]
        if self._tkps_trainable_acc is None or self._tkps_state is not self.state:
            # auto_find_batch_size retries with a fresh state; restored counts are cross-rank sums.
            restored = getattr(self.state, "tokens", None) or {}
            self._tkps_restored = (
                int(torch.as_tensor(restored.get("trainable", 0)).item()),
                int(torch.as_tensor(restored.get("total", 0)).item()),
            )
            self._tkps_trainable_acc = torch.zeros(
                (), dtype=torch.int64, device=tokens.device
            )
            self._tkps_total_acc = 0
            self._tkps_state = self.state
        self._tkps_trainable_acc += (tokens != -100).sum()
        self._tkps_total_acc += tokens.numel()

    def _sync_token_counts(self):
        """Reduce the per-rank token counters into state.tokens; one sync per call.

        Collective: every rank must call it (log and checkpoint save both do).
        """
        if getattr(self, "_tkps_trainable_acc", None) is None:
            return
        counts = torch.stack(
            [
                self._tkps_trainable_acc,
                torch.tensor(
                    self._tkps_total_acc,
                    dtype=torch.int64,
                    device=self._tkps_trainable_acc.device,
                ),
            ]
        )
        if is_distributed():
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
        trainable, total = counts.tolist()
        self.state.tokens = {
            "trainable": torch.tensor(self._tkps_restored[0] + trainable),
            "total": torch.tensor(self._tkps_restored[1] + total),
        }

    def _maybe_inject_mm_token_type_ids(self, inputs):
        # Gemma4 requires mm_token_type_ids even for text-only batches.
        if (
            self._inject_mm_token_type_ids
            and "mm_token_type_ids" not in inputs
            and "input_ids" in inputs
        ):
            inputs["mm_token_type_ids"] = torch.zeros_like(inputs["input_ids"])

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        # use one's weighted cross entropy loss calc
        # if self.args.sample_packing:
        #     labels = inputs.pop("labels")
        #     outputs = model(**inputs)
        #     loss = trainer_weighted_loss(outputs, labels, shift_labels=True)
        #     return (loss, outputs) if return_outputs else loss

        if self.args.include_tkps and model.training:
            self._accumulate_token_counts(inputs)

        self._maybe_inject_mm_token_type_ids(inputs)

        # Gemma4 (and Gemma3): transformers' masking_utils detects packed sequences
        # from position_ids, but only when attention_mask is None.  When sample
        # packing is active the collator provides an all-ones attention_mask that
        # prevents this detection — remove it so the model builds the correct
        # per-sequence causal masks.
        if (
            self.args.sample_packing
            and self._model_type in ("gemma4", "gemma3", "gemma4_unified")
            and "attention_mask" in inputs
            and "position_ids" in inputs
        ):
            del inputs["attention_mask"]

        if self.args.orpo_alpha:
            return self.orpo_compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )

    @override
    def _prepare_context_parallel_inputs(self, model, inputs):
        """Disable HF Trainer's CP splitting when Axolotl's ring_attn handles it."""
        from axolotl.monkeypatch.models.mamba_utils import is_cp_active

        if is_cp_active():
            return contextlib.nullcontext, inputs
        return super()._prepare_context_parallel_inputs(model, inputs)

    @override
    def evaluate(self, *args, **kwargs):
        LOG.info("Running evaluation step...")
        return super().evaluate(*args, **kwargs)

    @override
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        self._maybe_inject_mm_token_type_ids(inputs)
        return super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys=ignore_keys
        )

    @staticmethod
    def orpo_concatenate_inputs(inputs, label_pad_token=-100, pad_token=0, device=None):
        concatenated_batch = {}

        max_length = max(inputs["input_ids"].shape[1], inputs["rejected_ids"].shape[1])
        # Concatenate positive and negative inputs
        concatenated_batch["input_ids"] = pad_to_length(
            inputs["input_ids"], max_length, pad_token
        )
        concatenated_batch["rejected_ids"] = pad_to_length(
            inputs["rejected_ids"], max_length, pad_token
        )
        concatenated_batch["labels"] = pad_to_length(
            inputs["labels"], max_length, label_pad_token
        )
        concatenated_batch["rejected_labels"] = pad_to_length(
            inputs["rejected_labels"], max_length, label_pad_token
        )
        concatenated_batch["attention_mask"] = pad_to_length(
            inputs["attention_mask"], max_length, 0
        )
        concatenated_batch["rejected_attention_mask"] = pad_to_length(
            inputs["rejected_attention_mask"], max_length, 0
        )
        concatenated_batch["prompt_attention_mask"] = pad_to_length(
            inputs["prompt_attention_mask"], max_length, 0
        ).to(device=device)

        input_ids = torch.cat(
            [concatenated_batch["input_ids"], concatenated_batch["rejected_ids"]],
            dim=0,
        ).to(device=device)
        attention_mask = torch.cat(
            [
                concatenated_batch["attention_mask"],
                concatenated_batch["rejected_attention_mask"],
            ],
            dim=0,
        ).to(device=device)
        labels = torch.cat(
            [concatenated_batch["labels"], concatenated_batch["rejected_labels"]], dim=0
        ).to(device=device)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "prompt_attention_mask": concatenated_batch["prompt_attention_mask"],
        }

    def orpo_compute_custom_loss(self, logits, labels):
        logits = logits.contiguous()
        loss = 0.0

        if labels is not None:
            # move labels to correct device to enable model parallelism
            labels = labels.to(logits.device)
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Flatten the tokens
            loss = self.loss_fct(shift_logits.transpose(2, 1), shift_labels).mean(
                dim=-1
            )

        return loss

    def orpo_compute_logps(
        self, prompt_attention_mask, chosen_inputs, chosen_attention_mask, logits
    ):
        # Get the shape of chosen_attention_mask[:, :-1]
        chosen_shape = chosen_attention_mask[:, :-1].shape

        # Calculate the padding size
        pad_length = chosen_shape[1] - (prompt_attention_mask.shape[1] - 1)

        # Pad prompt_attention_mask with zeros to match the desired shape
        prompt_attention_mask_padded = torch.nn.functional.pad(
            prompt_attention_mask[:, 1:], (0, pad_length), mode="constant", value=0
        )

        # Perform the subtraction operation
        mask = chosen_attention_mask[:, :-1] > prompt_attention_mask_padded

        per_token_logps = torch.gather(
            logits[:, :-1, :].log_softmax(-1),
            dim=2,
            index=(mask * chosen_inputs[:, 1:]).unsqueeze(2),
        ).squeeze(2)
        return torch.mul(per_token_logps, mask).sum(dim=1) / mask.sum(dim=1)

    def orpo_compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        concat_inputs = AxolotlTrainer.orpo_concatenate_inputs(
            inputs,
            label_pad_token=-100,
            pad_token=self.tokenizer.pad_token_id,
            device=self.accelerator.device,
        )

        # Perform a single forward pass
        forward_kwargs = {
            "input_ids": concat_inputs["input_ids"],
            "attention_mask": concat_inputs["attention_mask"],
            "labels": concat_inputs["labels"],
        }
        if "mm_token_type_ids" in concat_inputs:
            forward_kwargs["mm_token_type_ids"] = concat_inputs["mm_token_type_ids"]
        else:
            self._maybe_inject_mm_token_type_ids(forward_kwargs)

        outputs = model(
            **forward_kwargs,
            output_hidden_states=True,
        )

        # Split the outputs for positive and negative examples
        outputs_pos, outputs_neg = outputs.logits.chunk(2)

        # Calculate NLL loss
        pos_loss = self.orpo_compute_custom_loss(
            logits=outputs_pos, labels=concat_inputs["input_ids"].chunk(2)[0]
        )

        # Calculate Log Probability
        pos_prob = self.orpo_compute_logps(
            prompt_attention_mask=concat_inputs["prompt_attention_mask"],
            chosen_inputs=concat_inputs["input_ids"].chunk(2)[0],
            chosen_attention_mask=concat_inputs["attention_mask"].chunk(2)[0],
            logits=outputs_pos,
        )
        neg_prob = self.orpo_compute_logps(
            prompt_attention_mask=concat_inputs["prompt_attention_mask"],
            chosen_inputs=concat_inputs["input_ids"].chunk(2)[1],
            chosen_attention_mask=concat_inputs["attention_mask"].chunk(2)[1],
            logits=outputs_neg,
        )

        # Calculate log odds
        log_odds = (pos_prob - neg_prob) - (
            torch.log(1 - torch.exp(pos_prob)) - torch.log(1 - torch.exp(neg_prob))
        )
        sig_ratio = torch.nn.functional.sigmoid(log_odds)
        ratio = torch.log(sig_ratio)

        # Calculate the Final Loss
        loss = torch.mean(pos_loss - self.args.orpo_alpha * ratio).to(
            dtype=torch.bfloat16
        )

        metrics = {}
        metrics["chosen_geometric_mean"] = torch.mean(pos_prob).cpu().item()
        metrics["rejected_geometric_mean"] = torch.mean(neg_prob).cpu().item()
        metrics["log_odds_ratio"] = torch.mean(ratio).cpu().item()
        metrics["log_odds"] = torch.mean(log_odds).cpu().item()
        self.store_metrics(metrics, train_eval="train")

        return (loss, outputs_pos) if return_outputs else loss

    @wraps(Trainer.push_to_hub)
    def push_to_hub(self, *args, **kwargs) -> str:
        """
        Overwrite the `push_to_hub` method in order to force-add the tags when pushing the
        model on the Hub. Please refer to `~transformers.Trainer.push_to_hub` for more details.
        """
        kwargs = sanitize_kwargs_for_ds_tagging(
            dataset_tags=self.dataset_tags, kwargs=kwargs
        )
        kwargs = sanitize_kwargs_for_tagging(tag_names=self.tag_names, kwargs=kwargs)

        return super().push_to_hub(*args, **kwargs)

    @wraps(Trainer.create_accelerator_and_postprocess)
    def create_accelerator_and_postprocess(self):
        # cleanup the PartialState states so Accelerate automatically configures everything from the env vars
        accelerator_config = self.args.accelerator_config.to_dict()
        use_configured_state = accelerator_config.get("use_configured_state", False)
        if not use_configured_state:
            AcceleratorState._reset_state(reset_partial_state=True)
            # the reset drops the CPU choice TrainingArguments made for use_cpu
            if self.args.use_cpu:
                PartialState(cpu=True)

        super().create_accelerator_and_postprocess()
        self._skip_placement_of_host_resident_models()

    def _skip_placement_of_host_resident_models(self):
        """Keep accelerate's ``model.to(device)`` from pulling ``ple_cpu_offload``
        parameters into VRAM; the loader has already placed everything else."""
        prepare_model = self.accelerator.prepare_model

        @wraps(prepare_model)
        def _prepare_model(model, device_placement=None, evaluation_mode=False):
            if device_placement is None and host_resident_no_placement_params(model):
                device_placement = False
            return prepare_model(
                model,
                device_placement=device_placement,
                evaluation_mode=evaluation_mode,
            )

        self.accelerator.prepare_model = _prepare_model

    def additional_accelerator_args(
        self,
        fp8: bool = False,
        fp8_recipe: str = DEFAULT_FP8_RECIPE,
        enable_fsdp_float8_all_gather: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        ret_kwargs: dict[str, Any] = {}
        if fp8:
            from accelerate.utils import AORecipeKwargs

            from axolotl.core.fp8 import build_fp8_linear_config

            config = build_fp8_linear_config(
                fp8_recipe=fp8_recipe,
                enable_fsdp_float8_all_gather=enable_fsdp_float8_all_gather,
            )

            # Trainer already set kwargs_handlers; overwriting drops every ddp_* setting.
            handlers = list(kwargs.get("kwargs_handlers") or [])
            handlers.append(AORecipeKwargs(config=config))  # type: ignore

            ret_kwargs["mixed_precision"] = "fp8"
            ret_kwargs["kwargs_handlers"] = handlers
            os.environ["ACCELERATE_MIXED_PRECISION"] = "fp8"

        return ret_kwargs

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """
        Log `logs` on the various objects watching training, including stored metrics.

        Args:
            logs: The values to log.
            start_time: The start of training.
        """
        # logs either has 'loss' or 'eval_loss'
        train_eval = "train" if "loss" in logs else "eval"
        metric_ndigits = int(os.getenv("AXOLOTL_METRIC_NDIGITS", "5"))

        eval_prefix = getattr(self, "_eval_metric_key_prefix", None) or "eval"

        for key, metric_data in self._stored_metrics[train_eval].items():
            values = torch.tensor(metric_data["values"])  # type: ignore[arg-type]
            reduction_type = metric_data["reduction"]

            fn = REDUCTION_FNS.get(reduction_type)
            if fn is None:
                raise NotImplementedError(
                    "Metric reduction must be one of [mean, min, max, sum]"
                )
            if train_eval == "eval" and key.startswith("eval_"):
                key = eval_prefix + key[len("eval") :]
            logs[key] = round(fn(values).item(), metric_ndigits)

        if self.reports_token_perplexity and "loss" in logs:
            try:
                logs["ppl"] = round(math.exp(logs["loss"]), metric_ndigits)
            except OverflowError:
                logs["ppl"] = float("inf")
        if self.reports_token_perplexity and f"{eval_prefix}_loss" in logs:
            try:
                logs[f"{eval_prefix}_ppl"] = round(
                    math.exp(logs[f"{eval_prefix}_loss"]), metric_ndigits
                )
            except OverflowError:
                logs[f"{eval_prefix}_ppl"] = float("inf")

        if is_main_process():
            # Add memory usage
            try:
                active, allocated, reserved = get_gpu_memory_usage()
                logs["memory/max_active (GiB)"] = round(active, 2)
                logs["memory/max_allocated (GiB)"] = round(allocated, 2)
                logs["memory/device_reserved (GiB)"] = round(reserved, 2)
            except (ValueError, TypeError, FileNotFoundError):
                pass

        if self.args.include_tkps and train_eval == "train":
            self._sync_token_counts()
        if (
            self.args.include_tkps
            and train_eval == "train"
            and hasattr(self.state, "tokens")
        ):
            if "trainable" in self.state.tokens:
                now = time.perf_counter()
                curr_trainable = float(self.state.tokens["trainable"].item())
                elapsed = (
                    now - self._tkps_prev_time
                    if self._tkps_prev_time is not None
                    else 0.0
                )
                rate = trainable_tokens_per_sec_per_gpu(
                    self._tkps_prev_trainable,
                    curr_trainable,
                    get_world_size(),
                    elapsed,
                )
                if rate is not None:
                    logs["tokens/train_per_sec_per_gpu"] = round(rate, 2)
                self._tkps_prev_trainable = curr_trainable
                self._tkps_prev_time = now
                logs["tokens/trainable"] = int(curr_trainable)
            if "total" in self.state.tokens:
                logs["tokens/total"] = int(self.state.tokens["total"].item())

        del self._stored_metrics[train_eval]

        return super().log(logs, start_time)

    def store_metrics(
        self,
        metrics: dict[str, float] | dict[str, tuple[int | float, str]],
        train_eval: Literal["train", "eval"] = "train",
        reduction: Literal["mean", "min", "max", "sum"] = "mean",
    ) -> None:
        """
        Store metrics with specified reduction type.

        Args:
            metrics: Dictionary of metric names to values, or metric names to (value,
                reduction_type) tuples.
            train_eval: Whether this is for training or evaluation.
        """
        for key, value in metrics.items():
            if isinstance(value, tuple):
                value, _reduction = value  # type: ignore[assignment]
            else:
                value, _reduction = value, reduction

            self._stored_metrics[train_eval][key]["values"].append(value)
            self._stored_metrics[train_eval][key]["reduction"] = _reduction

    def _is_fsdp2_checkpoint_save_enabled(self) -> bool:
        cfg = getattr(self, "axolotl_cfg", None)
        cfg_fsdp2 = bool(
            cfg and (getattr(cfg, "fsdp_config", None) or getattr(cfg, "fsdp", None))
        )
        return bool(getattr(self, "is_fsdp_enabled", False) or cfg_fsdp2)

    @staticmethod
    def _is_fsdp2_quantized_param(param) -> bool:
        quant_names = {"NVFP4Tensor", "Float8Tensor", "MXTensor"}
        tensor = getattr(param, "_local_tensor", param)
        return (
            type(tensor).__name__ in quant_names
            or type(getattr(tensor, "data", None)).__name__ in quant_names
        )

    def _save_gathered_lora_adapter(self, model, output_dir) -> bool:
        """Save just the LoRA adapter (gathered via DTensor.full_tensor) when the default
        checkpoint would not carry it whole: the experts are EP-sharded (neither the FSDP
        full-state-dict gather nor the DCP sharded save gathers across the EP axis), or the
        run is FSDP2 + a quantized (NVFP4/Float8) frozen base, where the DCP sharded save raises
        "Failed to validate global plan". Returns True if it handled the save, else False (caller
        falls back to the normal checkpoint path).
        """
        cfg = getattr(self, "axolotl_cfg", None)
        ep_size = (getattr(cfg, "expert_parallel_size", 1) or 1) if cfg else 1
        plugin = getattr(getattr(self.accelerator, "state", None), "fsdp_plugin", None)
        if (
            ep_size > 1
            and getattr(plugin, "fsdp_version", None) == 2
            and "FULL_STATE_DICT" in str(getattr(plugin, "state_dict_type", ""))
        ):
            return False
        if ep_size <= 1 and not self._is_fsdp2_checkpoint_save_enabled():
            return False
        try:
            from peft import PeftModel

            unwrapped = self.accelerator.unwrap_model(model)
            if not isinstance(unwrapped, PeftModel):
                return False
            if ep_size > 1:
                from axolotl.integrations.expert_parallel.plugin import (
                    ExpertParallelPlugin,
                )
                from axolotl.integrations.expert_parallel.shard import (
                    save_ep_lora_adapter,
                )

                ep_group = ExpertParallelPlugin._resolve_ep_group(cfg)
                if save_ep_lora_adapter(unwrapped, output_dir, ep_group):
                    return True
            if not self._is_fsdp2_checkpoint_save_enabled():
                return False
            # quantized base? (torchao tensor-subclass DTensors — what breaks DCP). Handle DTensor
            # by inspecting the local tensor.
            has_quant = any(
                self._is_fsdp2_quantized_param(p) for p in unwrapped.parameters()
            )
            if not has_quant:
                return False
            from axolotl.integrations.expert_parallel.shard import (
                save_fsdp2_lora_adapter,
            )

            return bool(save_fsdp2_lora_adapter(unwrapped, output_dir))
        except Exception as exc:  # pylint: disable=broad-except
            LOG.warning(
                "Gathered LoRA adapter save failed (%s); falling back to default save.",
                exc,
            )
            return False

    # this override writes before reaching the mixins, so it opens the retry scope itself
    @with_checkpoint_write_retry
    def _save_checkpoint(self, model, trial, **kwargs):
        # make sure the checkpoint dir exists, since trainer is flakey
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)
        os.makedirs(output_dir, exist_ok=True)

        if getattr(self.args, "include_tkps", False):
            self._sync_token_counts()

        if getattr(self, "_balanced_sampler_state", None) and self.args.should_save:
            saved = dict(self._balanced_sampler_state)
            try:
                saved["resume_epoch"] = int(self.state.epoch)
                offset = (
                    (self.state.epoch - saved["epoch"]) * saved["steps_in_epoch"]
                    if saved["resume_epoch"] == saved["epoch"]
                    else 0
                )
                saved["consumed_batches"] = self._validated_balanced_offset(
                    offset, saved["steps_in_epoch"]
                )
            except (ValueError, TypeError, OverflowError) as exc:
                saved["replay_error"] = str(exc)
                LOG.warning(
                    "Saving checkpoint without exact balanced-sampler replay metadata: %s. "
                    "Resume requires ignore_data_skip: true, which does not restore the previous data position.",
                    exc,
                )
            sampler_path = os.path.join(output_dir, "balanced_sampler.json")
            retry_call(sampler_path, _write_json, sampler_path, saved, indent=2)

        # EP-sharded expert LoRA is never gathered by the FSDP/DCP saves, and FSDP2 + a quantized
        # (NVFP4/Float8) frozen base breaks the DCP sharded save ("Failed to validate global plan").
        # For a PEFT (LoRA) run we only need the adapter, so gather it directly and skip the DCP save.
        if self._save_gathered_lora_adapter(model, output_dir):
            # The adapter is written above in place of the DCP model state. Still persist the
            # optimizer/scheduler/scaler/RNG and trainer state so the checkpoint stays RESUMABLE —
            # only the trainable adapter carries optimizer state (the quantized base is frozen), so
            # these saves don't touch the unvalidatable NVFP4 DTensors. Defensive: if any of them
            # fails under FSDP2, keep the (already-written) adapter rather than aborting the save.
            try:
                if not self.args.save_only_model:
                    self._save_optimizer_and_scheduler(output_dir)
                    self._save_scaler(output_dir)
                    self._save_rng_state(output_dir)
                if self.args.should_save:
                    # "trainer_state.json" is HF's canonical resume file (global_step, epoch, ...).
                    self.state.save_to_json(
                        os.path.join(output_dir, "trainer_state.json")
                    )
            except Exception as exc:  # pylint: disable=broad-except
                LOG.warning(
                    "Could not persist optimizer/RNG/trainer state for %s (%s); the checkpoint is "
                    "adapter-only and not resumable.",
                    output_dir,
                    exc,
                )
            gc.collect()
            return None

        # Save total_tokens state if tracking is enabled
        if self.args.include_tkps and hasattr(self.state, "tokens"):
            tokens_state = {
                "total": int(torch.as_tensor(self.state.tokens.get("total", 0)).item()),
                "trainable": int(
                    torch.as_tensor(self.state.tokens.get("trainable", 0)).item()
                ),
            }
            tokens_state_path = os.path.join(output_dir, TOKENS_STATE_FILE)
            retry_call(tokens_state_path, _write_json, tokens_state_path, tokens_state)

        engine = getattr(self, "model_wrapped", None)
        save_checkpoint = getattr(engine, "save_checkpoint", None)
        has_quantized_frozen_base = any(
            not parameter.requires_grad and self._is_fsdp2_quantized_param(parameter)
            for parameter in model.parameters()
        ) or bool(getattr(model, "_axolotl_native_nvfp4_zero3_components", ()))
        exclude_frozen = (
            self.is_deepspeed_enabled
            and getattr(model, "_axolotl_native_nvfp4_deepspeed_prepared", False)
            and has_quantized_frozen_base
            and any(parameter.requires_grad for parameter in model.parameters())
            and save_checkpoint is not None
            and "exclude_frozen_parameters"
            in inspect.signature(save_checkpoint).parameters
        )
        missing = object()
        previous = getattr(engine, "__dict__", {}).get("save_checkpoint", missing)
        if exclude_frozen:

            def save_without_frozen(*args, **checkpoint_kwargs):
                checkpoint_kwargs.setdefault("exclude_frozen_parameters", True)
                return save_checkpoint(*args, **checkpoint_kwargs)

            engine.save_checkpoint = save_without_frozen
        try:
            result = super()._save_checkpoint(model, trial, **kwargs)
        finally:
            if exclude_frozen:
                if previous is missing:
                    del engine.save_checkpoint
                else:
                    engine.save_checkpoint = previous

        # Reclaim VRAM held by the FSDP full-state-dict gather.
        clear_device_cache(garbage_collection=True)

        return result

    # TODO(wing): remove once https://github.com/huggingface/transformers/pull/39866/files is merged
    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        # save_model calls _save on every rank; non-writers only stay to join the load-time TP gathers
        if not self.args.should_save and not getattr(
            self, "is_distributed_loading_by_transformers", False
        ):
            return
        os.makedirs(output_dir, exist_ok=True)
        LOG.info(f"Saving model checkpoint to {output_dir}")
        self._save_fsdp2_model_only_checkpoint(output_dir, state_dict)

        # fix for Context Parallel save: CP eval invalidates tensor storage
        # pointers, so clone to CPU to get fresh valid storage for safetensors
        if (
            state_dict is not None
            and self.axolotl_cfg
            and self.axolotl_cfg.context_parallel_size
            and self.axolotl_cfg.context_parallel_size > 1
        ):
            state_dict = {
                k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                for k, v in state_dict.items()
            }

        supported_classes = (
            (PreTrainedModel,)
            if not is_peft_available()
            else (PreTrainedModel, PeftModel)
        )
        save_kwargs = {}
        if getattr(self, "is_fsdp_enabled", False) and is_peft_available():
            unwrapped = (
                self.model
                if isinstance(self.model, supported_classes)
                else self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
            )
            if isinstance(unwrapped, PeftModel):
                from axolotl.monkeypatch.accelerate.fsdp2_checkpoint import (
                    peft_save_embedding_layers,
                )

                save_kwargs["save_embedding_layers"] = peft_save_embedding_layers(
                    unwrapped
                )
        # Save a trained model and configuration using `save_pretrained()`.
        # They can then be reloaded using `from_pretrained()`
        if not isinstance(self.model, supported_classes):
            if state_dict is None:
                state_dict = self.model.state_dict()

            if isinstance(
                self.accelerator.unwrap_model(self.model, keep_torch_compile=False),
                supported_classes,
            ):
                self.accelerator.unwrap_model(
                    self.model, keep_torch_compile=False
                ).save_pretrained(
                    output_dir,
                    state_dict=state_dict,
                    is_main_process=self.accelerator.is_main_process,
                    **save_kwargs,
                )
            elif self.args.should_save:
                LOG.info(
                    "Trainer.model is not a `PreTrainedModel`, only saving its state dict."
                )
                safetensors.torch.save_file(
                    state_dict,
                    os.path.join(output_dir, SAFE_WEIGHTS_NAME),
                    metadata={"format": "pt"},
                )
        else:
            self.model.save_pretrained(
                output_dir,
                state_dict=state_dict,
                is_main_process=self.accelerator.is_main_process,
                **save_kwargs,
            )

        if not self.args.should_save:
            return

        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        elif (
            self.data_collator is not None
            and hasattr(self.data_collator, "tokenizer")
            and self.data_collator.tokenizer is not None
        ):
            LOG.info(
                "Saving Trainer.data_collator.tokenizer by default as Trainer.processing_class is `None`"
            )
            self.data_collator.tokenizer.save_pretrained(output_dir)

        # Good practice: save your training arguments together with the trained model
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))
