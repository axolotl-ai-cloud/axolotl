"""
HF Trainer callback for creating pytorch profiling snapshots
"""

from pathlib import Path
from pickle import dump  # nosec B403

import torch
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)


def _rank_suffix() -> str:
    """Distinguish per-rank artifacts; ranks share one output_dir."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() > 1:
            return f"_rank{torch.distributed.get_rank()}"
    return ""


def _device_memory():
    """``torch.cuda.memory``, or ``torch.xpu.memory`` on an Intel GPU."""
    if not torch.cuda.is_available() and torch.xpu.is_available():
        return torch.xpu.memory
    return torch.cuda.memory


def _device_activity():
    if not torch.cuda.is_available() and torch.xpu.is_available():
        return torch.profiler.ProfilerActivity.XPU
    return torch.profiler.ProfilerActivity.CUDA


class PytorchProfilerCallback(TrainerCallback):
    """
    PyTorch Profiler callback to create snapshots of GPU memory usage at specified steps.

    Also runs torch.profiler to produce a Chrome trace for timing analysis.
    """

    def __init__(self, steps_to_profile: int = 5, profiler_steps_start: int = 0):
        # steps are 0 indexed, so to start at 0-th step, we start at beginning of first step,
        # and finish at end of last step, so 5 steps_to_profile is steps [0, 1, 2, 3, 4]
        self.profiler_steps_end = profiler_steps_start + steps_to_profile - 1
        if profiler_steps_start == 0:
            # start recording memory allocations before everything is allocated, because if we start
            # at the beginning of step 0, we won't have any memory allocations in the traces
            _device_memory()._record_memory_history(enabled="all", stacks="all")
            profiler_steps_start = -1
        self.profiler_steps_start = profiler_steps_start
        self._profiler = None

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if state.global_step == self.profiler_steps_start:
            _device_memory()._record_memory_history(enabled="all", stacks="all")

        # Start torch.profiler on the first profiled step
        if state.global_step == max(self.profiler_steps_start, 0):
            profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    _device_activity(),
                ],
                record_shapes=True,
                profile_memory=True,
                with_stack=True,
            )
            profiler.__enter__()
            self._profiler = profiler

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if state.global_step == self.profiler_steps_end:
            snapshot = _device_memory()._snapshot()
            with open(
                Path(args.output_dir) / f"snapshot{_rank_suffix()}.pickle", "wb"
            ) as fout:
                dump(snapshot, fout)

            # stop recording memory allocations now
            _device_memory()._record_memory_history(enabled=None)

            # Stop and export torch.profiler trace
            if self._profiler is not None:
                self._profiler.__exit__(None, None, None)
                trace_path = (
                    Path(args.output_dir) / f"profiler_trace{_rank_suffix()}.json"
                )
                self._profiler.export_chrome_trace(str(trace_path))
                self._profiler = None

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        # make sure to record if we happen to have more steps than steps to profile
        if (
            state.global_step >= self.profiler_steps_start
            and state.global_step < self.profiler_steps_end
        ):
            snapshot = _device_memory()._snapshot()
            with open(
                Path(args.output_dir) / f"snapshot{_rank_suffix()}.pickle", "wb"
            ) as fout:
                dump(snapshot, fout)

            # stop recording memory allocations now
            _device_memory()._record_memory_history(enabled=None)

        if self._profiler is not None:
            self._profiler.__exit__(None, None, None)
            trace_path = Path(args.output_dir) / f"profiler_trace{_rank_suffix()}.json"
            self._profiler.export_chrome_trace(str(trace_path))
            self._profiler = None
