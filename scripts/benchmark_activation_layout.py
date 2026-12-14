"""Compare activation latency and allocation against a Git revision on CUDA.

Run from the repository root with PYTHONPATH=src. Backward inputs are zeros so
repeated in-place calls remain finite without timing input restoration.
"""

import argparse
import importlib.util
import json
import shutil
import subprocess  # nosec B404
import tempfile
from functools import partial
from pathlib import Path

import torch
import triton.testing

from axolotl.kernels import geglu, swiglu


def load_baseline(root, revision, name):
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is required to load the baseline revision")
    source = subprocess.check_output(  # nosec B603
        [git, "show", f"{revision}:src/axolotl/kernels/{name}.py"], text=True
    )
    source = source.replace(
        'register_kernel_op("', 'register_kernel_op("bench_baseline_'
    )
    path = root / f"baseline_{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(f"baseline_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs(rows, width, layout, dtype):
    def zeros(*shape):
        return torch.zeros(shape, dtype=dtype, device="cuda")

    if layout == "contiguous":
        return tuple(zeros(rows, width) for _ in range(3))
    if layout == "chunk":
        gate, up = zeros(rows, width * 2).chunk(2, -1)
        return zeros(rows, width), gate, up
    if layout == "all_strided":
        return tuple(zeros(rows, width * 2)[:, ::2] for _ in range(3))
    if layout == "transposed":
        return tuple(zeros(width, rows).T for _ in range(3))
    if layout == "expanded":
        return tuple(zeros(1, width).expand(rows, width) for _ in range(3))
    if layout == "mixed":
        return (
            zeros(rows, width),
            zeros(1, width).expand(rows, width),
            zeros(rows, width),
        )
    raise ValueError(layout)


def measure(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del result
    graph_ms = triton.testing.do_bench_cudagraph(fn, rep=100)
    eager_ms = triton.testing.do_bench(fn, warmup=50, rep=150, return_mode="median")
    return {
        "graph_us": graph_ms * 1000,
        "eager_us": eager_ms * 1000,
        "extra_peak_mib": peak / 2**20,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", default=["512x4096", "8192x14336"])
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=[
            "contiguous",
            "chunk",
            "all_strided",
            "transposed",
            "expanded",
            "mixed",
        ],
    )
    parser.add_argument("--kinds", nargs="+", default=["swiglu", "geglu", "geglu_tanh"])
    args = parser.parse_args()
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "baseline_ref": args.baseline_ref,
        "dtype": "bfloat16",
        "results": [],
    }
    with tempfile.TemporaryDirectory(prefix="activation-baseline-") as temp:
        baselines = {
            name: load_baseline(Path(temp), args.baseline_ref, name)
            for name in ("swiglu", "geglu")
        }
        for shape in args.shapes:
            rows, width = map(int, shape.split("x"))
            for layout in args.layouts:
                tensors = inputs(rows, width, layout, torch.bfloat16)
                for kind in args.kinds:
                    name = "swiglu" if kind == "swiglu" else "geglu"
                    options = () if name == "swiglu" else (kind == "geglu_tanh",)
                    current = swiglu if name == "swiglu" else geglu
                    for direction in ("forward", "backward"):
                        call_args = tensors[1:] if direction == "forward" else tensors
                        record = {
                            "shape": shape,
                            "layout": layout,
                            "kind": kind,
                            "direction": direction,
                        }
                        for label, module in (
                            ("baseline", baselines[name]),
                            ("updated", current),
                        ):
                            op = getattr(module, f"{name}_{direction}")
                            record[label] = measure(partial(op, *call_args, *options))
                        report["results"].append(record)
                        print(json.dumps(record), flush=True)
                        args.output.write_text(json.dumps(report, indent=2) + "\n")
                del tensors


if __name__ == "__main__":
    main()
