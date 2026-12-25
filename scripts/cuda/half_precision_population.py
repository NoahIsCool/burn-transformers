#!/usr/bin/env python3
"""Compare half-precision logits of this crate and of Transformers on one CUDA device.

The half-precision gates judge three short prompts, and a single position often
decides a prompt's maximum. When a gate exceeds its bound, this script shows
whether the crate is less accurate than the official graphs or whether that one
position was an unlucky draw: it evaluates many token rows with every graph on
the same GPU and compares each with one F32 (or F64) official truth.

Three subcommands, run in this order by ``gpu.sh population:<checkpoint>:<dtype>``:

``tokens``
    writes ``tokens.json``: evenly spaced windows of a local text file, encoded
    with the checkpoint's own tokenizer.
``official``
    runs ``AutoModelForCausalLM`` on CUDA and writes ``stateless.f32le`` and
    ``cached.f32le`` in the layout of ``tests/cuda_logits.rs``. ``--attention``
    names the attention graph: ``eager`` rounds scores, probabilities and
    outputs to the model's dtype, ``sdpa`` (PyTorch's fused kernels) rounds only
    the outputs, and ``f32-scores`` is ``eager`` with its scores left in F32
    (``attention_graphs.py``), which separates the cost of rounding them from the
    rest.
``compare``
    prints one ``POPULATION`` JSON line: per evaluation and position class the
    quantiles over positions of the maximum and mean absolute logit deviation
    from the truth, and how often each evaluation is further from the truth
    than a baseline at the same position.

A position class is ``first`` (stateless position 0, where attention sees one
key), ``later`` (stateless positions 1 and up) or ``cached`` (steps decoded one
token at a time after the prefill). The script judges nothing; it reports.

Requires PyTorch with CUDA and Transformers (``official``, ``tokens``) and NumPy
(``compare``). Everything is read from and written to local folders.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import attention_graphs

DTYPES = {"f16": "float16", "bf16": "bfloat16", "f32": "float32", "f64": "float64"}
QUANTILES = (0.5, 0.9, 1.0)


def window_starts(length: int, width: int, rows: int) -> list[int]:
    """Evenly spaced starts of ``rows`` windows of ``width`` tokens inside ``length`` tokens."""
    if rows < 1 or width < 1:
        raise ValueError("rows and width must be positive")
    if length < width:
        raise ValueError(f"{length} tokens cannot hold a window of {width}")
    if rows == 1:
        return [0]
    last = length - width
    return [round(index * last / (rows - 1)) for index in range(rows)]


def quantile(values: list[float], q: float) -> float:
    """Nearest-rank quantile: the smallest value with at least ``q`` of the sample at or below it."""
    if not values:
        raise ValueError("a quantile needs at least one value")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def position_class(path: str, position: int) -> str:
    """Class of a stateless position or of a cached step."""
    if path == "cached":
        return "cached"
    return "first" if position == 0 else "later"


def summarize(deviations: dict[str, dict[str, list[float]]], baseline: str) -> dict[str, object]:
    """Quantiles of each evaluation, and its share of positions worse than ``baseline``.

    ``deviations[evaluation][statistic]`` lists one value per position, in the
    same position order for every evaluation.
    """
    result: dict[str, object] = {}
    for name, statistics in deviations.items():
        entry: dict[str, object] = {}
        for statistic, values in statistics.items():
            reference = deviations[baseline][statistic]
            if len(values) != len(reference):
                raise ValueError(f"{name} and {baseline} cover different positions")
            entry[statistic] = {
                "positions": len(values),
                "quantiles": {str(q): quantile(values, q) for q in QUANTILES},
                "average": math.fsum(values) / len(values),
                f"worse_than_{baseline}": sum(a > b for a, b in zip(values, reference)) / len(values),
            }
        result[name] = entry
    return result


def tokens(arguments: argparse.Namespace) -> None:
    """Writes the token rows of one checkpoint."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(arguments.model_dir, local_files_only=True)
    ids = tokenizer(arguments.text.read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"]
    starts = window_starts(len(ids), arguments.width, arguments.rows)
    document = {
        "text": arguments.text.name,
        "text_tokens": len(ids),
        "starts": starts,
        "rows": [ids[start : start + arguments.width] for start in starts],
    }
    arguments.output.write_text(json.dumps(document) + "\n", encoding="utf-8")
    print(f"wrote {len(starts)} rows of {arguments.width} tokens")


def official(arguments: argparse.Namespace) -> None:
    """Runs one official graph on CUDA over the token rows."""
    import torch
    import transformers

    rows = json.loads(arguments.tokens.read_text(encoding="utf-8"))["rows"]
    model = transformers.AutoModelForCausalLM.from_pretrained(
        arguments.model_dir,
        dtype=getattr(torch, DTYPES[arguments.dtype]),
        attn_implementation="eager" if arguments.attention == "f32-scores" else arguments.attention,
        local_files_only=True,
    ).to("cuda")
    model.eval()
    if arguments.attention == "f32-scores":
        attention_graphs.install(model, attention_graphs.f32_scores)
    if torch.backends.cuda.matmul.allow_tf32:
        raise SystemExit("PyTorch multiplies F32 matrices through TF32 here; the truth would be rounded")
    arguments.output.mkdir(parents=True)

    def write(handle, logits) -> None:
        handle.write(logits.to(torch.float32).cpu().contiguous().numpy().tobytes())

    with (
        torch.inference_mode(),
        (arguments.output / "stateless.f32le").open("wb") as stateless,
        (arguments.output / "cached.f32le").open("wb") as cached,
    ):
        for row in rows:
            ids = torch.tensor([row], device="cuda")
            write(stateless, model(input_ids=ids, use_cache=False).logits[0])
            past = model(input_ids=ids[:, : arguments.prefill], use_cache=True).past_key_values
            for position in range(arguments.prefill, len(row)):
                step = model(input_ids=ids[:, position : position + 1], past_key_values=past, use_cache=True)
                past = step.past_key_values
                write(cached, step.logits[0])
    identity = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0),
        "dtype": arguments.dtype,
        "attention": arguments.attention,
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }
    print("OFFICIAL " + json.dumps(identity))


def compare(arguments: argparse.Namespace) -> None:
    """Prints how far every evaluation is from the truth."""
    import numpy as np

    document = json.loads(arguments.tokens.read_text(encoding="utf-8"))
    row_count, width = len(document["rows"]), len(document["rows"][0])
    steps = {"stateless": width, "cached": width - arguments.prefill}
    folders = dict(entry.split("=", 1) for entry in arguments.evaluation)
    if arguments.baseline not in folders:
        raise SystemExit(f"the baseline {arguments.baseline} is not among the evaluations")

    def load(folder: str, path: str):
        values = np.memmap(Path(folder) / f"{path}.f32le", dtype="<f4", mode="r")
        shape = (row_count, steps[path], values.size // (row_count * steps[path]))
        if math.prod(shape) != values.size:
            raise SystemExit(f"{folder}/{path}.f32le does not hold {row_count} rows of {steps[path]} positions")
        return values.reshape(shape)

    classes: dict[str, dict[str, dict[str, list[float]]]] = {}
    non_finite: dict[str, int] = {}
    worst: dict[str, dict[str, object]] = {}
    for path in steps:
        truth = load(arguments.truth, path)
        for name, folder in folders.items():
            actual = load(folder, path)
            for row in range(row_count):
                values = np.asarray(actual[row], dtype=np.float64)
                gap = np.abs(values - np.asarray(truth[row], dtype=np.float64))
                non_finite[name] = non_finite.get(name, 0) + int((~np.isfinite(values)).sum())
                for position, (largest, mean) in enumerate(zip(gap.max(axis=1), gap.mean(axis=1))):
                    kind = position_class(path, position)
                    entry = classes.setdefault(kind, {}).setdefault(name, {"max": [], "mean": []})
                    entry["max"].append(float(largest))
                    entry["mean"].append(float(mean))
                    key = f"{name}/{kind}"
                    if key not in worst or largest > worst[key]["max"]:
                        worst[key] = {"row": row, "position": position, "max": float(largest), "mean": float(mean)}
    report = {
        "checkpoint": arguments.label,
        "rows": row_count,
        "width": width,
        "prefill": arguments.prefill,
        "truth": Path(arguments.truth).name,
        "baseline": arguments.baseline,
        "non_finite_logits": non_finite,
        "classes": {kind: summarize(entry, arguments.baseline) for kind, entry in classes.items()},
        "worst_positions": worst,
    }
    print("POPULATION " + json.dumps(report))
    for kind, entry in report["classes"].items():
        for name, statistics in entry.items():
            cells = []
            for statistic in ("max", "mean"):
                values = statistics[statistic]
                quantiles = " ".join(f"{values['quantiles'][str(q)]:.4g}" for q in QUANTILES)
                share = values[f"worse_than_{arguments.baseline}"]
                cells.append(f"{statistic} |d| median/p90/max {quantiles}, worse than {arguments.baseline} at {share:.0%}")
            print(f"{kind:7} {name:14} " + "; ".join(cells))


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("tokens")
    command.add_argument("--model-dir", type=Path, required=True)
    command.add_argument("--text", type=Path, required=True)
    command.add_argument("--rows", type=int, default=64)
    command.add_argument("--width", type=int, default=32)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=tokens)
    command = commands.add_parser("official")
    command.add_argument("--model-dir", type=Path, required=True)
    command.add_argument("--tokens", type=Path, required=True)
    command.add_argument("--dtype", choices=sorted(DTYPES), required=True)
    command.add_argument("--attention", choices=("eager", "f32-scores", "sdpa"), required=True)
    command.add_argument("--prefill", type=int, default=8)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=official)
    command = commands.add_parser("compare")
    command.add_argument("--label", required=True)
    command.add_argument("--tokens", type=Path, required=True)
    command.add_argument("--prefill", type=int, default=8)
    command.add_argument("--truth", required=True)
    command.add_argument("--baseline", required=True)
    command.add_argument("evaluation", nargs="+", help="NAME=FOLDER")
    command.set_defaults(run=compare)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the chosen subcommand."""
    arguments = parse(argv)
    arguments.run(arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
