#!/usr/bin/env python3
"""How far the official half-precision graph itself moves when only the order of its sums changes.

A matrix product in F16 or BF16 is a sum in F32 rounded once. The order of the
terms belongs to the kernel, not to the model: every order is a correct
evaluation, and they differ in the last bits of F32. A sum that lies almost
halfway between two half-precision numbers is then rounded up by one kernel and
down by another, and the blocks that follow amplify the difference. The bounds
of ``RELEASE_GATES.md`` rest on four official graphs, of which two (eager and
SDPA) agree exactly wherever attention sees one key, so they can miss most of
that spread.

This script measures it. In each trial every linear layer of Transformers'
graph adds its terms in a fresh random order (the columns of the weight and of
the activation are permuted together). Nothing else changes, so the spread is
that of a part of the freedom a correct kernel has. There are up to five populations:

``half products``
    the library's own F16 or BF16 product, the one PyTorch's graph runs on this
    GPU. Tensor cores add in F32 as well, but how they align and round the terms
    of a tile is their own.
``F32 products``
    operands widened to F32, multiplied and added in F32, rounded once.
``F32 attention``
    the half products again, with the attention graph that this crate runs by
    default since January 2027 (``attention_graphs.f32_attention``) in the place
    of Transformers' eager one. It computes the same formula and rounds only the
    output, which moves many more last bits than another order of a sum does.
``Burn's attention``
    the same with the graph that this crate ran on CUDA before that
    (``attention_graphs.burn_default``), which rounds every step.
``Burn's attention and bias``
    only for a model whose linear layers have biases: the same, and each product
    is rounded before its bias is added and again after it, as this crate did in
    the campaigns of December 24 and January 2.
    PyTorch adds the bias inside the product (``addmm``) and rounds once.

Two subcommands:

``tokens``
    writes the sequences that the gate evaluates (its prompts, and the first
    prompt continued by the truth's greedy tokens) as a token file for
    ``tests/cuda_logits.rs``, which dumps this crate's logits and residual
    stream, once for each of its attention graphs: ``crate`` is the default one,
    which the gates judge, and ``crate eager`` the one with an F32 softmax.
``trials``
    runs the trials and prints one ``SUMMATION_ORDER`` JSON line. For each
    statistic of the gate it holds the bound read from the gate's log, the
    crate's values, the quantiles over the trials, and the share of trials beyond
    the bound and at least as far off as the crate. For each sequence it also holds two
    per-block dumps. ``residual_error`` is the relative error of the residual
    stream after every block at the position where this crate's logits deviate
    most; it contains everything that earlier blocks added. ``local_error`` gives
    every block of the official graph the input that this crate's block had, and
    compares each output with the block evaluated in F64 on that input: the
    rounding of one block alone, as a root mean square over all positions.
    ``local_error_ratio`` divides the crate's by the others': a block of this
    crate that rounds more than the official one has a ratio above one there.

With ``--chunk-end N`` the trials evaluate the first ``N`` tokens of the first
prompt instead and the report holds the largest logit difference between pairs
of trials of one population at the last position. That is the gate's cached-chunk check, whose
provisional tolerance is 0.5, applied to correct evaluations of one graph.

The script judges nothing and changes no bound. It needs PyTorch with CUDA and
Transformers, a checkpoint, its truth bundles, and the log of a gate run.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import itertools
import json
import re
import sys
from pathlib import Path

import attention_graphs

NUMBER = r"([0-9.]+(?:e[+-]?[0-9]+)?)"
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
# Of each population: how a linear layer rounds (see `reorder`), and its attention graph.
POPULATIONS = {
    "half products": ("half", None),
    "F32 products": ("f32", None),
    "F32 attention": ("half", attention_graphs.f32_attention),
    "Burn's attention": ("half", attention_graphs.burn_default),
    "Burn's attention and bias": ("half, then bias", attention_graphs.burn_default),
}
# Random orders per block for the local error.
LOCAL_TRIALS = 20
DTYPES = {"f16": "float16", "bf16": "bfloat16"}


def gate_values(text: str) -> dict[str, dict[str, float]]:
    """Bounds and measured values that a gate log prints, keyed like ``prompt 0 max`` or ``decode rows mean``.

    A gate stops at its first exceedance, so a log may lack later values.
    """
    found: dict[str, dict[str, float]] = {}
    bounds = re.compile(rf"F16 bounds of (prompt \d+|decode rows): max {NUMBER}, mean {NUMBER} ")
    for name, largest, mean in bounds.findall(text):
        found.setdefault(f"{name} max", {})["bound"] = float(largest)
        found.setdefault(f"{name} mean", {})["bound"] = float(mean)
    prompts = re.compile(
        rf"^(prompt \d+): \d+ tokens, max \|Δ\| = {NUMBER} at position \d+ \(bound [^)]*\), mean \|Δ\| = {NUMBER}", re.M
    )
    rows = re.compile(
        rf"^cached decode \(cached rows\): .*?max \|Δ\| = {NUMBER} at step \d+ \(bound [^)]*\), mean \|Δ\| = {NUMBER}", re.M
    )
    for name, largest, mean in prompts.findall(text):
        found.setdefault(f"{name} max", {})["gate"] = float(largest)
        found.setdefault(f"{name} mean", {})["gate"] = float(mean)
    for largest, mean in rows.findall(text):
        found.setdefault("decode rows max", {})["gate"] = float(largest)
        found.setdefault("decode rows mean", {})["gate"] = float(mean)
    return found


def quantile(ordered: list[float], q: float) -> float:
    """Nearest-rank quantile of an ascending, non-empty list."""
    if not ordered:
        raise ValueError("a quantile needs at least one value")
    rank = -(-len(ordered) * round(q * 100) // 100)
    return ordered[max(0, rank - 1)]


def describe(samples: list[float], known: dict[str, float]) -> dict[str, object]:
    """Quantiles over the trials, beside the values in ``known`` (``bound``, ``gate``, ``crate``, ``crate_eager``)."""
    ordered = sorted(samples)
    entry: dict[str, object] = {
        "trials": len(ordered),
        "quantiles": {str(q): quantile(ordered, q) for q in QUANTILES},
        **known,
    }
    if "bound" in known:
        entry["share_beyond_bound"] = sum(value > known["bound"] for value in ordered) / len(ordered)
    for name in ("crate", "crate_eager"):
        if name in known:
            entry[f"share_at_least_{name}"] = sum(value >= known[name] for value in ordered) / len(ordered)
    return entry


def gate_sequences(reference: dict, decode_manifest: dict | None) -> list[dict[str, object]]:
    """The token sequences of a gate: every prompt, then the truth's cached decode as one sequence.

    ``first`` is the first position that the gate compares; the decode rows
    start where the prompt ends.
    """
    sequences = [
        {"name": f"prompt {index}", "tokens": prompt["token_ids"], "first": 0, "file": prompt["logits_file"]}
        for index, prompt in enumerate(reference["prompts"])
    ]
    if decode_manifest is not None:
        decode = decode_manifest["decode_consistency"]
        prompt = decode_manifest["prompts"][decode["prompt_index"]]["token_ids"]
        sequences.append(
            {
                "name": "decode rows",
                "tokens": prompt + [step["fed_token"] for step in decode["steps"]],
                "first": decode["first_position"],
                "file": decode["stateless_logits_file"],
            }
        )
    return sequences


def read_sequences(arguments: argparse.Namespace) -> list[dict[str, object]]:
    """Reads the gate's sequences and the folder of each one's truth rows from the bundles."""
    reference = json.loads((arguments.reference / "reference.json").read_text(encoding="utf-8"))
    manifest = None
    if arguments.decode_truth is not None:
        manifest = json.loads((arguments.decode_truth / "reference.json").read_text(encoding="utf-8"))
    sequences = gate_sequences(reference, manifest)
    for sequence in sequences:
        sequence["folder"] = arguments.decode_truth if sequence["name"] == "decode rows" else arguments.reference
        sequence["vocabulary"] = reference["vocabulary_size"]
    return sequences


def tokens(arguments: argparse.Namespace) -> None:
    """Writes the sequences as a token file."""
    sequences = read_sequences(arguments)
    document = {"names": [entry["name"] for entry in sequences], "rows": [entry["tokens"] for entry in sequences]}
    arguments.output.write_text(json.dumps(document) + "\n", encoding="utf-8")
    print(f"wrote {len(sequences)} sequences of {[len(row) for row in document['rows']]} tokens")


def reorder(model, dtype, products: str) -> None:
    """Makes every linear layer of ``model`` add its terms in a fresh random order.

    ``half`` runs the library's own half-precision product with the bias inside,
    ``half, then bias`` adds the bias to the rounded product, and ``f32`` widens
    all operands to F32 and rounds the F32 result once.
    """
    import torch

    def forward_of(layer):
        """The replacement forward of one layer."""

        def forward(value):
            """``value @ weight + bias`` with permuted columns."""
            order = torch.randperm(layer.in_features, device=value.device)
            value, weight = value[..., order], layer.weight[:, order]
            if products == "half":
                return torch.nn.functional.linear(value, weight, layer.bias)
            if products == "half, then bias":
                product = torch.nn.functional.linear(value, weight)
                return product if layer.bias is None else product + layer.bias
            product = torch.nn.functional.linear(value.float(), weight.float())
            if layer.bias is not None:
                product = product + layer.bias.float()
            return product.to(dtype)

        return forward

    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = forward_of(module)


def text_blocks(model):
    """The decoder blocks of ``model``'s language model: its only list of ``num_hidden_layers`` modules."""
    import torch

    count = model.config.get_text_config().num_hidden_layers
    lists = [part for part in model.modules() if isinstance(part, torch.nn.ModuleList) and len(part) == count]
    if len(lists) != 1:
        raise SystemExit(f"found {len(lists)} lists of {count} blocks")
    return lists[0]


def populations_of(model) -> list[str]:
    """The populations that differ for ``model``: without a bias in its blocks, the last one repeats the one before."""
    import torch

    biased = any(isinstance(part, torch.nn.Linear) and part.bias is not None for part in text_blocks(model).modules())
    return [name for name, (products, _) in POPULATIONS.items() if biased or products != "half, then bias"]


@contextlib.contextmanager
def population(model, dtype, name: str):
    """Turns ``model`` into a sampler of one population while the context lasts."""
    products, attention = POPULATIONS[name]
    reorder(model, dtype, products)
    previous = attention_graphs.install(model, attention) if attention else None
    try:
        yield
    finally:
        if previous:
            attention_graphs.install(model, previous)


class Recorder:
    """Runs a model on one token sequence and keeps the residual stream after every block."""

    def __init__(self, model):
        """Hooks every text block's input arguments and output."""
        self.model = model
        self.blocks = text_blocks(model)
        self.stream: list = []
        self.named: list = []
        for block in self.blocks:
            # Plain functions, because deepcopy of a block would follow a bound method to the whole model.
            block.register_forward_pre_hook(lambda *seen: self.keep_input(*seen), with_kwargs=True)
            block.register_forward_hook(lambda *seen: self.keep_output(*seen))

    def keep_input(self, block, positional, named):
        """Remembers a block's other arguments, and the embedding output at the first block."""
        named = dict(named)
        state = positional[0] if positional else named.pop("hidden_states")
        if block is self.blocks[0]:
            self.stream, self.named = [state[0]], []
        self.named.append(named)

    def keep_output(self, _block, _inputs, output):
        """Appends one block's output."""
        self.stream.append(first_output(output)[0])

    def __call__(self, sequence):
        """Logits ``[tokens, vocabulary]`` and the residual stream ``[blocks + 1, tokens, hidden]`` in F32."""
        import torch

        ids = torch.tensor([sequence], device=self.model.device)
        logits = self.model(input_ids=ids, use_cache=False).logits[0]
        return logits.float(), torch.stack([state.float() for state in self.stream])


def local_error_ratios(table: dict) -> dict[str, dict[str, float]]:
    """How much more this crate's blocks round than others on the same inputs, block by block.

    ``table`` is the ``local_error`` of one sequence: a list with one value per
    block for the crate's graphs and for the official blocks beside each, and
    the quantiles of such lists for every population, of which the median counts.
    """
    others = {f"crate over {name}": ("crate", table[name]["0.5"]) for name in POPULATIONS if name in table}
    for name in ("crate", "crate eager"):
        if name in table:
            others[f"{name} over official"] = (name, table[f"official beside {name}"])
    ratios = {}
    for name, (crate, other) in others.items():
        row = [ours / theirs for ours, theirs in zip(table[crate], other, strict=True)]
        ratios[name] = {"mean": sum(row) / len(row), "largest": max(row), "block": row.index(max(row)) + 1}
    return ratios


def first_output(output):
    """The hidden states of a block's output, which some Transformers versions wrap in a tuple."""
    return output[0] if isinstance(output, tuple) else output


def relative_error(stream, truth):
    """Euclidean error of hidden states over the truth's norm, along the last axis."""
    return (stream - truth).norm(dim=-1) / truth.norm(dim=-1)


def local_errors(recorder, stream, dtype, repetitions: int):
    """Rounding error of single blocks of ``recorder`` on the inputs in ``stream``.

    ``stream`` is a residual stream ``[blocks + 1, tokens, hidden]`` whose
    values are exact in ``dtype``; the recorder must have run on the same tokens,
    so its blocks' other arguments (mask, positions) are known. Returns the
    error of ``stream`` itself, ``[blocks]``, and of ``repetitions`` runs of the
    recorder's blocks, ``[blocks, repetitions]``: root mean squares over the
    tokens of the error relative to the block evaluated in F64 with the same
    weights and with unrounded rotary factors.
    """
    import copy

    import torch

    rotary = [part for name, part in recorder.model.named_modules() if name.endswith("rotary_emb")]
    if len(rotary) != 1:
        raise SystemExit(f"found {len(rotary)} rotary embeddings")
    positions = torch.arange(stream.shape[1], device=stream.device)[None]

    def rms(output, exact):
        """Root mean square over the tokens."""
        return relative_error(output.double(), exact).square().mean().sqrt()

    given, repeated = [], []
    for index, (block, named) in enumerate(zip(recorder.blocks, recorder.named)):
        wide = {
            key: value.double() if torch.is_tensor(value) and value.is_floating_point() else value
            for key, value in named.items()
        }
        state = stream[index][None]
        wide["position_embeddings"] = rotary[0](state.double(), position_ids=positions)
        reference = copy.deepcopy(block).double()
        for part in reference.modules():
            # The copy inherits the hooks and a replaced linear forward; the reference needs neither.
            part._forward_hooks.clear()
            part._forward_pre_hooks.clear()
            part.__dict__.pop("forward", None)
        exact = first_output(reference(state.double(), **wide))[0]
        given.append(rms(stream[index + 1], exact))
        runs = [first_output(block.forward(state.to(dtype), **named))[0] for _ in range(repetitions)]
        repeated.append(torch.stack([rms(run, exact) for run in runs]))
    return torch.stack(given), torch.stack(repeated)


def trials(arguments: argparse.Namespace) -> None:
    """Runs the trials and prints the comparison."""
    import numpy as np
    import torch
    import transformers

    torch.manual_seed(20261224)
    if torch.backends.cuda.matmul.allow_tf32:
        raise SystemExit("PyTorch multiplies F32 matrices through TF32 here; the sums would not be F32")
    dtype = getattr(torch, DTYPES[arguments.dtype])
    sequences = read_sequences(arguments)

    def load(precision):
        """Loads the official graph in one precision."""
        model = transformers.AutoModelForCausalLM.from_pretrained(
            arguments.model_dir, dtype=precision, attn_implementation=arguments.attention, local_files_only=True
        ).to(arguments.device)
        return model.eval()

    def release():
        """Returns the memory of deleted models; their hooks form cycles that only the collector breaks."""
        gc.collect()
        torch.cuda.empty_cache()

    def raw(path, columns):
        """Reads a ``[positions, columns]`` file of little-endian F32 values to the device."""
        return torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(-1, columns)).to(arguments.device)

    def deviations(logits, truth):
        """Largest and mean absolute deviation, as the gate computes them."""
        gap = (logits.double() - truth.double()).abs()
        return gap.max().item(), gap.mean().item()

    with torch.device("meta"):
        config = transformers.AutoConfig.from_pretrained(arguments.model_dir, local_files_only=True)
        names = populations_of(transformers.AutoModelForCausalLM.from_config(config))
    report: dict[str, object] = {
        "checkpoint": arguments.label,
        "dtype": arguments.dtype,
        "attention": arguments.attention,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if arguments.device == "cuda" else arguments.device,
        "trials": arguments.trials,
    }
    lines = []

    def spread(entry):
        """The quantiles as text."""
        return " ".join(f"{entry['quantiles'][str(q)]:.4g}" for q in QUANTILES)

    with torch.inference_mode():
        if arguments.chunk_end:
            chunk = sequences[0]["tokens"][: arguments.chunk_end]
            ids = torch.tensor([chunk], device=arguments.device)
            report["chunk_end"] = {"tokens": len(chunk), "largest_difference_between_two_orders": {}}
            for name in names:
                model = load(dtype)
                with population(model, dtype, name):
                    ends = [model(input_ids=ids, use_cache=False).logits[0, -1].float() for _ in range(arguments.trials)]
                del model
                release()
                pairs = [(a - b).abs().max().item() for a, b in itertools.combinations(ends, 2)]
                entry = describe(pairs, {"bound": 0.5})
                report["chunk_end"]["largest_difference_between_two_orders"][name] = entry
                lines.append(
                    f"{arguments.label} last of {len(chunk)} tokens, two orders, {name}: q05/25/50/75/95/100 "
                    f"{spread(entry)}; share beyond 0.5: {entry['share_beyond_bound']:.3f}"
                )
        else:
            exact = Recorder(load(torch.float32))
            streams = [exact(entry["tokens"])[1] for entry in sequences]
            del exact
            release()
            truths = [raw(entry["folder"] / entry["file"], entry["vocabulary"]) for entry in sequences]
            known = gate_values("\n".join(path.read_text(encoding="utf-8") for path in arguments.gate_log))

            def dumped(folder):
                """The compared logit rows and the residual stream of every sequence in a dump of this crate."""
                logits, rows, residuals, offset = raw(folder / "stateless.f32le", sequences[0]["vocabulary"]), [], [], 0
                for index, entry in enumerate(sequences):
                    rows.append(logits[offset + entry["first"] : offset + len(entry["tokens"])])
                    offset += len(entry["tokens"])
                    blocks, _, width = streams[index].shape
                    residuals.append(torch.stack([raw(folder / f"residual-{index}-{block}.f32le", width) for block in range(blocks)]))
                return rows, residuals

            crates = {"crate": dumped(arguments.crate_dump)}
            if arguments.eager_dump is not None:
                crates["crate eager"] = dumped(arguments.eager_dump)
            for name, (rows, _) in crates.items():
                for entry, row, truth in zip(sequences, rows, truths):
                    for statistic, value in zip(("max", "mean"), deviations(row, truth)):
                        known.setdefault(f"{entry['name']} {statistic}", {})[name.replace(" ", "_")] = value

            half = Recorder(load(dtype))
            dumps = []
            for index, entry in enumerate(sequences):
                rows, residuals = (part[index] for part in crates["crate"])
                worst = entry["first"] + int((rows - truths[index]).abs().amax(dim=1).argmax())
                logits, stream = half(entry["tokens"])
                local = {}
                for name, (_, blocks) in crates.items():
                    ours, theirs = local_errors(half, blocks[index], dtype, 1)
                    local[name], local[f"official beside {name}"] = ours.tolist(), theirs[:, 0].tolist()
                dumps.append(
                    {
                        "sequence": entry["name"],
                        "position": worst,
                        "official_logits": dict(zip(("max", "mean"), deviations(logits[entry["first"] :], truths[index]))),
                        "residual_error": {
                            "crate": relative_error(residuals, streams[index])[:, worst].tolist(),
                            "official": relative_error(stream, streams[index])[:, worst].tolist(),
                        },
                        "local_error": local,
                    }
                )
            del half
            report["statistics"] = {}
            for name in names:
                release()
                half = Recorder(load(dtype))
                statistics: dict[str, list[float]] = {}
                with population(half.model, dtype, name):
                    for index, entry in enumerate(sequences):
                        errors = []
                        for _ in range(arguments.trials):
                            logits, stream = half(entry["tokens"])
                            for statistic, value in zip(("max", "mean"), deviations(logits[entry["first"] :], truths[index])):
                                statistics.setdefault(f"{entry['name']} {statistic}", []).append(value)
                            errors.append(relative_error(stream, streams[index])[:, dumps[index]["position"]])
                        _, local = local_errors(half, crates["crate"][1][index], dtype, LOCAL_TRIALS)
                        for kind, samples in (("residual_error", torch.stack(errors, 1)), ("local_error", local)):
                            dumps[index][kind][name] = {
                                str(q): [quantile(sorted(row), q) for row in samples.tolist()] for q in QUANTILES
                            }
                del half
                report["statistics"][name] = {
                    statistic: describe(values, known.get(statistic, {})) for statistic, values in statistics.items()
                }
            report["blocks"] = dumps
            for name, table in report["statistics"].items():
                for statistic, entry in table.items():
                    ours = "".join(
                        f"; {crate.replace('_', ' ')} {entry[crate]:.6g}, share at least that {entry[f'share_at_least_{crate}']}"
                        for crate in ("crate", "crate_eager")
                        if crate in entry
                    )
                    lines.append(
                        f"{arguments.label} {statistic}, {name}: q05/25/50/75/95/100 {spread(entry)}; bound {entry.get('bound')}, "
                        f"share beyond it {entry.get('share_beyond_bound')}; gate {entry.get('gate')}{ours}"
                    )
            for dump in dumps:
                dump["local_error_ratio"] = local_error_ratios(dump["local_error"])
                for name, entry in dump["local_error_ratio"].items():
                    lines.append(
                        f"{arguments.label} {dump['sequence']}: rounding of one block, {name}: {entry['mean']:.4f} on average "
                        f"over the blocks, at most {entry['largest']:.4f} (block {entry['block']})"
                    )
                table = dump["residual_error"]
                for block in range(len(table["crate"])):
                    ranges = "; ".join(
                        f"{name} " + " ".join(f"{table[name][q][block]:.3e}" for q in ("0.05", "0.5", "0.95", "1.0")) for name in names
                    )
                    lines.append(
                        f"  {dump['sequence']} position {dump['position']} after block {block:2}: crate {table['crate'][block]:.3e}, "
                        f"official {table['official'][block]:.3e}; {ranges}"
                    )
    print("SUMMATION_ORDER " + json.dumps(report))
    print("\n".join(lines))


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run in (("tokens", tokens), ("trials", trials)):
        command = commands.add_parser(name)
        command.add_argument("--reference", type=Path, required=True, help="F32 or F64 truth bundle of the prompts")
        command.add_argument("--decode-truth", type=Path, help="truth bundle with stateless decode rows")
        command.set_defaults(run=run)
        if name == "tokens":
            command.add_argument("--output", type=Path, required=True)
            continue
        command.add_argument("--label", required=True)
        command.add_argument("--model-dir", type=Path, required=True)
        command.add_argument("--dtype", choices=sorted(DTYPES), required=True)
        command.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
        command.add_argument("--trials", type=int, default=200)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="cpu only to try the script out")
        command.add_argument("--gate-log", type=Path, action="append", default=[])
        command.add_argument("--crate-dump", type=Path, help="folder that tests/cuda_logits.rs filled from the token file")
        command.add_argument("--eager-dump", type=Path, help="the same with TRANSFORMERS_DUMP_ATTENTION=eager")
        command.add_argument("--chunk-end", type=int, default=0)
    arguments = parser.parse_args(argv)
    if arguments.command == "trials" and not arguments.chunk_end and arguments.crate_dump is None:
        parser.error("--crate-dump is required unless --chunk-end is given")
    return arguments


def main(argv: list[str] | None = None) -> int:
    """Runs the chosen subcommand."""
    arguments = parse(argv)
    arguments.run(arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
