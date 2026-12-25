"""Where this crate's decoder blocks round differently from PyTorch's.

``summation_order.py`` (jobs 9409408 and 9409480) fed single blocks with the
hidden states that this crate had computed on the L40S, and compared each output
with that of the same block in F64. An error is the root mean square over the
tokens of the relative error of the hidden states. The logs hold it for every
block of these evaluations: this crate with its default attention (Burn's
softmax) and with an F32 softmax, PyTorch's eager graph, and 20 random summation
orders of that graph, with its own softmax and with Burn's. The log of
Qwen2-7B, whose query, key and value projections have a bias, adds 20 orders
that round like this crate at a second place too: such a projection before and
after its bias.

The script prints one line per checkpoint and sequence. Blocks with exactly the
same error on the same input gave, almost certainly, the same output, so many
equal errors show that two graphs round at the same places. Few do not show the
opposite, because another order of a sum's terms changes the error as well: the
decode rows, a sequence of more than 32 tokens, and SmolLM-135M in F16 have none
even without a bias.

usage: python3 -I block_errors.py
"""

import json
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
LOGS = [CAMPAIGN / folder / f"{checkpoint}--order.log" for folder, checkpoint in (
    ("snapshots/tfm-cuda-order.9409480", "qwen2-7b-bf16"), ("diagnosis/9409408", "qwen3-4b-bf16"),
    ("diagnosis/9409408", "smollm-135m-f16"))]


def short(value):
    """``value`` with four significant digits."""
    return float(f"{value:.4g}")


def main():
    """Reads the logs and prints the comparison."""
    for log in LOGS:
        lines = log.read_text(encoding="utf-8").splitlines()
        report, = (json.loads(line.split(" ", 1)[1]) for line in lines if line.startswith("SUMMATION_ORDER "))
        for sequence in report["blocks"]:
            error = sequence["local_error"]
            ours, official = error["crate"], error["official beside crate"]
            eager, beside = error["crate eager"], error["official beside crate eager"]
            print("BLOCK_ERRORS " + json.dumps({
                "checkpoint": report["checkpoint"], "sequence": sequence["sequence"], "blocks": len(ours),
                "blocks_equal_to_official_with_f32_softmax": sum(a == b for a, b in zip(eager, beside, strict=True)),
                "mean_ratio_to_official": short(sum(a / b for a, b in zip(ours, official, strict=True)) / len(ours)),
                "first_block": {
                    "this crate": short(ours[0]), "this crate, F32 softmax": short(eager[0]), "official": short(official[0]),
                    # Of 20 orders, the 5 % quantile is the smallest and the 100 % quantile the largest.
                    **{name: [short(error[key][quantile][0]) for quantile in ("0.05", "1.0")]
                       for name, key in (("official, 20 orders", "half products"),
                                         ("official with Burn's softmax, 20 orders", "Burn's attention"),
                                         ("official with Burn's softmax and bias, 20 orders", "Burn's attention and bias"))
                       if key in error},
                },
                "first_block_share_of_squared_errors": short(ours[0] ** 2 / sum(value**2 for value in ours)),
            }))


if __name__ == "__main__":
    main()
