"""SmolLM-135M in F16 on a CPU in random summation orders, with the attention that this crate computes now.

Prompt 0 fails its gate on the L40S as it did in December. The check of that record
(``../../cuda-l40s-20261224/checks/smollm_f16_orders.py``) evaluated the prompt in 2,000
random orders, but its attention rounded the scores to F16, as this crate did then.
This script repeats it without that rounding. Everything else is December's code. The
seed is December's too, so the orders are the same, and two populations differ from
December's ``library`` only in the attention:

``f32-attention``
    Scores, softmax and the product with the values are computed in F32, and the output
    is rounded once.
``tf32-probabilities``
    The same, but the probabilities are rounded to TF32 before they multiply the values.
    Burn 0.21 does that on an L40S, because they are an F32 matrix. Queries, keys and
    values come from F16, which TF32 holds exactly.

The first token attends only to itself. Its probability is 1 in every graph, so its
logits cannot depend on the attention. The script stops unless the largest deviations,
which all lie at that token, are December's: that shows that the orders are the same.

usage: python3 -I smollm_f16_orders.py MODEL_FOLDER POPULATION ORDERS
"""

import importlib.util
import json
import platform
import re
import sys
from pathlib import Path

import torch
import transformers

CAMPAIGN = Path(__file__).resolve().parents[1]
REPOSITORY = CAMPAIGN.parents[2]
DECEMBER = CAMPAIGN.parent / "cuda-l40s-20261224/checks"
GATE = CAMPAIGN / "logs/tfm-cuda-lane1.9554825"


def module(path):
    """The Python file at ``path`` as a module, without writing byte code."""
    sys.dont_write_bytecode = True
    specification = importlib.util.spec_from_file_location(path.stem, path)
    loaded = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(loaded)
    return loaded


december = module(DECEMBER / "smollm_f16_orders.py")
f32_attention = module(REPOSITORY / "scripts/cuda/attention_graphs.py").f32_attention


def tf32(values):
    """Non-negative F32 values rounded to the nearest with 11 significant bits, ties upwards."""
    return ((values.contiguous().view(torch.int32) + 0x1000) & ~0x1FFF).view(torch.float32)


def tf32_probabilities(*positional, **named):
    """``f32_attention`` whose probabilities are rounded to TF32."""
    original = torch.softmax
    torch.softmax = lambda *a, **b: tf32(original(*a, **b))
    try:
        return f32_attention(*positional, **named)
    finally:
        torch.softmax = original


POPULATIONS = {"f32-attention": f32_attention, "tf32-probabilities": tf32_probabilities}


def main():
    """Runs one population and prints one JSON line."""
    folder, name, orders = sys.argv[1], sys.argv[2], int(sys.argv[3])
    torch.set_num_threads(2)
    torch.manual_seed(20261224)
    december.GATE = GATE
    expected, crate, bound = december.gate_values()
    source = (REPOSITORY / "scripts/generate_causal_lm_reference.py").read_text(encoding="utf-8")
    text = re.search(r'^DEFAULT_PROMPTS = \(\n    "([^"\\]+)",$', source, re.M).group(1)
    tokens = transformers.AutoTokenizer.from_pretrained(folder, local_files_only=True)(text)["input_ids"]

    def load(dtype):
        """The official eager graph in one precision."""
        return transformers.AutoModelForCausalLM.from_pretrained(
            folder, dtype=dtype, attn_implementation="eager", local_files_only=True).eval()

    def logits(model):
        """Logits ``[tokens, vocabulary]`` of the prompt in F64."""
        return model(input_ids=torch.tensor([tokens]), use_cache=False).logits[0].double()

    with torch.inference_mode():
        truth = logits(load(torch.float32))
        half = load(torch.float16)

        def deviation():
            """The largest and the mean absolute deviation from the F32 truth, and the row of the former."""
            gap = (logits(half) - truth).abs()
            return {"max": gap.max().item(), "mean": gap.mean().item(), "row": int(gap.argmax()) // gap.shape[1]}

        official = deviation()
        if {key: official[key] for key in expected} != expected:
            raise SystemExit(f"the official graph deviates by {official}, but by {expected} in the gate's log")
        sys.modules[type(half).__module__].eager_attention_forward = POPULATIONS[name]
        december.reorder(half, december.library)
        samples = [deviation() for _ in range(orders)]

    report = {
        "checkpoint": "smollm-135m-f16", "prompt": 0, "tokens": tokens, "population": name, "orders": orders,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "machine": f"{platform.system()} {platform.machine()}, CPU",
        "orders_with_the_largest_deviation_at_the_first_token": sum(sample["row"] == 0 for sample in samples),
    }
    for statistic in ("max", "mean"):
        ordered = sorted(sample[statistic] for sample in samples)
        report[statistic] = {
            "quantiles": {str(q): ordered[max(0, -(-orders * round(100 * q) // 100) - 1)] for q in december.QUANTILES},
            "bound": bound[statistic],
            "orders_beyond_bound": sum(value > bound[statistic] for value in ordered),
            "crate": crate[statistic],
            "orders_at_least_crate": sum(value >= crate[statistic] for value in ordered),
        }
    log = (DECEMBER / "smollm_f16_orders.library.log").read_text(encoding="utf-8")
    earlier = json.loads(log.removeprefix("CPU_ORDERS "))
    if orders == earlier["orders"] and report["max"] != earlier["max"]:
        raise SystemExit(f"the largest deviations are not December's, so the orders differ: {report['max']}")
    print("CPU_ORDERS " + json.dumps(report))


if __name__ == "__main__":
    main()
