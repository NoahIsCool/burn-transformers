"""Failure 1 of the CUDA campaign on a CPU: SmolLM-135M in F16 with random summation orders.

``scripts/cuda/summation_order.py`` ran this experiment on the L40S with
PyTorch's own products, where only 1% of 200 orders deviate as much as this
crate. This check, made by the audit of the record, repeats it for the prompt
that fails there, on another machine, with ten times as many orders, and with
products whose accuracy is known. Every matrix product of Transformers' eager
graph, also inside the attention, is an F32 sum that is rounded once to F16, and
each trial adds the terms of every linear layer in a fresh random order. Three
populations use the same orders and differ in one thing each:

``library``
    F32 products of PyTorch's CPU library.
``burn-attention``
    the same with the attention graph that this crate runs by default on CUDA.
``sixteen-blocks``
    the terms are split into 16 blocks, whose sums are added in pairs. That is
    more accurate, so fewer results land on the other side of a rounding boundary.

The script also measures the mean error of both kinds of sums, and of a plain
chain of F32 additions, in units of 2^-24 sum |x||w|. It stops unless the
unchanged official graph repeats the deviation that the gate's calibration log
holds for it, so the model, the prompt and the truth are those of the gate.

usage: python3 -I smollm_f16_orders.py MODEL_FOLDER POPULATION ORDERS
"""

import json
import platform
import re
import sys
from pathlib import Path

import numpy
import torch
import transformers

CAMPAIGN = Path(__file__).resolve().parents[1]
REPOSITORY = CAMPAIGN.parents[2]
GATE = CAMPAIGN / "logs/tfm-cuda-smoke.9408566"
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95, 1.0)


def library(value, weight):
    """``value @ weight`` in F32 by PyTorch's CPU library; ``weight`` is ``[input, output]``."""
    return value @ weight


def sixteen_blocks(value, weight):
    """The same product as 16 partial sums that are added in pairs."""
    blocks = value.unflatten(-1, (16, -1)).transpose(0, 1) @ weight.unflatten(0, (16, -1))
    while blocks.shape[0] > 1:
        blocks = blocks[0::2] + blocks[1::2]
    return blocks[0]


def chain(value, weight):
    """The same product with one F32 addition after the other."""
    terms = value.numpy()[:, :, None] * weight.numpy()[None]
    return torch.from_numpy(numpy.add.accumulate(terms, axis=1, dtype=numpy.float32)[:, -1])


POPULATIONS = {"library": library, "burn-attention": library, "sixteen-blocks": sixteen_blocks}


def reorder(model, product):
    """Makes every linear layer add its terms in a fresh random order in F32 and round once."""
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            assert layer.bias is None
            weight = layer.weight.float().t().contiguous()

            def forward(value, weight=weight):
                """The layer's output for ``value`` of shape ``[1, tokens, input]``."""
                order = torch.randperm(weight.shape[0])
                return product(value[0].float()[:, order], weight[order])[None].to(torch.float16)

            layer.forward = forward


def f32_products(attention):
    """``attention`` with each half-precision ``torch.matmul`` as an F32 product that is rounded once."""

    def wrapped(*positional, **named):
        """Calls ``attention`` while the replacement is in place."""
        original = torch.matmul
        torch.matmul = lambda a, b: original(a.float(), b.float()).to(a.dtype)
        try:
            return attention(*positional, **named)
        finally:
            torch.matmul = original

    return wrapped


def mean_errors():
    """Mean error of each kind of sum in units of 2^-24 sum |x||w|, for operands that are exact in F16."""
    value = torch.randn(5, 576).half().float()
    weight = torch.randn(576, 1536).half().float()
    exact, size = value.double() @ weight.double(), value.double().abs() @ weight.double().abs()
    errors = {"library": [], "sixteen_blocks": [], "chain": []}
    for _ in range(20):
        order = torch.randperm(576)
        for name, product in (("library", library), ("sixteen_blocks", sixteen_blocks), ("chain", chain)):
            output = product(value[:, order], weight[order]).double()
            errors[name].append((output - exact).abs() / (2**-24 * size))
    return {name: round(torch.stack(samples).mean().item(), 3) for name, samples in errors.items()}


def gate_values():
    """What the gate printed for prompt 0: the official CPU graph's deviations, the crate's, and the bounds."""
    calibration = (GATE / "smollm-135m-f16--calibrate.log").read_text(encoding="utf-8")
    official = re.search(r"^prompt 0 \(5 tokens\): official cpu-eager max \|Δ\| = (\S+) at row 0, .* "
                         r"mean \|Δ\| = (\S+)$", calibration, re.M)
    prompt = (GATE / "smollm-135m-f16--prompt.log").read_text(encoding="utf-8")
    crate = re.search(r"prompt 0: 5 tokens, max \|Δ\| = (\S+) at position 0 \(bound (\S+)\), "
                      r"mean \|Δ\| = (\S+) \(bound (\S+)\)", prompt)
    values = [float(value) for value in (*official.groups(), *crate.groups())]
    return ({"max": values[0], "mean": values[1]}, {"max": values[2], "mean": values[4]},
            {"max": values[3], "mean": values[5]})


def main():
    """Runs one population and prints one JSON line."""
    folder, name, orders = sys.argv[1], sys.argv[2], int(sys.argv[3])
    product = POPULATIONS[name]
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REPOSITORY / "scripts/cuda"))
    import attention_graphs

    torch.set_num_threads(2)
    torch.manual_seed(20261224)
    expected, crate, bound = gate_values()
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
        attention = sys.modules[type(half).__module__].eager_attention_forward
        if name == "burn-attention":
            attention = attention_graphs.burn_default
        attention_graphs.install(half, f32_products(attention))
        reorder(half, product)
        samples = [deviation() for _ in range(orders)]

    report = {
        "checkpoint": "smollm-135m-f16", "prompt": 0, "tokens": tokens, "population": name, "orders": orders,
        "mean_error_of_a_sum_in_units_of_2^-24_sum_|x||w|": mean_errors(),
        "official_cpu_eager": expected, "torch": torch.__version__, "transformers": transformers.__version__,
        "machine": f"{platform.system()} {platform.machine()}, CPU",
        "orders_with_the_largest_deviation_at_the_first_token": sum(sample["row"] == 0 for sample in samples),
    }
    for statistic in ("max", "mean"):
        ordered = sorted(sample[statistic] for sample in samples)
        report[statistic] = {
            "quantiles": {str(q): ordered[max(0, -(-orders * round(100 * q) // 100) - 1)] for q in QUANTILES},
            "bound": bound[statistic],
            "orders_beyond_bound": sum(value > bound[statistic] for value in ordered),
            "crate": crate[statistic],
            "orders_at_least_crate": sum(value >= crate[statistic] for value in ordered),
        }
    print("CPU_ORDERS " + json.dumps(report))


if __name__ == "__main__":
    main()
