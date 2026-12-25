"""Whether the packed products that the first CUDA run rejected were wrong.

The first run of ``tests/packed_cuda_kernels.rs`` on the L40S (job 9408677)
failed: 26 Q8 products exceeded fixed limits on the largest relative error, 2e-3
for F32 and F16 activations and 1e-2 for BF16. The test then got limits that it
derives for each element from the rounding of a correct kernel, and passed. A
limit that changes after a failure needs a reason, so this check, made by the
audit of the record, evaluates correct kernels without a GPU, on the weights and
activations of the test.

The log of the failed test holds the relative error of 168 products and the list
of the 26. A tensor core keeps 11 binary digits of an F16 or TF32 operand and 8
of a BF16 one. The script rounds each decoded weight to them, adds in F64, and
rounds the sum to the output dtype. One rule repeats every printed error: the
scale is rounded first for F16 and BF16 activations, and the decoded weight once
for F32 ones.

The second part gives the largest relative error of a correct kernel over all
shapes of the test, to compare with the fixed limits, and its largest share of
the limits that the test derives now.

usage: python3 -I packed_limits.py
"""

import json
import re
from pathlib import Path

import numpy

FIRST_RUN = (Path(__file__).resolve().parents[1] / "snapshots/tfm-cuda-lane1.9408677"
             / "packed_cuda_kernels--burn_packed_products_on_cuda_are_right_where_linear_relies_on_them.log")
#: ``[output, input]`` shapes of the projections in the test.
SHAPES = [(64, 64), (16, 1024), (512, 1024), (1024, 2048), (1024, 3584), (2048, 1024), (3584, 1024), (4096, 1024),
          (6144, 1024)]
LEVELS = {"Q4S": 7, "Q8S": 127}
#: Binary digits of an operand and of the output, and the first version's limit, by activation dtype.
DTYPES = {"F32": (11, 24, 2e-3), "F16": (11, 11, 2e-3), "BF16": (8, 8, 1e-2)}


def rounded(value, bits):
    """``value`` with ``bits`` significant binary digits, to nearest and ties to even."""
    mantissa, exponent = numpy.frexp(value)
    return numpy.ldexp(numpy.rint(mantissa * 2.0**bits), exponent - bits)


def activations(rows, width):
    """The test's activations, which are exact in every dtype; row ``r`` equals row ``r mod 13``."""
    row, column = numpy.mgrid[0:rows, 0:width]
    return ((7 * row + 3 * column) % 13 - 6.0) / 8.0


def weights(scheme, output, width):
    """The test's packed ``[output, width]`` matrix: the F32 weight, and both ways to decode it into operands.

    The result maps an operand's binary digits to the weight that is rounded
    once and to the one whose scale is rounded first.
    """
    values = ((numpy.arange(output * width) % 127 - 63.0) / 64.0).astype(numpy.float32).reshape(-1, 64)
    scales = numpy.abs(values).max(axis=1, keepdims=True) / numpy.float32(LEVELS[scheme])
    nearest = numpy.floor(numpy.abs(values / scales) + numpy.float32(0.5))
    codes = numpy.copysign(numpy.minimum(nearest, LEVELS[scheme]), values)
    exact = (codes * scales).astype(numpy.float64)
    decoded = {bits: (rounded(exact, bits), rounded(rounded(scales.astype(numpy.float64), bits) * codes, bits))
               for bits in (8, 11)}
    shape = (output, width)
    return exact.reshape(shape), {bits: [way.reshape(shape) for way in ways] for bits, ways in decoded.items()}


def first_run():
    """Compares the errors that the failed test printed with those of a correct kernel."""
    log = FIRST_RUN.read_text(encoding="utf-8")
    printed = [(scheme, int(width), int(output), dtype, int(rows), error)
               for scheme, width, output, dtype, table in re.findall(
                   r"^(Q[48]S) W\[(\d+), (\d+)\] (B?F\d+) raw matmul relative error: (.*)$", log, re.M)
               for rows, error in re.findall(r"m=(\d+) (\S+) (?:ok|WRONG);", table)]
    listed = [(scheme, int(width), int(output), dtype, int(rows), error)
              for scheme, width, output, dtype, rows, error in re.findall(
                  r'^    "(Q[48]S) W\[(\d+), (\d+)\] (B?F\d+) m=(\d+): (\S+)",$', log, re.M)]
    known = {}

    def repeats(scheme, width, output, dtype, rows, error):
        """Whether a correct kernel's error, printed with as many digits, is ``error``."""
        if (scheme, width, output) not in known:
            known[scheme, width, output] = weights(scheme, output, width)
        exact, decoded = known[scheme, width, output]
        operand, result, _ = DTYPES[dtype]
        x = activations(rows, width)
        product = x @ exact.T
        actual = rounded(x @ decoded[operand][dtype != "F32"].T, result)
        digits = len(error.split("e")[0].replace(".", "")) - 1
        return float(f"{numpy.abs(actual - product).max() / numpy.abs(product).max():.{digits}e}") == float(error)

    print("PACKED_FIRST_RUN " + json.dumps({
        "products": len(printed), "repeated_by_a_correct_kernel": sum(repeats(*entry) for entry in printed),
        "rejected": len(listed), "rejected_and_repeated_by_a_correct_kernel": sum(repeats(*entry) for entry in listed),
    }))


def limits():
    """Prints the largest error of correct kernels over the shapes of the test, by scheme and activation dtype."""
    for scheme in LEVELS:
        worst = {dtype: {"relative": 0.0, "share": 0.0} for dtype in DTYPES}
        for output, width in SHAPES:
            exact, decoded = weights(scheme, output, width)
            x = activations(13, width)
            product, size = x @ exact.T, numpy.abs(x) @ numpy.abs(exact).T
            for dtype, (operand, result, _) in DTYPES.items():
                decoding = numpy.maximum(*(numpy.abs(x @ (way - exact).T) for way in decoded[operand]))
                before = decoding + width * 2.0**-23 * size
                limit = before + 2.0**-result * (numpy.abs(product) + before)
                for way in decoded[operand]:
                    error = numpy.abs(rounded(x @ way.T, result) - product)
                    worst[dtype]["relative"] = max(worst[dtype]["relative"], error.max() / numpy.abs(product).max())
                    worst[dtype]["share"] = max(worst[dtype]["share"], (error / limit).max())
        for dtype, found in worst.items():
            print("PACKED_LIMITS " + json.dumps({
                "scheme": scheme, "activations": dtype, "first_limit": DTYPES[dtype][2],
                "largest_relative_error": float(f"{found['relative']:.4g}"),
                "largest_share_of_a_derived_limit": round(float(found["share"]), 3),
            }))


if __name__ == "__main__":
    first_run()
    limits()
