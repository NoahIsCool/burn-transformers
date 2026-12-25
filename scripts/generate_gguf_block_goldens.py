#!/usr/bin/env python3
"""Regenerate the GGUF block-decoding goldens from llama.cpp's own decoder.

``tests/fixtures/gguf_blocks.json`` holds, for every tensor type the crate
decodes, a few blocks of seeded random bytes and the F32 values that
``gguf-py`` (``gguf/quants.py``) decodes from them. The Rust tests compare
their decoders with these values bit for bit.

Random bytes exercise every code, scale, and offset, including negative,
subnormal, infinite, and NaN scales. A NaN is stored as the canonical quiet
NaN because its sign and payload depend on the processor.

The tool needs numpy and a local llama.cpp checkout; it downloads nothing::

    python3 -I scripts/generate_gguf_block_goldens.py --gguf-py ~/llama.cpp/gguf-py \\
        --output tests/fixtures/gguf_blocks.json [--check]

``--check`` compares with the existing file instead of writing it. A checkout
whose ``quants.py`` differs from the pinned one is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

#: llama.cpp commit whose decoder produced the goldens.
LLAMA_CPP_COMMIT = "f863e4313525bee97d44bd79749cb347f129d511"

#: SHA-256 of ``gguf-py/gguf/quants.py`` at that commit.
QUANTS_SHA256 = "466a8e7219b00bf9744fa09d34072aafe36174f6a22a0f3b9b80d9ae3618c133"

#: Tensor types decoded by the crate, with the number of golden blocks.
TYPES = {
    "F16": 64,
    "BF16": 64,
    "F64": 64,
    "Q8_0": 8,
    "Q4_0": 8,
    "Q4_1": 8,
    "Q5_0": 8,
    "Q5_1": 8,
    "Q2_K": 3,
    "Q3_K": 3,
    "Q4_K": 3,
    "Q5_K": 3,
    "Q6_K": 3,
    "IQ4_NL": 8,
    "IQ4_XS": 3,
    "MXFP4": 12,
}

#: Seed of the random block bytes.
SEED = 20261224

#: Bit pattern stored for every NaN.
CANONICAL_NAN = 0x7FC00000


def canonical_hex(values: Any, numpy: Any) -> str:
    """Encode F32 values as little-endian hexadecimal with one NaN pattern."""

    values = numpy.asarray(values, dtype="<f4")
    bits = values.view("<u4").copy()
    bits[numpy.isnan(values)] = CANONICAL_NAN
    return bits.tobytes().hex()


def generate(gguf_py: Path) -> dict[str, Any]:
    """Decode the seeded blocks of every type and return the golden document."""

    source = gguf_py / "gguf" / "quants.py"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != QUANTS_SHA256:
        raise SystemExit(f"{source} has SHA-256 {digest}, expected {QUANTS_SHA256}")

    import numpy

    sys.path.insert(0, str(gguf_py))
    from gguf import GGMLQuantizationType, quants
    from gguf.constants import GGML_QUANT_SIZES

    generator = numpy.random.default_rng(SEED)
    types: dict[str, dict[str, Any]] = {}
    for name, blocks in TYPES.items():
        kind = GGMLQuantizationType[name]
        _, block_bytes = GGML_QUANT_SIZES[kind]
        data = generator.integers(0, 256, size=(blocks, block_bytes), dtype=numpy.uint8)
        with numpy.errstate(all="ignore"):
            if name == "F64":
                # gguf-py has no F64 decoder; ggml casts to float the same way.
                values = data.reshape(-1).view("<f8").astype("<f4")
            else:
                values = quants.dequantize(data, kind).reshape(-1)
        types[name.lower().replace("_k", "_K")] = {
            "blocks": data.tobytes().hex(),
            "values": canonical_hex(values, numpy),
        }
    return {
        "generator": "scripts/generate_gguf_block_goldens.py",
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "quants_sha256": QUANTS_SHA256,
        "seed": SEED,
        "types": types,
    }


def main(arguments: list[str] | None = None) -> int:
    """Parse arguments, then write or check the golden file."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gguf-py", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args(arguments)
    text = json.dumps(generate(options.gguf_py.expanduser()), indent=1) + "\n"
    if options.check:
        if options.output.read_text(encoding="utf-8") != text:
            print(f"{options.output} differs from the regenerated goldens", file=sys.stderr)
            return 1
        print(f"{options.output} matches")
        return 0
    options.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
