"""How often PyTorch rounds the output of a half-precision projection with a bias.

``operations::linear`` of this crate rounds it twice, after the product and
after adding the bias. The script counts the outputs of
``torch.nn.functional.linear`` that differ from one rounding and from two, on
random operands of the shape that a model passes. It ran on a Mac, so CUDA is
not covered; there the source of PyTorch 2.13.0, which the studies on the
cluster used, hands the bias of a contiguous input to ``addmm``
(``aten/src/ATen/native/Linear.cpp``, lines 121 to 125), one operation as well.

usage: python3 -I bias_rounding.py
"""

import json

import torch


def main():
    """Prints one line per device and dtype."""
    torch.manual_seed(20261224)
    for device in ("cpu", "mps"):
        for name, dtype in (("BF16", torch.bfloat16), ("F16", torch.float16)):
            x = torch.randn(1, 64, 512).to(dtype)
            weight, bias = (torch.randn(256, 512) / 16).to(dtype), torch.randn(256).to(dtype)
            product = x.float() @ weight.float().T
            once = (product + bias.float()).to(dtype)
            twice = (product.to(dtype).float() + bias.float()).to(dtype)
            output = torch.nn.functional.linear(x.to(device), weight.to(device), bias.to(device)).cpu()
            print("BIAS_ROUNDING " + json.dumps({
                "torch": torch.__version__, "device": device, "activations": name, "outputs": output.numel(),
                "differ_from_one_rounding": int((output != once).sum()),
                "differ_from_two_roundings": int((output != twice).sum()),
            }))


if __name__ == "__main__":
    main()
