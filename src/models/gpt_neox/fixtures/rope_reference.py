"""Regenerate the scaled-RoPE oracle with Transformers' own GPT-NeoX model.

Recorded with Transformers 5.2.0 and torch 2.10.0 in F32 on the CPU. Run from any
directory: HF_HUB_OFFLINE=1 python3 src/models/gpt_neox/fixtures/rope_reference.py
No pretrained weights or downloads are involved: every parameter is a fixed sinusoid
that rope_tests.rs rebuilds in the same order.

Each case keeps the config.json that save_pretrained writes, so the Rust test starts
from a real Transformers 5.x file, which states its rotary settings only in the nested
rope_parameters mapping. Two properties of 5.2.0 shape the calls below:

- It replaces the nested partial_rotary_factor with the rotary_pct argument, or with
  0.25 when that is missing, so rotary_pct is always passed.
- Without an attention mask it reads a jump in position_ids as the start of another
  packed sequence and hides everything before it, so an all-ones mask is passed.
"""

import json
import math
import tempfile
from pathlib import Path

import torch
import transformers
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

torch.set_num_threads(1)

HIDDEN, HEADS, HEAD, INNER, VOCAB, LAYERS = 16, 2, 8, 12, 13, 2


class Fixed:
    """Number the parameters: tensor n holds 0.3 sin(0.17 i + 0.013 i^2 + n), row-major in i.

    The quadratic phase gives the matrices full rank, so the logits react to every
    rotary setting by at least 1e-3, far more than F32 rounding.
    """

    def __init__(self):
        self.count = 0

    def __call__(self, *shape):
        count, self.count = self.count, self.count + 1
        phases = (0.17 * i + 0.013 * i * i + count for i in range(math.prod(shape)))
        return torch.tensor([0.3 * math.sin(phase) for phase in phases]).reshape(shape)


def install(model):
    """Copy the fixed parameters in the order rope_tests.rs uses."""
    fixed = Fixed()

    def norm(module):
        module.weight.copy_(1.0 + fixed(HIDDEN))
        module.bias.copy_(fixed(HIDDEN))

    def linear(module, inputs, outputs):
        module.weight.copy_(fixed(outputs, inputs))
        module.bias.copy_(fixed(outputs))

    model.gpt_neox.embed_in.weight.copy_(fixed(VOCAB, HIDDEN))
    for layer in model.gpt_neox.layers:
        norm(layer.input_layernorm)
        norm(layer.post_attention_layernorm)
        # The fused projection stores each head's query, key, and value rows together.
        parts = [(fixed(HIDDEN, HIDDEN), fixed(HIDDEN)) for _ in range(3)]
        packed = layer.attention.query_key_value
        packed.weight.copy_(
            torch.stack([weight.reshape(HEADS, HEAD, HIDDEN) for weight, _ in parts], 1)
            .reshape(3 * HIDDEN, HIDDEN)
        )
        packed.bias.copy_(
            torch.stack([bias.reshape(HEADS, HEAD) for _, bias in parts], 1).reshape(3 * HIDDEN)
        )
        linear(layer.attention.dense, HIDDEN, HIDDEN)
        linear(layer.mlp.dense_h_to_4h, HIDDEN, INNER)
        linear(layer.mlp.dense_4h_to_h, INNER, HIDDEN)
    norm(model.gpt_neox.final_layer_norm)
    model.embed_out.weight.copy_(fixed(VOCAB, HIDDEN))


@torch.no_grad()
def case(name, rotary_pct, rope_parameters, *positions):
    """Run one set of rotary settings at each list of positions."""
    model = GPTNeoXForCausalLM(GPTNeoXConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=LAYERS,
        num_attention_heads=HEADS, intermediate_size=INNER, max_position_embeddings=64,
        rotary_pct=rotary_pct, rope_parameters=rope_parameters, attn_implementation="eager",
    )).eval()
    install(model)
    with tempfile.TemporaryDirectory() as directory:
        model.config.save_pretrained(directory)
        config = json.loads((Path(directory) / "config.json").read_text())
    passes = []
    for position_ids in positions:
        logits = model(
            torch.tensor([[1, 4, 2]]), position_ids=torch.tensor([position_ids]),
            attention_mask=torch.ones(1, 3, dtype=torch.long), use_cache=False,
        ).logits
        # Nine significant digits identify an F32 value exactly.
        rounded = [float(f"{value:.9g}") for value in logits.flatten().tolist()]
        passes.append({"position_ids": position_ids, "logits": rounded})
    return {"name": name, "config": config, "passes": passes}


Path(__file__).with_name("rope_oracle.json").write_text(json.dumps({
    "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
    "cases": [
        case("linear", 0.75, {"rope_type": "linear", "factor": 4.0, "rope_theta": 500000.0},
             [0, 17, 60]),
        # The original context is 32: position 31 still uses short_factor, 32 long_factor.
        case("longrope", 0.5, {
            "rope_type": "longrope", "rope_theta": 5000.0, "factor": 2.0,
            "original_max_position_embeddings": 32,
            "short_factor": [1.0, 1.5], "long_factor": [2.0, 5.0],
        }, [0, 13, 31], [0, 13, 32]),
    ],
}, indent=2) + "\n")
