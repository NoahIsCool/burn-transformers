#!/usr/bin/env python3
"""Record the activations of the official hybrid models, and what edits of them do.

The Rust library shows every quantity inside a block by name and lets experiments
change it, also in the passes of a cached generation. Its own tests compare cached
with complete passes, so they cannot tell whether a name stands for the quantity of
the official code. This script can: it runs tiny models of Qwen3.5 and Nemotron-H
through the official modules with their official caches, first a prompt and then one
token at a time, and wraps their functions to read and to change each activation.

Golden files hold no weights. Those follow from the name of each tensor
(``seeded_values``), adjusted by the ``weights`` table of the case, so that the Rust
test computes the same ones. The other entries are

* ``points``: for every activation point and every token, a checksum of what the
  official code computed (``checksums``),
* ``edits``: for every point that takes edits, checksums of the logits after the
  tokens of ``bends`` were changed there from ``x`` to ``f x + x² / 4``.

Row 0 begins with padding, whose checksums are left out (``null``). A value at a link
that the causal mask hides counts as zero, because a pass that lacks the key cannot
compute it.

The official code computes everything except a few quantities that it never forms:
the divisor of a norm, what a single head of an attention reads and adds to the
output, the attention matrix with its scores, and the neurons and the output of a
single expert. The script writes out their definitions, and it checks that a run in
which it reads everything still gives the logits of the untouched official model.

Qwen3.5 uses a release of Transformers. The release lacks Nemotron-H, which uses a
clean checkout of the source at the commit ``CHECKOUT``. Neither needs a tokenizer or
contacts a model hub.

Usage::

    python3 -I scripts/generate_hook_goldens.py --output tests/fixtures/hook_goldens \\
        [--transformers-source CHECKOUT_DIR]

With the checkout the script writes the golden of Nemotron-H, and without it that of
Qwen3.5.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Callable, Iterable

# Keep the reference deterministic and local before importing ML packages.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")

#: Commit of Transformers whose Nemotron-H the library follows.
CHECKOUT = "cfa309cfa34b5497a32fd50af49aa97aac94c054"
#: Token IDs of the two rows.
ROWS = [[0, 0, 3, 17, 8, 25, 11, 4, 29, 7], [12, 5, 30, 9, 21, 14, 7, 2, 19, 26]]
#: Columns of padding in front of the first row.
PADDING = 2
#: Columns of the prompt; one token at a time follows.
PROMPT = 6
#: Row, column, and factor ``f`` of the tokens that an edit changes: one of the
#: prompt and one decoded token of the padded row, and one of the other prompt.
BENDS = [[0, 4, 0.5], [0, 7, 0.75], [1, 2, 0.25]]
#: Fractional part of the golden ratio, which spreads the weights of a checksum.
GOLDEN_RATIO = 0.6180339887498949
#: Largest difference between the logits of a recorded and an untouched official run.
SPREAD = 1e-5

#: Settings that both models share.
COMMON: dict[str, Any] = {
    "vocab_size": 32,
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "max_position_embeddings": 64,
    "tie_word_embeddings": False,
}

#: Case name -> settings, and the scale and shift of the seeded values by name ending.
#: The first ending that fits counts. Decays then lie around one half, and every norm
#: scales by about one.
CASES: dict[str, dict[str, Any]] = {
    "qwen3-5": {
        "config": COMMON
        | {
            "num_hidden_layers": 3,
            "layer_types": ["linear_attention", "full_attention", "linear_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 6,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "partial_rotary_factor": 1.0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 1, 1],
            },
        },
        "weights": [
            [".A_log", 2.0, -1.0],
            [".dt_bias", 2.0, 0.0],
            [".linear_attn.norm.weight", 0.8, 1.0],
            ["norm.weight", 0.8, 0.0],
            ["embed_tokens.weight", 8.0, 0.0],
            ["", 2.5, 0.0],
        ],
    },
    "nemotron-h": {
        "config": COMMON
        | {
            "layers_block_type": ["linear_attention", "moe", "full_attention", "mlp", "linear_attention"],
            "ssm_state_size": 5,
            "mamba_num_heads": 4,
            "mamba_head_dim": 4,
            "n_groups": 2,
            "conv_kernel": 4,
            "expand": 1,
            "chunk_size": 4,
            "time_step_min": 0.001,
            "use_mamba_kernels": False,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 12,
            "moe_shared_expert_intermediate_size": 10,
            "moe_latent_size": 6,
            "n_group": 1,
            "topk_group": 1,
            "routed_scaling_factor": 1.5,
            "norm_topk_prob": True,
        },
        "weights": [
            [".A_log", 2.0, -1.0],
            [".dt_bias", 2.0, -0.5],
            [".D", 0.8, 1.0],
            ["norm.weight", 0.8, 1.0],
            ["norm_f.weight", 0.8, 1.0],
            [".e_score_correction_bias", 0.5, 0.0],
            ["embeddings.weight", 8.0, 0.0],
            ["", 2.5, 0.0],
        ],
    },
}


# Numbers that the Rust test computes in the same way.


def seeded_values(name: str, count: int) -> list[float]:
    """Return ``count`` reproducible numbers in ``[-0.25, 0.25)`` that depend on ``name``.

    SplitMix64 (Steele, Lea, and Flood 2014) starts from the FNV-1a hash of the name.
    ``src/models/shared/tiny_checkpoints.rs`` has the same function.
    """

    mask = (1 << 64) - 1
    state = 0xCBF29CE484222325
    for byte in name.encode():
        state = ((state ^ byte) * 0x100000001B3) & mask
    values = []
    for _ in range(count):
        state = (state + 0x9E3779B97F4A7C15) & mask
        mixed = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        mixed = ((mixed ^ (mixed >> 27)) * 0x94D049BB133111EB) & mask
        mixed ^= mixed >> 31
        values.append((mixed >> 40) / (1 << 25) - 0.25)
    return values


def single(value: float) -> float:
    """Round a number to F32."""

    return struct.unpack("<f", struct.pack("<f", value))[0]


def adjusted_values(name: str, count: int, weights: list[list[Any]]) -> list[float]:
    """Return the values of one tensor, scaled and shifted in F32 by the first fitting entry."""

    scale, shift = next((scale, shift) for ending, scale, shift in weights if name.endswith(ending))
    return [single(single(value * scale) + shift) for value in seeded_values(name, count)]


def checksum_weight(index: int) -> float:
    """Return the weight in ``[-0.5, 0.5)`` of the value at a flat index."""

    return math.fmod((index + 1) * GOLDEN_RATIO, 1.0) - 0.5


def bend(x: Any, factor: float) -> Any:
    """Return ``factor x + x² / 4``."""

    return x * factor + x * x * 0.25


def rounded(value: float) -> float:
    """Return a number with seven significant digits."""

    return float(f"{value:.7g}")


# What the wrapped official functions tell.


class Recorder:
    """Reads the activations of one run and changes those that an experiment edits.

    An activation has the axes ``[row, column, ...]``, or its columns are at the axis
    ``token``. Its name is that of the Rust library.
    """

    def __init__(self, edited: str | None = None) -> None:
        """Record a run that changes the tokens of ``BENDS`` at the point ``edited``."""

        self.edited = edited
        self.columns = range(0)
        self.layer: int | None = None
        self.seen: dict[str, list[Any]] = {}

    def show(self, name: str, value: Any, token: int = 1) -> Any:
        """Record an activation and return it as later computations should read it."""

        if self.layer is not None:
            name = f"decoder.layers.{self.layer}.{name}"
        assert value.shape[token] == len(self.columns), (name, value.shape)
        if name == self.edited:
            value = value.clone()
            for row, column, factor in BENDS:
                if column in self.columns:
                    chosen = (row, *[slice(None)] * (token - 1), column - self.columns.start)
                    value[chosen] = bend(value[chosen], factor)
        self.seen.setdefault(name, []).append(value.movedim(token, 1).detach().clone().float())
        return value

    def activations(self) -> dict[str, Any]:
        """Join the passes of every activation; keys that a pass lacked read zero."""

        import torch.nn.functional as F

        width = len(ROWS[0])
        joined = {}
        for name, passes in self.seen.items():
            if name.endswith((".scores", ".pattern")):
                passes = [F.pad(part, (0, width - part.shape[-1])) for part in passes]
            joined[name] = _cat(passes)
        for name in [name for name in joined if name.endswith(".scores")]:
            joined[name] *= joined[name.replace(".scores", ".pattern")] > 0
        return joined


def _cat(passes: list[Any]) -> Any:
    """Join the passes of one activation at the column axis."""

    import torch

    return torch.cat(passes, 1)


class Wrapped:
    """Replaces official functions by versions that report to the current recorder."""

    def __init__(self) -> None:
        """Start without a recorder; nothing may run before one is set."""

        self.recorder = Recorder()

    def show(self, name: str, value: Any, token: int = 1) -> Any:
        """Report to the current recorder."""

        return self.recorder.show(name, value, token)

    def output(self, module: Any, name: str, before: str | None = None) -> None:
        """Show the result of a module, and its input if ``before`` names it."""

        inner = module.forward

        def forward(x: Any) -> Any:
            """Run the official module on what the recorder returns."""

            return self.show(name, inner(x if before is None else self.show(before, x)))

        module.forward = forward

    def norm(self, module: Any, epsilon: float, scale: str, name: str) -> None:
        """Show the divisor ``sqrt(mean(x²) + epsilon)`` and the result of an RMS norm."""

        inner = module.forward

        def forward(x: Any) -> Any:
            """Divide by what the recorder returns instead of the official divisor."""

            divisor = (x.pow(2).mean(-1, keepdim=True) + epsilon).sqrt()
            shown = self.show(scale, divisor)
            return self.show(name, inner(x) * (divisor / shown))

        module.forward = forward

    def heads(self, module: Any, name: str, count: int) -> None:
        """Show a projection as ``[row, column, head, channel]``."""

        inner = module.forward

        def forward(x: Any) -> Any:
            """Run the official projection and show the heads of its result."""

            y = inner(x)
            return self.show(name, y.reshape(*y.shape[:2], count, -1)).reshape(y.shape)

        module.forward = forward

    def head_inputs(self, module: Any, name: str, count: int) -> None:
        """Show what every head of a projection without bias reads."""

        import torch

        inner = module.forward

        def forward(x: Any) -> Any:
            """Add what the changed input of a head adds to its part of the official result."""

            each = x.unsqueeze(2).expand(-1, -1, count, -1)
            weight = module.weight.reshape(count, -1, x.shape[-1])
            change = torch.einsum("bthd,hcd->bthc", self.show(name, each) - each, weight)
            return inner(x) + change.flatten(2)

        module.forward = forward

    def head_output(self, module: Any, count: int) -> None:
        """Show what every head adds to the result of an output projection without bias."""

        import torch

        inner = module.forward

        def forward(x: Any) -> Any:
            """Add what the recorder changed to the official sum over the heads."""

            weight = module.weight.reshape(module.weight.shape[0], count, -1)
            each = torch.einsum("bthc,dhc->bthd", x.reshape(*x.shape[:2], count, -1), weight)
            return inner(x) + (self.show("attention.head_output", each) - each).sum(2)

        module.forward = forward

    def attention(self) -> Callable[..., tuple[Any, Any]]:
        """Return the official eager attention, written out to show what it computes."""

        import torch

        def forward(module: Any, query: Any, key: Any, value: Any, mask: Any, scaling: float, **_: Any) -> Any:
            """Attend with the arguments and the results of ``eager_attention_forward``."""

            key, value = (x.repeat_interleave(module.num_key_value_groups, 1) for x in (key, value))
            scores = self.show("attention.scores", query @ key.transpose(2, 3) * scaling, token=2)
            pattern = torch.softmax(scores if mask is None else scores + mask, -1, dtype=torch.float32)
            pattern = self.show("attention.pattern", pattern, token=2)
            context = self.show("attention.head_context", pattern @ value, token=2)
            return context.transpose(1, 2).contiguous(), pattern

        return forward

    def layer(self, module: Any, index: int) -> None:
        """Show the residual stream around a block, whose own points get its number."""

        inner = module.forward

        def forward(hidden_states: Any, **options: Any) -> Any:
            """Run the official block between two points."""

            self.recorder.layer = index
            self.recorder.correction = 0.0
            output = inner(self.show("residual.pre", hidden_states), **options)
            output = self.show("residual.post", output + self.recorder.correction)
            self.recorder.layer = None
            return output

        module.forward = forward

    def middle(self, module: Any) -> None:
        """Show the residual stream between two branches, which ``module`` reads.

        The official block also adds its second branch to this state. What the
        recorder changes is therefore added again at the end of the block.
        """

        inner = module.forward

        def forward(x: Any) -> Any:
            """Remember the change and run the official module on the changed state."""

            shown = self.show("residual.mid", x)
            self.recorder.correction = shown - x
            return inner(shown)

        module.forward = forward

    def mixer(self, module: Any) -> None:
        """Show the result of a mixer or of a feed-forward network without a tuple."""

        inner = module.forward
        module.forward = lambda *args, **options: self.show("attention.output", inner(*args, **options))

    def attending(self, module: Any) -> None:
        """Show the result of an attention, which returns its pattern too."""

        inner = module.forward

        def forward(*args: Any, **options: Any) -> Any:
            """Run the official attention and show the first of its results."""

            output, pattern = inner(*args, **options)
            return self.show("attention.output", output), pattern

        module.forward = forward

    def activation(self, module: Any, name: str) -> None:
        """Show the result of the activation function of a feed-forward network."""

        import torch

        function = module.act_fn
        module.act_fn = torch.nn.Identity()
        module.act_fn.forward = lambda x: self.show(name, function(x))

    def neurons(self, module: Any) -> None:
        """Show the input of the output projection of a feed-forward network."""

        inner = module.forward
        module.forward = lambda x: inner(self.show("mlp.neurons", x))


# The official models.


def projections(attention: Any, config: Any) -> list[tuple[Any, str, int]]:
    """Return the input projections of an attention, their names, and their numbers of heads."""

    return [
        (attention.q_proj, "query", config.num_attention_heads),
        (attention.k_proj, "key", config.num_key_value_heads),
        (attention.v_proj, "value", config.num_key_value_heads),
    ]


def wrap_qwen(model: Any, modeling: Any, config: Any) -> Wrapped:
    """Make every activation of Qwen3.5 pass through a recorder."""

    import torch
    import torch.nn.functional as F

    wrapped = Wrapped()
    show = wrapped.show
    base = model.model
    wrapped.output(base.embed_tokens, "decoder.embedding")
    wrapped.norm(base.norm, base.norm.eps, "decoder.final_norm_scale", "decoder.final_norm")

    def recurrence(inner: Callable[..., Any]) -> Callable[..., Any]:
        """Show what a gated delta rule reads and what its heads return."""

        def rule(query: Any, key: Any, value: Any, g: Any, beta: Any, use_qk_l2norm_in_kernel: bool, **state: Any) -> Any:
            """Run the official rule on normalized keys; ``g`` is the logarithm of the decay."""

            assert use_qk_l2norm_in_kernel
            query = show("attention.recurrence.query", modeling.l2norm(query, eps=1e-6))
            key = show("attention.recurrence.key", modeling.l2norm(key, eps=1e-6))
            value = show("attention.recurrence.value", value)
            decay = g.exp()
            shown = show("attention.recurrence.decay", decay)
            g = torch.where(shown == decay, g, shown.log())
            beta = show("attention.recurrence.write_strength", beta)
            output, state = inner(query, key, value, g=g, beta=beta, **state)
            return show("attention.recurrence.head_output", output), state

        return rule

    def gated_norm(module: Any) -> None:
        """Show the activated gate with which the norm behind a recurrence multiplies."""

        inner = module.forward

        def forward(x: Any, gate: Any) -> Any:
            """Multiply the official norm by what the recorder returns."""

            shape = (len(ROWS), -1, config.linear_num_value_heads, gate.shape[-1])
            gamma = F.silu(gate)
            shown = show("attention.recurrence.output_gate", gamma.reshape(shape)).reshape(gamma.shape)
            # `silu(u) = 1` at this `u`, so the official module returns the bare norm.
            one = torch.full_like(gate, 1.2784645427610738)
            return torch.where(shown == gamma, inner(x, gate), inner(x, one) * shown)

        module.forward = forward

    def fused_query(module: Any) -> None:
        """Show the output gate that the query projection of an attention also computes."""

        inner, heads, width = module.forward, config.num_attention_heads, config.head_dim

        def forward(x: Any) -> Any:
            """Return gate logits whose sigmoid is what the recorder returns."""

            query, gate = inner(x).reshape(*x.shape[:2], heads, 2 * width).split(width, -1)
            opened = gate.sigmoid()
            shown = show("attention.output_gate", opened)
            gate = torch.where(shown == opened, gate, shown.double().logit().float())
            return torch.cat([query, gate], -1).reshape(*x.shape[:2], -1)

        module.forward = forward

    for index, layer in enumerate(base.layers):
        wrapped.layer(layer, index)
        for norm, scale, name in [
            (layer.input_layernorm, "attention_norm.scale", "attention.input"),
            (layer.post_attention_layernorm, "mlp_norm.scale", "mlp.input"),
        ]:
            wrapped.norm(norm, norm.eps, scale, name)
        wrapped.middle(layer.post_attention_layernorm)
        mlp = layer.mlp
        wrapped.output(mlp.gate_proj, "mlp.pre_activation")
        wrapped.activation(mlp, "mlp.activation")
        wrapped.output(mlp.up_proj, "mlp.content")
        wrapped.neurons(mlp.down_proj)
        wrapped.output(mlp, "mlp.output")
        if config.layer_types[index] == "full_attention":
            attention = layer.self_attn
            for projection, part, count in projections(attention, config):
                wrapped.head_inputs(projection, f"attention.{part}_input", count)
            fused_query(attention.q_proj)
            wrapped.heads(attention.v_proj, "attention.value", config.num_key_value_heads)
            wrapped.head_output(attention.o_proj, config.num_attention_heads)
            wrapped.attending(attention)
        else:
            mixer = layer.linear_attn
            mixer.chunk_gated_delta_rule = recurrence(mixer.chunk_gated_delta_rule)
            mixer.recurrent_gated_delta_rule = recurrence(mixer.recurrent_gated_delta_rule)
            gated_norm(mixer.norm)
            wrapped.mixer(mixer)

    rotate = modeling.apply_rotary_pos_emb

    def rotated(query: Any, key: Any, cosines: Any, sines: Any) -> tuple[Any, Any]:
        """Show queries and keys as they meet in the scores."""

        query, key = rotate(query, key, cosines, sines)
        return show("attention.query", query, token=2), show("attention.key", key, token=2)

    modeling.apply_rotary_pos_emb = rotated
    modeling.eager_attention_forward = wrapped.attention()
    return wrapped


def wrap_nemotron(model: Any, modeling: Any, config: Any) -> Wrapped:
    """Make every activation of Nemotron-H pass through a recorder."""

    import torch
    import torch.nn.functional as F

    wrapped = Wrapped()
    show = wrapped.show
    base = model.model
    wrapped.output(base.embeddings, "decoder.embedding")
    wrapped.norm(base.norm_f, base.norm_f.variance_epsilon, "decoder.final_norm_scale", "decoder.final_norm")

    def shown_inputs(value: Any, step: Any, rate: Any, write: Any, read: Any) -> tuple[Any, ...]:
        """Show the inputs of a scan, ``[row, column, head, ...]``.

        The scan computes the decay ``exp(step · rate)``, so another decay is another
        rate of the same token.
        """

        value = show("attention.recurrence.value", value)
        write = show("attention.recurrence.write", write)
        read = show("attention.recurrence.read", read)
        step = show("attention.recurrence.time_step", step)
        decay = torch.exp(step * rate)
        shown = show("attention.recurrence.decay", decay)
        rate = torch.where(shown == decay, rate.expand_as(step), shown.log() / step)
        return value, step, rate, write, read

    chunks, update = modeling.mamba2_chunk_scan, modeling.mamba2_selective_state_update

    def chunk_scan(
        value: Any, dt: Any, A: Any, B: Any, C: Any, dt_bias: Any, dt_limit: Any, dt_softplus: bool, **options: Any
    ) -> Any:
        """Run the official scan of a prompt on steps that are already positive."""

        assert dt_softplus
        step = F.softplus(dt + dt_bias).clamp(*dt_limit)
        value, step, rate, write, read = shown_inputs(value, step, A, B, C)
        whole = {"dt_bias": None, "dt_softplus": False, "dt_limit": (0.0, math.inf)}
        output = chunks(value, step, rate, write, read, **whole, **options)
        if options.get("return_final_states"):
            return show("attention.recurrence.head_output", output[0]), output[1]
        return show("attention.recurrence.head_output", output)

    def state_update(
        state: Any, value: Any, dt: Any, A: Any, B: Any, C: Any, D: Any, z: Any, dt_bias: Any, dt_softplus: bool
    ) -> Any:
        """Run the official update for one token, whose tensors have no column axis."""

        assert dt_softplus and z is None
        # Steps and rates arrive repeated over the channels and coordinates of a head.
        step = F.softplus(dt[:, None, :, 0] + dt_bias[:, 0])
        inputs = shown_inputs(value[:, None], step, A[:, 0, 0], B[:, None], C[:, None])
        value, step, rate, write, read = (x[:, 0] for x in inputs)
        step = step[..., None].expand(dt.shape)
        rate = rate[..., None, None].expand(*dt.shape, read.shape[-1])
        output = update(state, value, step, rate, write, read, D, z=None, dt_bias=None, dt_softplus=False)
        return show("attention.recurrence.head_output", output[:, None])[:, 0]

    modeling.mamba2_chunk_scan, modeling.mamba2_selective_state_update = chunk_scan, state_update
    modeling.eager_attention_forward = wrapped.attention()

    def gated_norm(module: Any) -> None:
        """Show the activated gate with which the norm behind a recurrence multiplies."""

        inner = module.forward

        def forward(x: Any, gate: Any) -> Any:
            """Move the change of the gate into the scan, by which it is multiplied."""

            gamma = F.silu(gate.float())
            shape = (*gate.shape[:2], config.mamba_num_heads, -1)
            shown = show("attention.recurrence.output_gate", gamma.reshape(shape)).reshape(gamma.shape)
            # The gate of padding is zero.
            return inner(torch.where(shown == gamma, x, x * (shown / gamma)), gate)

        module.forward = forward

    def routed(block: Any) -> None:
        """Show the router, the experts, and both branches of a sparse network."""

        gate, experts = block.gate, block.experts
        route, mix = gate.forward, experts.forward

        def grid(x: Any) -> Any:
            """Restore the row and column axes that the official block flattens."""

            return x.reshape(len(ROWS), -1, *x.shape[1:])

        def route_tokens(x: Any) -> Any:
            """Run the official router, whose only matrix product yields its scores."""

            linear = F.linear
            F.linear = lambda x, weight: show("mlp.router_logits", grid(linear(x, weight))).flatten(0, 1)
            try:
                scores, weights, ids = route(x)
            finally:
                F.linear = linear
            # The official order is unspecified. The library lists the best expert first.
            ranks = (scores.sigmoid() + gate.e_score_correction_bias).gather(1, ids)
            order = ranks.argsort(-1, descending=True)
            weights, ids = weights.gather(1, order), ids.gather(1, order)
            show("mlp.expert_ids", grid(ids))
            return scores, show("mlp.router_weights", grid(weights)).flatten(0, 1), ids

        def run_experts(x: Any, ids: Any, weights: Any) -> Any:
            """Add what the recorder changed to the official sum over the experts."""

            up, down = experts.up_proj[ids], experts.down_proj[ids]
            neurons = experts.act_fn(torch.einsum("td,tknd->tkn", x, up))
            shown = show("mlp.expert_neurons", grid(neurons)).flatten(0, 1)
            outputs = torch.einsum("tkn,tkdn->tkd", shown, down) * weights[..., None]
            total = show("mlp.expert_outputs", grid(outputs)).flatten(0, 1)
            before = torch.einsum("tkn,tkdn->tkd", neurons, down) * weights[..., None]
            return mix(x, ids, weights) + (total - before).sum(1)

        gate.forward, experts.forward = route_tokens, run_experts
        lift = block.fc2_latent_proj.forward
        block.fc2_latent_proj.forward = lambda x: show("mlp.routed_output", grid(lift(x))).flatten(0, 1)
        wrapped.output(block.shared_experts, "mlp.shared_output")
        wrapped.output(block, "mlp.output")

    for index, layer in enumerate(base.layers):
        wrapped.layer(layer, index)
        kind, mixer = config.layers_block_type[index], layer.mixer
        side = "attention" if kind.endswith("attention") else "mlp"
        wrapped.norm(layer.norm, layer.norm.variance_epsilon, f"{side}_norm.scale", f"{side}.input")
        if kind == "linear_attention":
            gated_norm(mixer.norm)
            wrapped.mixer(mixer)
        elif kind == "full_attention":
            for projection, part, count in projections(mixer, config):
                wrapped.head_inputs(projection, f"attention.{part}_input", count)
                wrapped.heads(projection, f"attention.{part}", count)
            wrapped.head_output(mixer.o_proj, config.num_attention_heads)
            wrapped.attending(mixer)
        elif kind == "mlp":
            wrapped.output(mixer.up_proj, "mlp.pre_activation")
            wrapped.activation(mixer, "mlp.activation")
            wrapped.neurons(mixer.down_proj)
            wrapped.output(mixer, "mlp.output")
        else:
            routed(mixer)
    return wrapped


def checkpoint_name(name: str) -> tuple[str, bool]:
    """Return the published name of a parameter, and whether it stacks all experts.

    Transformers names the backbone of Nemotron-H ``model`` and stacks its experts. The
    published files say ``backbone`` and hold every expert's matrix for itself, for
    which the returned name has the place ``{}``.
    """

    name = name.replace("model.", "backbone.", 1) if name.startswith("model.") else name
    for matrix in ("up_proj", "down_proj"):
        if name.endswith(f".experts.{matrix}"):
            return f"{name.removesuffix(matrix)}{{}}.{matrix}.weight", True
    return name, False


def fill_parameters(model: Any, weights: list[list[Any]], published: Callable[[str], tuple[str, bool]]) -> None:
    """Give every parameter and buffer the values that follow from its published name."""

    import torch

    for name, tensor in model.state_dict().items():
        name, stacked = published(name)
        for part, matrix in enumerate(tensor) if stacked else [(0, tensor)]:
            values = adjusted_values(name.format(part) if stacked else name, matrix.numel(), weights)
            matrix.copy_(torch.tensor(values, dtype=torch.float32).reshape(matrix.shape))


# Runs.


def run(model: Any, new_cache: Callable[[], Any], wrapped: Wrapped | None, passes: Iterable[range]) -> Any:
    """Evaluate the rows in cached passes, and return the logits ``[row, column, token]``."""

    import torch

    ids = torch.tensor(ROWS)
    valid = torch.ones_like(ids)
    valid[0, :PADDING] = 0
    positions = (valid.cumsum(1) - 1).clamp(min=0)
    cache, logits = new_cache(), []
    for columns in passes:
        if wrapped is not None:
            wrapped.recorder.columns = columns
        chosen = slice(columns.start, columns.stop)
        output = model(
            input_ids=ids[:, chosen],
            attention_mask=valid[:, : columns.stop],
            position_ids=positions[:, chosen],
            cache_position=torch.arange(columns.start, columns.stop),
            past_key_values=cache,
            use_cache=True,
        )
        logits.append(output.logits.float())
    return _cat(logits)


def checksums(activation: Any) -> list[list[float | None]]:
    """Return one weighted sum for every column of every row, in F64.

    The weights follow the flat index over the axes behind the column, so that a swap
    of heads or channels changes the sum. Padding has no checksum.
    """

    import torch

    flat = activation.double().flatten(2)
    weights = torch.tensor([checksum_weight(index) for index in range(flat.shape[2])], dtype=torch.float64)
    rows = [[rounded(value) for value in row] for row in (flat @ weights).tolist()]
    rows[0][:PADDING] = [None] * PADDING
    return rows


def generate(name: str) -> dict[str, Any]:
    """Run the official model of one case and return its golden."""

    import torch
    import transformers

    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    case = CASES[name]
    if name == "qwen3-5":
        from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

        config = transformers.Qwen3_5TextConfig(**case["config"], attn_implementation="eager")
        model_type, wrap, published = modeling.Qwen3_5ForCausalLM, wrap_qwen, lambda name: (name, False)
        new_cache = lambda: modeling.Qwen3_5DynamicCache(config=config)
    else:
        from transformers.models.nemotron_h import modeling_nemotron_h as modeling

        config = transformers.NemotronHConfig(**case["config"], attn_implementation="eager")
        # The loop over experts of the modeling file: `torch._grouped_mm` refuses small matrices.
        config._experts_implementation = "eager"
        model_type, wrap, published = modeling.NemotronHForCausalLM, wrap_nemotron, checkpoint_name
        new_cache = lambda: transformers.DynamicCache(config=config)
    model = model_type(config).float().eval()
    fill_parameters(model, case["weights"], published)
    width = len(ROWS[0])
    passes = [range(PROMPT), *(range(column, column + 1) for column in range(PROMPT, width))]
    untouched = run(model, new_cache, None, passes)
    wrapped = wrap(model, modeling, config)
    logits = run(model, new_cache, wrapped, passes)
    gap = (logits - untouched).abs().max().item()
    if not gap <= SPREAD:
        raise SystemExit(f"{name}: reading the activations changes the logits by {gap}")
    seen = wrapped.recorder.activations()
    points = {point: checksums(activation) for point, activation in seen.items()}
    edits = {}
    for point in points:
        if point.endswith(".expert_ids"):
            continue
        wrapped.recorder = Recorder(point)
        edits[point] = checksums(run(model, new_cache, wrapped, passes))
    commit = {} if name == "qwen3-5" else {"transformers_commit": CHECKOUT}
    return {
        "case": name,
        "generator": {"torch": torch.__version__, "transformers": transformers.__version__} | commit,
        "config": {"model_type": config.model_type} | case["config"],
        "weights": case["weights"],
        "rows": ROWS,
        "padding": PADDING,
        "prompt": PROMPT,
        "bends": BENDS,
        "logits": checksums(logits),
        "points": points,
        "edits": edits,
    }


def write(golden: dict[str, Any], path: Path) -> None:
    """Write a golden with one line for each point."""

    lines = []
    for key, value in golden.items():
        if key in ("points", "edits"):
            entries = ",\n".join(f"  {json.dumps(point)}: {json.dumps(rows)}" for point, rows in value.items())
            lines.append(f"{json.dumps(key)}: {{\n{entries}\n }}")
        else:
            lines.append(f"{json.dumps(key)}: {json.dumps(value)}")
    path.write_text("{\n " + ",\n ".join(lines) + "\n}\n")


def use_checkout(root: Path) -> None:
    """Import Transformers from a clean checkout of the commit `CHECKOUT`."""

    def git(*arguments: str) -> str:
        """Return the output of a Git command in the checkout."""

        # An inherited GIT_DIR would win over -C and name another repository.
        environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
        command = ["git", "-C", str(root), *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True, env=environment).stdout.strip()

    if git("rev-parse", "HEAD") != CHECKOUT or git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{root} is not a clean checkout of {CHECKOUT}")
    # The checkout asks for the newest tokenizers when it is imported. Nothing here reads text.
    unchecked = types.ModuleType("transformers.dependency_versions_check")
    unchecked.dep_version_check = lambda *_: None
    sys.modules[unchecked.__name__] = unchecked
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "src"))


def main() -> int:
    """Parse arguments and generate the golden that fits the installed Transformers."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="folder for the goldens")
    parser.add_argument(
        "--transformers-source",
        type=Path,
        metavar="CHECKOUT_DIR",
        help=f"checkout of Transformers at {CHECKOUT}, for Nemotron-H",
    )
    args = parser.parse_args()
    name = "qwen3-5"
    if args.transformers_source is not None:
        name = "nemotron-h"
        use_checkout(args.transformers_source.resolve(strict=True))
    golden = generate(name)
    args.output.mkdir(parents=True, exist_ok=True)
    write(golden, args.output / f"{name}.json")
    print(json.dumps({"case": name, "points": len(golden["points"]), "edits": len(golden["edits"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
