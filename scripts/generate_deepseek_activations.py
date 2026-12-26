#!/usr/bin/env python3
"""Regenerate the official DeepSeek activations that ``tests/deepseek_activations.rs`` compares.

The tiny checkpoints of ``tests/fixtures/tiny_goldens`` fix what a model returns. This
generator fixes what its activation points show and what an edit of each of them does. It runs
three of those checkpoints in Transformers with forward hooks, and writes a fingerprint of
every activation that the crate's hooks show, for every call of one small program
(:data:`PROGRAM`):

* calls of several tokens and of one, which the crate evaluates with different equations,
  over rows of unequal length with padding before and between the tokens;
* two calls that edit one activation of every kind, so that the later ones show what the
  cache keeps of such an edit;
* a truncation, after which one row has lost its edits, and a new order of the rows.

# What the official code provides, and what this script computes

Hidden states, latents, norms, router scores, and the outputs of modules are read, and
changed, by forward hooks. The keys and values pass through the ``update`` of the cache;
queries, attention probabilities, and head contexts through the module function
``eager_attention_forward``. The official code has no variable for five other activations, so
they are computed here from its tensors, and each is checked against a tensor that it has:

* the scores before the mask, whose masked softmax must be the official probabilities;
* what every head adds to the output, whose sum must be the official output;
* the neurons and the weighted outputs of every expert that runs for a token, whose sum must
  be the official output of the experts;
* the divisors of the norms, which must give the official normalized states.

Where the official code computes something for all heads at once, an edit of one head's part
adds the difference that it makes, computed by the same official modules.

A truncated token stays in the official cache and is hidden by the attention mask. Positions
are always explicit, so nothing else depends on the columns.

# Differences of layout

DeepSeek-V2 rotates pairs of adjacent channels. The crate, like DeepSeek-V3 in Transformers,
keeps the two parts of all pairs in two halves, so the rotary channels of V2 are reordered.
The crate numbers cached keys by their position in the row's text, so the columns of dropped
tokens and padding are taken out of the scores and probabilities. It lists the experts of a
token by falling score.

# Fingerprints

:func:`fingerprint` is a fixed linear functional of an activation's numbers at one call and
row, whose coefficients follow no pattern of the tensor's axes. A wrong or misplaced number
changes it, unless several such changes happen to cancel. The 4,690 numbers of the file stand
for 333,980.

Usage::

    python3 -I scripts/generate_deepseek_activations.py [--check | --output FILE]

``--check`` compares a new run with the committed file, up to :data:`CHECK_TOLERANCE`, and
exits nonzero on any difference. The run is refused unless the installed ``transformers`` and
``torch`` are the pinned releases. No model hub is contacted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

#: Releases the committed file was generated with.
PINNED_VERSIONS = {"transformers": "5.2.0", "torch": "2.10.0"}
#: Root of the repository.
ROOT = Path(__file__).resolve().parents[1]
#: Tiny checkpoints: latent and direct queries, and all three routing policies.
CASES = ("deepseek-v2", "deepseek-v3", "moonlight")
#: The committed file.
OUTPUT = ROOT / "tests" / "fixtures" / "deepseek_activations.json"
#: Numbers of one token in the index of a fingerprint. Every activation has fewer per token.
TOKEN_STRIDE = 256
#: Keys of one head in that index; no row of the program becomes longer.
KEY_STRIDE = 16
#: Largest difference of two fingerprints of the same call that ``--check`` accepts.
CHECK_TOLERANCE = 1e-5



def edit(point: str, row: int, column: int, scale: float, shift: float,
         head: int | None = None) -> dict[str, Any]:
    """Describes an edit: the numbers ``x`` at one token (and head) become ``scale x + shift``."""

    return {"point": f"decoder.{point}", "row": row, "column": column, "head": head,
            "scale": scale, "shift": shift}


#: What happens to the two rows of the cache, in order.
#:
#: ``valid`` marks the columns that hold a token. The third and the fourth call edit every kind
#: of activation once. After them layer 1 still holds latents alone, and the other layers hold
#: the keys and values of every head.
PROGRAM: tuple[dict[str, Any], ...] = (
    {
        "operation": "append",
        "tokens": [[0, 0, 7, 41, 12], [33, 5, 0, 18, 27]],
        "valid": [[False, False, True, True, True], [True, True, False, True, True]],
        "edits": [],
    },
    {"operation": "append", "tokens": [[64], [9]], "valid": [[True], [True]], "edits": []},
    {
        "operation": "append",
        "tokens": [[80], [22]],
        "valid": [[True], [True]],
        "edits": [
            edit("layers.0.attention.query_input", 0, 0, 1.5, 0.25, head=3),
            edit("layers.0.attention.head_context", 1, 0, -0.5, 0.25, head=2),
            edit("layers.1.attention.query_latent", 0, 0, 0.5, 0.25),
            edit("layers.1.attention.kv_latent", 1, 0, -0.75, 0.25),
            edit("layers.1.attention.pattern", 0, 0, 0.5, 0.125, head=1),
            edit("layers.2.attention.value", 0, 0, 0.5, -0.5, head=1),
            edit("layers.2.attention.head_output", 1, 0, 2.0, -0.25, head=0),
            edit("layers.3.attention.query", 0, 0, -1.0, 0.5, head=1),
            edit("layers.3.attention.scores", 1, 0, 1.5, 0.0, head=2),
        ],
    },
    {
        "operation": "append",
        "tokens": [[15, 3], [71, 0]],
        "valid": [[True, True], [True, False]],
        "edits": [
            edit("embedding", 1, 0, 1.25, 0.0),
            edit("layers.0.attention.key", 0, 0, -1.0, 0.0, head=2),
            edit("layers.0.mlp.pre_activation", 0, 1, 1.5, 0.25),
            edit("layers.0.mlp.activation", 0, 0, 0.5, 0.125),
            edit("layers.0.mlp.content", 1, 0, -1.0, 0.0),
            edit("layers.0.mlp.neurons", 0, 0, 1.5, -0.125),
            edit("layers.0.mlp.output", 1, 0, 0.5, 0.25),
            edit("layers.1.residual.pre", 0, 1, 0.75, 0.125),
            edit("layers.1.attention_norm.scale", 1, 0, 1.25, 0.0),
            edit("layers.1.residual.mid", 0, 0, 1.25, -0.25),
            edit("layers.1.mlp.router_logits", 0, 1, -1.0, 0.0),
            edit("layers.1.mlp.expert_neurons", 1, 0, 1.5, 0.125),
            edit("layers.1.residual.post", 1, 0, 0.5, 0.125),
            edit("layers.2.attention.input", 0, 0, 0.75, 0.25),
            edit("layers.2.attention.output", 1, 0, -0.5, 0.125),
            edit("layers.2.mlp.input", 0, 1, 1.25, 0.25),
            edit("layers.2.mlp.router_weights", 0, 0, 0.5, 0.25),
            edit("layers.2.mlp.routed_output", 1, 0, -1.0, 0.125),
            edit("layers.3.attention.key_input", 1, 0, 0.5, 0.25, head=1),
            edit("layers.3.attention.value_input", 0, 1, -1.0, 0.25, head=2),
            edit("layers.3.mlp_norm.scale", 0, 0, 0.75, 0.0),
            edit("layers.3.mlp.expert_outputs", 0, 1, 1.5, 0.0625),
            edit("layers.3.mlp.shared_output", 1, 0, 0.5, 0.125),
            edit("final_norm_scale", 0, 0, 1.25, 0.0),
            edit("final_norm", 1, 0, 0.75, 0.125),
        ],
    },
    {"operation": "append", "tokens": [[29], [50]], "valid": [[True], [True]], "edits": []},
    {"operation": "truncate", "lengths": [4, 7]},
    {"operation": "append", "tokens": [[90], [36]], "valid": [[True], [True]], "edits": []},
    {"operation": "reorder", "rows": [1, 0]},
    {"operation": "append", "tokens": [[4], [58]], "valid": [[True], [True]], "edits": []},
)


def weight(index: int) -> float:
    """Returns coefficient ``index`` of a fingerprint, a number in (-1, 1) that is never zero.

    ``(2 ((7919 index + 13) mod 10007) - 10007) / 10007``; the Rust test has the same function.
    """

    return (2 * ((7919 * index + 13) % 10007) - 10007) / 10007


def fingerprint(tokens: Iterable[tuple[int, Sequence[float]]]) -> float:
    """Combines the numbers of one row in one call.

    ``tokens`` pairs the column of every token with its numbers. Number ``i`` of the token in
    column ``c`` has the coefficient ``weight(TOKEN_STRIDE c + i)``. The sum is exact up to one
    rounding.
    """

    terms = []
    for column, numbers in tokens:
        assert len(numbers) <= TOKEN_STRIDE, len(numbers)
        terms += [weight(TOKEN_STRIDE * column + i) * number for i, number in enumerate(numbers)]
    return math.fsum(terms)


def check_versions(installed: dict[str, str]) -> None:
    """Refuses to run against reference releases other than the pinned ones."""

    for package, pinned in PINNED_VERSIONS.items():
        version = installed.get(package)
        if version is None or version.split("+")[0] != pinned:
            raise SystemExit(f"{package} {version} is installed; the file is pinned to {pinned}")


def differences(committed: dict[str, Any], regenerated: dict[str, Any]) -> list[str]:
    """Lists what differs between two files, except for rounding in the fingerprints."""

    problems = [key for key in ("program", "generator") if committed.get(key) != regenerated[key]]
    if list(committed["cases"]) != list(regenerated["cases"]):
        return problems + ["cases"]
    for case, new in regenerated["cases"].items():
        old = committed["cases"][case]
        if old["points"] != new["points"] or len(old["calls"]) != len(new["calls"]):
            problems.append(f"{case}: points or calls")
            continue
        for call, (before, after) in enumerate(zip(old["calls"], new["calls"])):
            for point, left, right in zip(new["points"], before, after, strict=True):
                for row, (x, y) in enumerate(zip(left, right, strict=True)):
                    if abs(x - y) > CHECK_TOLERANCE * max(1.0, abs(x)):
                        problems.append(f"{case} call {call} {point} row {row}: {x} and {y}")
    return problems


class Recorder:
    """Shows the activations of one call, with the edits of the program applied to them."""

    def __init__(self, torch: Any) -> None:
        self.torch = torch
        #: Fingerprints ``[row 0, row 1]`` of the current call by point.
        self.shown: dict[str, list[float]] = {}
        #: Columns of the current call that hold a token.
        self.valid: list[list[bool]] = []
        #: Edits of the current call.
        self.edits: list[dict[str, Any]] = []

    def emit(self, point: str, x: Any, token_axis: int = 1, view: Any = None) -> Any:
        """Applies the edits of ``point`` to ``x``, records the result, and returns it.

        Without an edit the result is ``x`` itself, which a caller can test. ``token_axis`` is 2
        for an activation ``[batch, head, token, ..]``. ``view`` turns ``x`` into what the crate
        shows.
        """

        edits = [edit for edit in self.edits if edit["point"] == point]
        if edits:
            x = x.clone()
        for change in edits:
            row, column, head = change["row"], change["column"], change["head"]
            assert self.valid[row][column], "an edit of padding"
            heads = slice(None) if head is None else head
            place = (row, column) if token_axis == 1 else (row, heads, column)
            x[place] = x[place] * change["scale"] + change["shift"]
        assert point not in self.shown, point
        numbers = (x if view is None else view(x)).movedim(token_axis, 1).flatten(2)
        self.shown[point] = [
            fingerprint((column, numbers[row, column].tolist())
                        for column, exists in enumerate(cells) if exists)
            for row, cells in enumerate(self.valid)
        ]
        return x


def official_cache(before: Any) -> Any:
    """Returns the official cache, which passes new keys and values through ``before`` first."""

    from transformers import DynamicCache

    class Cache(DynamicCache):
        """Stores what ``before`` returns."""

        def update(self, key_states: Any, value_states: Any, layer_idx: int,
                   cache_kwargs: Any = None) -> Any:
            """Shows and edits the new keys and values, then calls the official method."""

            key_states, value_states = before(key_states, value_states, layer_idx)
            return super().update(key_states, value_states, layer_idx, cache_kwargs)

    return Cache()


class Instrument:
    """Reads and edits every activation of an official model that the crate's hooks show."""

    def __init__(self, module: Any, model: Any, recorder: Recorder) -> None:
        self.module, self.model, self.recorder = module, model, recorder
        self.torch, self.config = recorder.torch, model.config
        #: Columns of the official cache that still hold a token of each row, in order.
        self.alive: list[list[int]] = [[], []]
        self.is_v3 = model.config.model_type == "deepseek_v3"
        self.heads = model.config.num_attention_heads
        #: Input ``[batch, head, token, hidden]`` of the attention that runs now, one copy per
        #: head, and what its heads read for their queries, keys, and values.
        self.states: Any = None
        self.read: dict[str, Any] = {}
        #: Rotary tables of the call.
        self.tables: Any = None
        base = model.model
        base.embed_tokens.register_forward_hook(
            lambda m, a, y: recorder.emit("decoder.embedding", y))
        for index, layer in enumerate(base.layers):
            self.block(f"decoder.layers.{index}.", layer)
        self.norm(base.norm, "decoder.final_norm_scale", "decoder.final_norm")
        official = module.eager_attention_forward
        module.eager_attention_forward = lambda *a, **k: self.attention(official, *a, **k)

    def close(self, x: Any, y: Any) -> None:
        """Checks something that was computed here against a tensor of the official code."""

        limit = 1e-5 * max(1.0, y.abs().max().item())
        assert (x - y).abs().max().item() < limit, (x - y).abs().max().item()

    def norm(self, norm: Any, scale: str, output: str) -> None:
        """Shows the divisor and the result of an RMS norm."""

        def hook(m: Any, args: Any, y: Any) -> Any:
            x = args[0]
            divisor = self.torch.sqrt(x.pow(2).mean(-1, keepdim=True) + m.variance_epsilon)
            self.close(m.weight * (x / divisor), y)
            read = self.recorder.emit(scale, divisor)
            if read is not divisor:
                y = m.weight * (x / read)
            return self.recorder.emit(output, y)

        norm.register_forward_hook(hook)

    def block(self, name: str, layer: Any) -> None:
        """Shows the residual stream and the two branches of a block."""

        emit = self.recorder.emit

        def middle(m: Any, args: Any) -> None:
            """Edits the state in place, because the block adds the second branch to it."""

            args[0].copy_(emit(name + "residual.mid", args[0]))

        layer.register_forward_pre_hook(
            lambda m, a: (emit(name + "residual.pre", a[0]),) + a[1:])
        layer.register_forward_hook(lambda m, a, y: emit(name + "residual.post", y))
        self.norm(layer.input_layernorm, name + "attention_norm.scale", name + "attention.input")
        layer.post_attention_layernorm.register_forward_pre_hook(middle)
        self.norm(layer.post_attention_layernorm, name + "mlp_norm.scale", name + "mlp.input")
        self.latent_attention(name + "attention.", layer.self_attn)
        if hasattr(layer.mlp, "experts"):
            self.experts(name + "mlp.", layer.mlp)
        else:
            self.dense(name + "mlp.", layer.mlp)
        layer.mlp.register_forward_hook(lambda m, a, y: emit(name + "mlp.output", y))

    def dense(self, name: str, mlp: Any) -> None:
        """Shows the gate, its activation, the content, and the neurons of a dense network."""

        emit = self.recorder.emit
        mlp.gate_proj.register_forward_hook(lambda m, a, y: emit(name + "pre_activation", y))
        mlp.act_fn.register_forward_hook(lambda m, a, y: emit(name + "activation", y))
        mlp.up_proj.register_forward_hook(lambda m, a, y: emit(name + "content", y))
        mlp.down_proj.register_forward_pre_hook(lambda m, a: (emit(name + "neurons", a[0]),))

    def experts(self, name: str, mlp: Any) -> None:
        """Shows the router's scores and choices, and what each chosen expert computes."""

        torch, emit = self.torch, self.recorder.emit
        official = mlp.route_tokens_to_experts

        def columns(rows: Any) -> Any:
            """Gives ``[batch * token, ..]`` its two axes back."""

            return rows.view(len(self.recorder.valid), -1, *rows.shape[1:])

        def route(logits: Any) -> Any:
            """Shows the scores and the decision, the experts by falling score."""

            read = emit(name + "router_logits", columns(logits.view(-1, logits.shape[-1])))
            ids, weights = official(read.view(logits.shape))
            read = read.flatten(0, 1)
            if self.is_v3:
                ranking = read.sigmoid() + mlp.gate.e_score_correction_bias
                # Transformers scores the experts of pruned groups zero and DeepSeek minus
                # infinity. It makes no difference where every chosen score is positive.
                assert ranking.gather(1, ids).min() > 0
            else:
                ranking = read.softmax(-1)
            order = ranking.gather(1, ids).argsort(dim=-1, descending=True, stable=True)
            ids, weights = ids.gather(1, order), weights.gather(1, order)
            emit(name + "expert_ids", columns(ids).to(torch.float32))
            return ids, emit(name + "router_weights", columns(weights)).flatten(0, 1)

        mlp.route_tokens_to_experts = route

        def routed(m: Any, args: Any, y: Any) -> Any:
            """Shows the neurons, the weighted outputs, and the sum of the chosen experts."""

            hidden, ids, weights = args
            gate, up = m.gate_up_proj[ids].chunk(2, dim=2)
            x = hidden[:, None, None]
            neurons = m.act_fn(x @ gate.transpose(2, 3)) * (x @ up.transpose(2, 3))
            neurons = columns(neurons[:, :, 0])

            def write(neurons: Any) -> Any:
                """Returns what the expert of every slot adds, ``[batch, token, slot, hidden]``."""

                written = neurons.flatten(0, 1)[:, :, None] @ m.down_proj[ids].transpose(2, 3)
                return columns(written[:, :, 0] * weights[..., None])

            self.close(write(neurons).sum(2).view_as(y), y)
            read = emit(name + "expert_neurons", neurons)
            written = write(read)
            added = emit(name + "expert_outputs", written)
            if read is not neurons or added is not written:
                y = added.sum(2).view_as(y)
            return emit(name + "routed_output", columns(y.view(-1, y.shape[-1]))).view_as(y)

        mlp.experts.register_forward_hook(routed)
        mlp.shared_experts.register_forward_hook(
            lambda m, a, y: emit(name + "shared_output", y))

    def latent_attention(self, name: str, attention: Any) -> None:
        """Shows what the heads read, both latents, and what the heads write."""

        emit, heads = self.recorder.emit, self.heads

        def inputs(m: Any, args: Any, kwargs: Any) -> None:
            """Every head reads the same state, unless an edit gives one its own."""

            self.states = kwargs["hidden_states"][:, None].expand(-1, heads, -1, -1)
            self.tables = kwargs["position_embeddings"]
            self.read = {part: emit(name + part, self.states, token_axis=2)
                         for part in ("query_input", "key_input", "value_input")}

        def queries(m: Any, args: Any, y: Any) -> Any:
            """Adds what the edit of a head's input changes in its query."""

            read = self.read["query_input"]
            if read is self.states:
                return y
            change = self.queries(attention, read) - self.queries(attention, self.states)
            return y + change.transpose(1, 2).flatten(2)

        def output(m: Any, args: Any, y: Any) -> Any:
            """Splits the joint product of all heads."""

            contexts = args[0].view(*args[0].shape[:2], heads, -1).transpose(1, 2)
            matrices = m.weight.view(m.out_features, heads, -1).permute(1, 2, 0)
            written = contexts @ matrices
            self.close(written.sum(1), y)
            read = emit(name + "head_output", written, token_axis=2)
            if read is not written:
                y = y + (read - written).sum(1)
            return emit(name + "output", y)

        attention.register_forward_pre_hook(inputs, with_kwargs=True)
        if attention.q_lora_rank is None:
            attention.q_proj.register_forward_hook(queries)
        else:
            attention.q_a_layernorm.register_forward_hook(
                lambda m, a, y: emit(name + "query_latent", y))
            attention.q_b_proj.register_forward_hook(queries)
        attention.kv_a_layernorm.register_forward_hook(
            lambda m, a, y: emit(name + "kv_latent", y))
        attention.o_proj.register_forward_hook(output)

    def own(self, joint: Any) -> Any:
        """Takes the channels of head ``h`` from ``joint[:, h]``, a projection for all heads."""

        joint = joint.unflatten(-1, (self.heads, -1))
        return self.torch.stack([joint[:, head, :, head] for head in range(self.heads)], 1)

    def queries(self, attention: Any, states: Any) -> Any:
        """Returns the query that head ``h`` projects from ``states[:, h]``, not yet rotated.

        ``forward`` runs the official modules without the hooks above.
        """

        if attention.q_lora_rank is None:
            return self.own(attention.q_proj.forward(states))
        latent = attention.q_a_layernorm.forward(attention.q_a_proj.forward(states))
        return self.own(attention.q_b_proj.forward(latent))

    def keys_and_values(self, attention: Any, states: Any) -> tuple[Any, Any]:
        """Returns the rotated key and the value that head ``h`` projects from ``states[:, h]``."""

        config = self.config
        compressed = attention.kv_a_proj_with_mqa.forward(states)
        latent, rotary = compressed.split([config.kv_lora_rank, config.qk_rope_head_dim], -1)
        joint = attention.kv_b_proj.forward(attention.kv_a_layernorm.forward(latent))
        content, value = self.own(joint).split([config.qk_nope_head_dim, config.v_head_dim], -1)
        if self.is_v3:
            assert config.rope_interleave
            rotary = self.module.apply_rotary_pos_emb_interleave(rotary, rotary, *self.tables)[0]
        else:
            rotary = self.module.apply_rotary_emb(rotary, rotary, self.tables)[0]
        return self.torch.cat([content, rotary], -1), value

    def halves(self, x: Any, back: bool = False) -> Any:
        """Brings the rotary channels of V2 into the order of the crate, or back."""

        if self.is_v3:
            return x
        content, rotary = x.split([self.config.qk_nope_head_dim, self.config.qk_rope_head_dim], -1)
        if back:
            rotary = self.torch.stack(rotary.chunk(2, -1), -1).flatten(-2)
        else:
            rotary = self.torch.cat([rotary[..., 0::2], rotary[..., 1::2]], -1)
        return self.torch.cat([content, rotary], -1)

    def keys(self, key: Any, value: Any, index: int) -> tuple[Any, Any]:
        """Shows and edits the keys and values of the new tokens."""

        emit, name = self.recorder.emit, f"decoder.layers.{index}.attention."
        attention = self.model.model.layers[index].self_attn
        new = [key, value]
        for part, input_name in enumerate(("key_input", "value_input")):
            read = self.read[input_name]
            if read is not self.states:
                new[part] = (new[part] + self.keys_and_values(attention, read)[part]
                             - self.keys_and_values(attention, self.states)[part])
        key = emit(name + "key", self.halves(new[0]), token_axis=2)
        return self.halves(key, back=True), emit(name + "value", new[1], token_axis=2)

    def by_position(self, plane: Any) -> Any:
        """Numbers the keys of ``[batch, head, query, column]`` by their position in each row."""

        texts = self.torch.zeros(*plane.shape[:3], KEY_STRIDE, dtype=plane.dtype)
        for row, own in enumerate(self.alive):
            texts[row, ..., :len(own)] = plane[row][..., own]
        return texts

    def attention(self, official: Any, attention: Any, query: Any, key: Any, value: Any,
                  mask: Any, scaling: float, **kwargs: Any) -> Any:
        """Shows the queries, the scores, the probabilities, and the contexts of a layer."""

        torch, emit = self.torch, self.recorder.emit
        name = f"decoder.layers.{attention.layer_idx}.attention."

        def view(plane: Any) -> Any:
            """Shows the links that the mask leaves."""

            return self.by_position(plane.masked_fill(mask < 0, 0.0))

        query = self.halves(emit(name + "query", self.halves(query), token_axis=2), back=True)
        output, pattern = official(attention, query, key, value, mask, scaling=scaling, **kwargs)
        contexts = output.transpose(1, 2)
        scores = (query @ key.transpose(2, 3)) * scaling
        assert torch.equal((scores + mask).softmax(-1), pattern)
        read = emit(name + "scores", scores, token_axis=2, view=view)
        links = pattern if read is scores else (read + mask).softmax(-1)
        links = emit(name + "pattern", links, token_axis=2, view=view)
        if links is not pattern:
            contexts = links.masked_fill(mask < 0, 0.0) @ value
        contexts = emit(name + "head_context", contexts, token_axis=2)
        return contexts.transpose(1, 2).contiguous(), pattern


def run_case(case: str, torch: Any) -> dict[str, Any]:
    """Runs :data:`PROGRAM` on one checkpoint and returns the fingerprints of every call."""

    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.deepseek_v2 import modeling_deepseek_v2
    from transformers.models.deepseek_v3 import modeling_deepseek_v3

    folder = ROOT / "tests" / "fixtures" / "tiny_goldens" / case
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, config=config, local_files_only=True, dtype=torch.float32,
        attn_implementation="eager", experts_implementation="eager").eval()
    module = modeling_deepseek_v3 if config.model_type == "deepseek_v3" else modeling_deepseek_v2
    for layer in model.model.layers:
        if module is modeling_deepseek_v2 and hasattr(layer.mlp, "experts"):
            layer.mlp.num_experts = config.n_routed_experts  # 5.2 reads what it never sets
    original = module.eager_attention_forward
    recorder = Recorder(torch)
    instrument = Instrument(module, model, recorder)
    cache = official_cache(instrument.keys)
    # Which columns of the official cache still count, per row.
    exists: list[list[bool]] = [[], []]
    calls: list[dict[str, list[float]]] = []
    for step in PROGRAM:
        instrument.alive = [[c for c, alive in enumerate(row) if alive] for row in exists]
        if step["operation"] == "truncate":
            for row, own, length in zip(exists, instrument.alive, step["lengths"], strict=True):
                for column in own[length:]:
                    row[column] = False
            continue
        if step["operation"] == "reorder":
            cache.reorder_cache(torch.tensor(step["rows"]))
            exists = [list(exists[row]) for row in step["rows"]]
            continue
        positions = []
        for row, own, cells in zip(exists, instrument.alive, step["valid"], strict=True):
            positions.append([len(own) + sum(cells[:c]) if cell else 0
                              for c, cell in enumerate(cells)])
            row += cells
        instrument.alive = [[c for c, alive in enumerate(row) if alive] for row in exists]
        recorder.shown, recorder.valid, recorder.edits = {}, step["valid"], step["edits"]
        output = model(
            input_ids=torch.tensor(step["tokens"]), attention_mask=torch.tensor(exists).long(),
            position_ids=torch.tensor(positions), past_key_values=cache, use_cache=True)
        recorder.emit("logits", output.logits)
        absent = {change["point"] for change in step["edits"]} - recorder.shown.keys()
        assert not absent or config.q_lora_rank is None and all(
            point.endswith(".query_latent") for point in absent), absent
        calls.append(recorder.shown)
    module.eager_attention_forward = original
    points = list(calls[0])
    assert all(list(call) == points for call in calls)
    return {"points": points, "calls": [[call[point] for point in points] for call in calls]}


def render(result: dict[str, Any]) -> str:
    """Formats the file: one line per step and per call, floats with nine significant digits."""

    def compact(value: Any) -> str:
        return json.dumps(value, separators=(",", ":"))

    lines = ["{", f' "purpose": {json.dumps(result["purpose"])},',
             f' "generator": {json.dumps(result["generator"])},', ' "program": [']
    lines.append(",\n".join("  " + compact(step) for step in result["program"]))
    lines += [" ],", ' "cases": {']
    cases = []
    for case, content in result["cases"].items():
        calls = [[[float(f"{x:.9g}") for x in rows] for rows in call] for call in content["calls"]]
        cases.append(f'  "{case}": {{\n   "points": {compact(content["points"])},\n   "calls": [\n'
                     + ",\n".join("    " + compact(call) for call in calls) + "\n   ]\n  }")
    return "\n".join(lines) + "\n" + ",\n".join(cases) + "\n }\n}\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the file, or compares a new run with it."""

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--output", type=Path, default=OUTPUT, help="file to write or to check")
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    arguments = parser.parse_args(argv)

    import torch
    import transformers

    check_versions({"transformers": transformers.__version__, "torch": torch.__version__})
    transformers.utils.logging.disable_progress_bar()
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        cases = {case: run_case(case, torch) for case in CASES}
    result = {
        "purpose": "Fingerprints of the activations of the official DeepSeek code, see "
                   "scripts/generate_deepseek_activations.py.",
        "generator": dict(PINNED_VERSIONS),
        "program": list(PROGRAM),
        "cases": cases,
    }
    text = render(result)
    if not arguments.check:
        arguments.output.write_text(text, encoding="utf-8")
        print(f"wrote {arguments.output}: {len(text)} bytes")
        return 0
    committed = json.loads(arguments.output.read_text(encoding="utf-8"))
    problems = differences(committed, json.loads(text))
    for problem in problems:
        print(f"{arguments.output}: {problem}", file=sys.stderr)
    if not problems:
        count = sum(len(case["points"]) * len(case["calls"]) * 2 for case in cases.values())
        print(f"{arguments.output}: {count} fingerprints equal those of a new run")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
