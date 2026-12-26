#!/usr/bin/env python3
"""Record the activations of tiny Transformers models in cached passes, with and without edits.

The crate checks hooks in cached passes against its own complete passes. That cannot show that a
point holds what its name says, or that an edit does to a model what it does in the official code:
both sides would share the mistake. This script records the same activations in Transformers, and
``tests/expert_activations.rs`` compares them.

Each model has three layers of width 8. Forward hooks of PyTorch read and replace what modules
return. Values that no module returns (queries, keys, scores, and what happens inside experts)
come from wrappers around the functions that compute them; the functions themselves are the
official ones. A text of two rows, one of them left-padded, goes through a ``DynamicCache`` in four
passes. It is longer than the sliding windows.

One run has no edit. Every other run has one, and together they edit every kind of point that can
be edited. The official code has no variable for some of them, such as the output of one head. An
edit then adds to the next variable what it changes: each of these values enters the model through
a sum or a product, so the result is that of a model which computes the value itself.

Nothing large is stored. Weights are a formula of their checkpoint names (:func:`formula`), which
the Rust test evaluates as well, and each activation is reduced to one number
(:func:`digest`). Every run is repeated as one complete pass, which must give the same digests.

Usage::

    python3 -I scripts/generate_expert_activations.py --output tests/fixtures/expert_activations.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

# Keep the reference local before importing ML packages.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

#: Token IDs of both rows; zeros in front of the second row are padding.
TOKENS = [[3, 1, 4, 1, 5, 9, 2], [0, 0, 6, 5, 3, 8, 7]]
#: One for tokens, zero for padding.
VALID = [[1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]]
#: First and last column of each cached pass, the last one excluded.
PASSES = [(0, 4), (4, 5), (5, 6), (6, 7)]
#: Layers of every model.
LAYERS = 3
#: Endings of the points whose last axis holds attention keys.
LINKS = (".pattern", ".scores")
#: Endings of the points that hooks can read but not edit.
READ_ONLY = (".expert_ids", ".sink_probability")
#: Largest accepted gap between the digests of cached and complete runs, per unit of magnitude.
AGREEMENT = 2e-6
#: Smallest number that rounding cannot explain. Edits move logits further than this, and the scores
#: of the last chosen and the first rejected expert differ by more.
CLEAR = 1e-3

#: Settings that the models share.
COMMON: dict[str, Any] = {
    "vocab_size": 16,
    "hidden_size": 8,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "num_experts_per_tok": 2,
    "sliding_window": 3,
}

#: Model type -> settings of its own.
MODELS: dict[str, dict[str, Any]] = {
    # Experts around a dense layer; every layer sees three tokens.
    "qwen3_moe": {
        "intermediate_size": 12,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "use_sliding_window": True,
        "max_window_layers": 1,
        "decoder_sparse_step": 1,
        "moe_intermediate_size": 6,
        "num_experts": 4,
        "norm_topk_prob": True,
        "mlp_only_layers": [1],
    },
    # Sinks, YaRN beyond the original context, and one layer that sees everything.
    "gpt_oss": {
        "intermediate_size": 6,
        "num_local_experts": 4,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 150000.0,
            "factor": 4.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "truncate": False,
            "original_max_position_embeddings": 4,
        },
    },
}

#: Run -> its edit: point, columns, one entry ``[axis, index]`` of the point or all, and change.
#:
#: Most of them span two passes. Edited keys and values reach later tokens only through the cache.
#: :func:`runs_of` adds an edit for every other kind of point.
EDITS: dict[str, dict[str, Any] | None] = {
    "plain": None,
    "residual": {"point": "decoder.layers.0.residual.post", "columns": [2, 5], "entry": None, "change": "bend"},
    "key": {"point": "decoder.layers.1.attention.key", "columns": [3, 5], "entry": None, "change": "bend"},
    "value": {"point": "decoder.layers.0.attention.value", "columns": [3, 5], "entry": None, "change": "bend"},
    # Nobody attends to the token in column 2.
    "link": {"point": "decoder.layers.1.attention.pattern", "columns": [2, 7], "entry": [3, 2], "change": "zero"},
    "head": {"point": "decoder.layers.1.attention.head_context", "columns": [0, 7], "entry": [1, 1], "change": "zero"},
    # Expert 1 is never chosen.
    "router": {"point": "decoder.layers.0.mlp.router_logits", "columns": [3, 6], "entry": [2, 1], "change": "lower"},
    "neuron": {"point": "decoder.layers.2.mlp.expert_neurons", "columns": [2, 7], "entry": [3, 4], "change": "zero"},
}

#: Changes that an edit can make.
CHANGES: dict[str, Callable[[Any], Any]] = {
    # Not a scaling, which a following normalization would undo.
    "bend": lambda x: x * 0.5 + x * x * 0.25,
    "zero": lambda x: x * 0,
    "lower": lambda x: x - 4,
}


def kind(point: str) -> str:
    """Return the name of a point without the number of its layer."""

    return ".".join(part for part in point.split(".") if not part.isdigit())


def runs_of(points: list[str]) -> dict[str, dict[str, Any] | None]:
    """Return the runs of a model that has these points: :data:`EDITS`, and one for every other kind.

    The points of the added runs are spread over the layers.
    """

    kinds: dict[str, list[str]] = {}
    for point in points:
        if point != "logits" and not point.endswith(READ_ONLY):
            kinds.setdefault(kind(point), []).append(point)
    covered = {kind(edit["point"]) for edit in EDITS.values() if edit}
    runs = dict(EDITS)
    for index, (name, members) in enumerate(kinds.items()):
        if name not in covered:
            point = members[index % len(members)]
            runs[name] = {"point": point, "columns": [3, 5], "entry": None, "change": "bend"}
    return runs


def file_sha256(path: Path) -> str:
    """Return the hexadecimal SHA-256 of a file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def formula(name: str, count: int) -> list[float]:
    """Return the elements of checkpoint tensor ``name`` in row-major order, in F64.

    With ``s`` the sum of the name's bytes, element ``k`` derives from ``r = sin(0.7 (k + 1) + 0.5 s)``.
    It is ``1 + 0.1 r`` in the weights of norms and ``0.5 r`` elsewhere. With these constants, every
    sparse layer uses all of its experts.
    """

    seed = sum(name.encode())
    waves = [math.sin(0.7 * (k + 1) + 0.5 * seed) for k in range(count)]
    return [1 + 0.1 * wave if name.endswith("norm.weight") else 0.5 * wave for wave in waves]


def digest(value: Any) -> tuple[float, float]:
    """Return ``sum_k x_k sin(0.37 (k + 1))`` over all entries in row-major order, and ``sum_k |x_k|``."""

    import torch

    flat = value.double().reshape(-1)
    places = torch.arange(1, flat.numel() + 1, dtype=torch.float64)
    return float((flat * torch.sin(0.37 * places)).sum()), float(flat.abs().sum())


def released(name: str, shape: tuple[int, ...], experts: int) -> list[tuple[str, tuple[int, ...]]]:
    """Return the released checkpoint tensors that make up parameter ``name``.

    Transformers fuses the experts of Qwen3-MoE: ``gate_up_proj[e]`` stacks two matrices that
    checkpoints store apart. Every other parameter has the same name and shape in a checkpoint.
    """

    prefix, _, matrix = name.rpartition(".")
    if experts == 0 or not prefix.endswith(".experts"):
        return [(name, shape)]
    parts = {"gate_up_proj": ["gate_proj", "up_proj"], "down_proj": ["down_proj"]}[matrix]
    rows = shape[1] // len(parts)
    return [(f"{prefix}.{e}.{part}.weight", (rows, shape[2])) for e in range(experts) for part in parts]


def build(name: str) -> tuple[Any, dict[str, list[int]]]:
    """Build a model with the weights of :func:`formula`, and list its checkpoint tensors."""

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(name, **COMMON, **MODELS[name])
    config._attn_implementation = config._experts_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config).eval()
    tensors = {}
    for parameter_name, parameter in model.named_parameters():
        parts = released(parameter_name, tuple(parameter.shape), getattr(config, "num_experts", 0))
        values = []
        for part, shape in parts:
            tensors[part] = list(shape)
            values += formula(part, math.prod(shape))
        parameter.copy_(torch.tensor(values, dtype=torch.float64).float().reshape(parameter.shape))
    return model, tensors


class Recorder:
    """Records a run by the names of the crate's points, and makes its edit.

    Every activation has the axes of its point, rows first.
    """

    def __init__(self, model: Any, edit: dict[str, Any] | None) -> None:
        """Hook into every module of ``model``."""

        self.model = model
        self.edit = edit
        #: First and last column of the current pass.
        self.columns = (0, 0)
        #: Point -> token axis, and columns and values of each pass.
        self.seen: dict[str, tuple[int, list[tuple[tuple[int, int], Any]]]] = {}
        self.undo: list[Callable[[], None]] = []
        self.follow_model()

    def edited(self, point: str, value: Any, axis: int = 1) -> Any:
        """Return ``value``, whose tokens lie along ``axis``, after the edit if this is its point."""

        edit = self.edit
        if edit is None or edit["point"] != point:
            return value
        start = max(edit["columns"][0], self.columns[0]) - self.columns[0]
        end = min(edit["columns"][1], self.columns[1]) - self.columns[0]
        if start >= end:
            return value
        value = value.clone()
        part = value.narrow(axis, start, end - start)
        if edit["entry"] is not None:
            along, index = edit["entry"]
            # Keys count columns of the text; a sliding cache holds the latest ones only.
            if along == 3 and point.endswith(LINKS):
                index -= self.columns[1] - value.shape[3]
            part = part.narrow(along, index, 1) if index >= 0 else part[:0]
        part.copy_(CHANGES[edit["change"]](part.clone()))
        return value

    def record(self, point: str, value: Any, axis: int = 1) -> None:
        """Record what ``point`` holds in this pass."""

        self.seen.setdefault(point, (axis, []))[1].append((self.columns, value.clone()))

    def keep(self, point: str, value: Any, axis: int = 1) -> Any:
        """Edit and record ``value``, and return what the model continues with.

        That is the same object if the run has no edit here.
        """

        value = self.edited(point, value, axis)
        self.record(point, value, axis)
        return value

    def after(self, module: Any, change: Callable[[Any, Any], Any]) -> None:
        """Replace what ``module`` returns by ``change(input, output)``.

        The input is ``None`` for modules that receive everything by keyword.
        """

        handle = module.register_forward_hook(
            lambda _, inputs, output: change(inputs[0] if inputs else None, output)
        )
        self.undo.append(handle.remove)

    def before(self, module: Any, change: Callable[[Any], Any]) -> None:
        """Replace the first input of ``module`` by ``change(input)``."""

        handle = module.register_forward_pre_hook(lambda _, inputs: (change(inputs[0]), *inputs[1:]))
        self.undo.append(handle.remove)

    def replace(self, owner: Any, name: str, value: Any) -> None:
        """Replace an attribute until :meth:`remove`."""

        original = getattr(owner, name)
        own = name in vars(owner)
        setattr(owner, name, value)
        self.undo.append(lambda: setattr(owner, name, original) if own else delattr(owner, name))

    def remove(self) -> None:
        """Remove every hook and wrapper."""

        for undo in reversed(self.undo):
            undo()

    def follow_model(self) -> None:
        """Record what the decoder computes outside its attentions and networks."""

        decoder = self.model.model

        def divide(point: str, norm: Any, value: Any, output: Any) -> Any:
            """Record the divisor of an RMS norm, and return the ``output`` for the edited one."""

            divisor = (value.double().pow(2).mean(-1, keepdim=True) + norm.variance_epsilon).sqrt().float()
            edited = self.keep(point, divisor)
            return output if edited is divisor else output * divisor / edited

        self.after(decoder.embed_tokens, lambda _, output: self.keep("decoder.embedding", output))
        for index, block in enumerate(decoder.layers):
            at = f"decoder.layers.{index}"
            attention_norm, mlp_norm = block.input_layernorm, block.post_attention_layernorm

            def before_attention(value: Any, output: Any, at: str = at, norm: Any = attention_norm) -> Any:
                output = divide(f"{at}.attention_norm.scale", norm, value, output)
                return self.keep(f"{at}.attention.input", output)

            def before_mlp(value: Any, output: Any, at: str = at, norm: Any = mlp_norm) -> Any:
                output = divide(f"{at}.mlp_norm.scale", norm, value, output)
                return self.keep(f"{at}.mlp.input", output)

            self.before(block, lambda value, at=at: self.keep(f"{at}.residual.pre", value))
            self.after(attention_norm, before_attention)
            self.follow_attention(at, block.self_attn)
            # In place, because the block also adds the output of its network to this tensor.
            self.before(mlp_norm, lambda value, at=at: value.copy_(self.keep(f"{at}.residual.mid", value)))
            self.after(mlp_norm, before_mlp)
            if hasattr(block.mlp, "experts"):
                self.follow_experts(f"{at}.mlp", block.mlp)
            else:
                self.follow_network(f"{at}.mlp", block.mlp)
            self.after(block, lambda _, output, at=at: self.keep(f"{at}.residual.post", output))

        def last(value: Any, output: Any) -> Any:
            output = divide("decoder.final_norm_scale", decoder.norm, value, output)
            return self.keep("decoder.final_norm", output)

        self.after(decoder.norm, last)
        self.follow_attention_functions()

    def follow_attention(self, at: str, attention: Any) -> None:
        """Record the inputs, values, and outputs of the heads of one attention."""

        import torch

        config = self.model.config
        heads, shared = config.num_attention_heads, config.num_key_value_heads

        def split(value: Any, count: int) -> Any:
            return value.reshape(*value.shape[:2], count, -1).transpose(1, 2)

        def join(value: Any) -> Any:
            return value.transpose(1, 2).flatten(2)

        def follow_input(role: str, count: int, projection: Any) -> None:
            """Every head reads the same input, and has its own rows of the matrix."""

            matrices = projection.weight.reshape(count, -1, projection.in_features).mT

            def change(value: Any, output: Any) -> Any:
                whole = value[:, None].expand(-1, count, -1, -1)
                edited = self.keep(f"{at}.attention.{role}_input", whole, 2)
                return output if edited is whole else output + join((edited - whole) @ matrices)

            self.after(projection, change)

        def write(value: Any, output: Any) -> Any:
            """Every head has its own columns of the output matrix."""

            matrices = attention.o_proj.weight.chunk(heads, 1)
            context = split(value, heads)
            parts = torch.stack([context[:, head] @ matrix.T for head, matrix in enumerate(matrices)], 1)
            edited = self.keep(f"{at}.attention.head_output", parts, 2)
            return output if edited is parts else output + (edited - parts).sum(1)

        def finish(_: Any, output: Any) -> Any:
            value, pattern = output
            return self.keep(f"{at}.attention.output", value), pattern

        follow_input("query", heads, attention.q_proj)
        follow_input("key", shared, attention.k_proj)
        follow_input("value", shared, attention.v_proj)
        self.after(attention.v_proj, lambda _, output: join(self.keep(f"{at}.attention.value", split(output, shared), 2)))
        self.before(attention.o_proj, lambda value: join(self.keep(f"{at}.attention.head_context", split(value, heads), 2)))
        self.after(attention.o_proj, write)
        self.after(attention, finish)

    def follow_attention_functions(self) -> None:
        """Record queries and keys after their rotation, the scores, and the pattern."""

        import sys

        from torch.nn import functional

        module = sys.modules[type(self.model).__module__]
        rotate, attend = module.apply_rotary_pos_emb, module.eager_attention_forward
        layers = [f"decoder.layers.{index}.attention" for index in range(LAYERS)]
        rotated = [0]

        def rotation(query: Any, key: Any, *arguments: Any, **options: Any) -> Any:
            """The attentions rotate one after the other, once in each pass."""

            at = layers[rotated[0] % LAYERS]
            rotated[0] += 1
            query, key = rotate(query, key, *arguments, **options)
            return self.keep(f"{at}.query", query, 2), self.keep(f"{at}.key", key, 2)

        def attention(owner: Any, query: Any, key: Any, value: Any, mask: Any, scaling: float, **options: Any) -> Any:
            """The pattern passes through a dropout, which does nothing outside training.

            The sink gets what the pattern leaves, also what an edit takes from it.
            """

            at = layers[owner.layer_idx]
            shared = module.repeat_kv(key, owner.num_key_value_groups)
            scores = query @ shared.transpose(2, 3) * scaling
            edited = self.keep(f"{at}.scores", scores, 2)
            if edited is not scores:
                # The function adds its mask to the scores.
                mask = edited - scores + (0 if mask is None else mask)
            dropout = functional.dropout

            def links(pattern: Any, **_: Any) -> Any:
                pattern = self.keep(f"{at}.pattern", pattern, 2)
                if hasattr(owner, "sinks"):
                    self.record(f"{at}.sink_probability", 1 - pattern.sum(-1), 2)
                return pattern

            functional.dropout = links
            try:
                return attend(owner, query, key, value, mask, scaling=scaling, **options)
            finally:
                functional.dropout = dropout

        self.replace(module, "apply_rotary_pos_emb", rotation)
        self.replace(module, "eager_attention_forward", attention)

    def follow_network(self, at: str, network: Any) -> None:
        """Record the parts of a dense gated network."""

        self.after(network.gate_proj, lambda _, output: self.keep(f"{at}.pre_activation", output))
        self.after(network.act_fn, lambda _, output: self.keep(f"{at}.activation", output))
        self.after(network.up_proj, lambda _, output: self.keep(f"{at}.content", output))
        self.before(network.down_proj, lambda value: self.keep(f"{at}.neurons", value))
        self.after(network, lambda _, output: self.keep(f"{at}.output", output))

    def follow_experts(self, at: str, network: Any) -> None:
        """Record the routing of a sparse network and what its experts compute."""

        import torch
        from torch.nn import functional

        router = getattr(network, "gate", None) or network.router
        experts = network.experts
        rows = len(TOKENS)

        def by_token(value: Any) -> Any:
            """``[row * token, ...]`` as ``[row, token, ...]``."""

            return value.reshape(rows, -1, *value.shape[1:])

        route = router.forward

        def routing(hidden: Any) -> Any:
            """The router multiplies once and chooses from the product, which an edit may change."""

            linear = functional.linear

            def product(*arguments: Any) -> Any:
                return self.keep(f"{at}.router_logits", by_token(linear(*arguments))).flatten(0, 1)

            functional.linear = product
            try:
                logits, weights, chosen = route(hidden)
            finally:
                functional.linear = linear
            self.keep(f"{at}.expert_ids", by_token(chosen).float())
            return logits, self.keep(f"{at}.router_weights", by_token(weights)).flatten(0, 1), chosen

        evaluate = experts.forward

        def evaluation(hidden: Any, chosen: Any, weights: Any) -> Any:
            """The experts run one after the other, each on all of its tokens at once.

            The tokens of an expert are listed slot by slot, as in the official loop.
            """

            count = experts.num_experts
            places = [torch.where((chosen == expert).T) for expert in range(count)]
            busy = [expert for expert in range(count) if len(places[expert][0])]
            # GPT-OSS transposes its matrices and has a method for the gate; Qwen3-MoE does neither.
            transposed = self.model.config.model_type == "gpt_oss"
            width = experts.down_proj.shape[1 if transposed else 2]
            neurons = torch.zeros(*chosen.shape, width)
            outputs = torch.zeros(*chosen.shape, hidden.shape[1])

            def activity(value: Any, call: int) -> Any:
                """Put the neurons of one expert in their places, and edit them there."""

                slot, token = places[busy[call]]
                whole = torch.zeros_like(neurons)
                whole[token, slot] = value
                whole = self.edited(f"{at}.expert_neurons", by_token(whole)).flatten(0, 1)
                neurons[token, slot] = whole[token, slot]
                return whole[token, slot]

            def contribution(value: Any, call: int) -> None:
                """Record what one expert adds to its tokens."""

                slot, token = places[busy[call]]
                outputs[token, slot] = value * weights[token, slot, None]

            calls = [0]
            if transposed:
                gate = experts._apply_gate

                def gated(value: Any) -> Any:
                    call = calls[0]
                    calls[0] += 1
                    value = activity(gate(value), call)
                    expert = busy[call]
                    contribution(value @ experts.down_proj[expert] + experts.down_proj_bias[expert], call)
                    return value

                experts._apply_gate = gated
                try:
                    result = evaluate(hidden, chosen, weights)
                finally:
                    del experts._apply_gate
            else:
                linear = functional.linear

                def product(value: Any, matrix: Any) -> Any:
                    """Each expert multiplies twice: into gate and content, and out of the neurons."""

                    call, second = divmod(calls[0], 2)
                    calls[0] += 1
                    if not second:
                        return linear(value, matrix)
                    value = linear(activity(value, call), matrix)
                    contribution(value, call)
                    return value

                functional.linear = product
                try:
                    result = evaluate(hidden, chosen, weights)
                finally:
                    functional.linear = linear
            self.record(f"{at}.expert_neurons", by_token(neurons))
            whole = by_token(outputs)
            edited = self.keep(f"{at}.expert_outputs", whole)
            return result if edited is whole else result + (edited - whole).sum(2).flatten(0, 1)

        def output(_: Any, result: Any) -> Any:
            if isinstance(result, tuple):
                return self.keep(f"{at}.output", result[0]), *result[1:]
            return self.keep(f"{at}.output", result)

        self.replace(router, "forward", routing)
        self.replace(experts, "forward", evaluation)
        self.after(network, output)

    def joined(self) -> dict[str, Any]:
        """Join the passes of every point, with zeros at padding and at links that nothing uses."""

        import torch

        rows, columns = len(TOKENS), len(TOKENS[0])
        result = {}
        for point, (axis, passes) in self.seen.items():
            parts = []
            for (start, end), value in passes:
                assert value.shape[axis] == end - start, point
                if point.endswith(LINKS):
                    # A sliding cache holds the latest keys only.
                    keys = value.shape[-1]
                    whole = torch.zeros(*value.shape[:-1], columns)
                    whole[..., end - keys : end] = value
                    value = whole
                parts.append(value)
            whole = torch.cat(parts, axis)
            shape = [1] * whole.dim()
            shape[0], shape[axis] = rows, columns
            result[point] = whole * torch.tensor(VALID).reshape(shape)
        for point in result:
            if point.endswith(".scores"):
                result[point] = result[point] * (result[point.replace(".scores", ".pattern")] > 0)
        return result


def run(model: Any, edit: dict[str, Any] | None, passes: list[tuple[int, int]]) -> dict[str, Any]:
    """Run the text in ``passes`` and return every activation, and the logits."""

    import torch
    from transformers import DynamicCache

    tokens, valid = torch.tensor(TOKENS), torch.tensor(VALID)
    positions = (valid.cumsum(-1) - 1).clamp(min=0)
    cache = DynamicCache(config=model.config)
    recorder = Recorder(model, edit)
    logits = []
    try:
        for start, end in passes:
            recorder.columns = (start, end)
            output = model(
                input_ids=tokens[:, start:end], attention_mask=valid[:, :end],
                position_ids=positions[:, start:end], past_key_values=cache, use_cache=True,
            )
            logits.append(output.logits)
    finally:
        recorder.remove()
    return recorder.joined() | {"logits": torch.cat(logits, 1) * valid[..., None]}


def check(values: dict[str, Any], plain: dict[str, Any], edit: dict[str, Any] | None) -> None:
    """Assert that a run is worth comparing.

    Something happens at every point, the parts of every sum add up, no choice of experts is close
    to a tie, and an edit moves the logits of its first token and of tokens in later passes.
    """

    import torch

    def add_up(total: str, *parts: Any) -> None:
        """An edit of the total is the only thing that may come between it and its parts."""

        if edit is None or edit["point"] != total:
            gap = (sum(parts) - values[total]).abs().max()
            assert gap < 1e-6, f"the parts of {total} miss {gap}"

    valid = torch.tensor(VALID).bool()
    for index in range(LAYERS):
        at = f"decoder.layers.{index}"
        add_up(f"{at}.residual.mid", values[f"{at}.residual.pre"], values[f"{at}.attention.output"])
        add_up(f"{at}.residual.post", values[f"{at}.residual.mid"], values[f"{at}.mlp.output"])
    for point, value in values.items():
        assert value.abs().max() > CLEAR, f"{point} is zero"
        if point.endswith(".router_logits"):
            network = point.removesuffix(".router_logits")
            add_up(f"{network}.output", values[f"{network}.expert_outputs"].sum(2))
            scores = value[valid].sort(-1, descending=True).values
            assert (scores[:, 1] - scores[:, 2]).min() > CLEAR, f"{point} has a close race"
    if edit is not None:
        moved = (values["logits"] - plain["logits"]).abs().amax((0, 2))
        first = edit["columns"][0]
        assert first == 0 or moved[:first].max() < 1e-6, f"an edit of column {first} moves {moved}"
        assert min(moved[first], moved[PASSES[0][1]:].max()) > CLEAR, f"{edit} moves only {moved}"


def record(name: str) -> dict[str, Any]:
    """Record all runs of one model."""

    model, tensors = build(name)
    plain = run(model, None, PASSES)
    points, runs = list(plain), []
    for run_name, edit in runs_of(points).items():
        cached, complete = run(model, edit, PASSES), run(model, edit, [(0, len(TOKENS[0]))])
        assert points == list(cached) == list(complete)
        check(cached, plain, edit)
        for point in points:
            (value, magnitude), (other, _) = digest(cached[point]), digest(complete[point])
            assert abs(value - other) <= AGREEMENT * max(1, magnitude), (name, run_name, point, value, other)
        digests = [round(digest(cached[point])[0], 7) for point in points]
        runs.append({"name": run_name, "edit": edit, "digests": digests})
    config = json.loads(model.config.to_json_string(use_diff=False))
    return {"name": name, "config": config, "tensors": tensors, "points": points, "runs": runs}


def main() -> None:
    """Write the fixture."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write")
    arguments = parser.parse_args()

    import torch
    import transformers

    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    fixture = {
        "schema": 1,
        "generator": {"script": Path(__file__).name, "sha256": file_sha256(Path(__file__))},
        "versions": {"torch": torch.__version__.split("+")[0], "transformers": transformers.__version__},
        "tokens": TOKENS,
        "valid": VALID,
        "passes": PASSES,
        "models": [record(name) for name in MODELS],
    }
    lines = ",\n".join(json.dumps(model, separators=(",", ":")) for model in fixture.pop("models"))
    head = json.dumps(fixture)[:-1]
    arguments.output.write_text(f'{head}, "models": [\n{lines}\n]}}\n', encoding="utf-8")


if __name__ == "__main__":
    main()
