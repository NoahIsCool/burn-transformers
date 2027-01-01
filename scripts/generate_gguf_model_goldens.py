#!/usr/bin/env python3
"""Convert tiny models of every importable architecture with llama.cpp's converter.

The import rules in ``src/checkpoint/gguf/architecture`` undo what llama.cpp's
``conversion`` package does to a Hugging Face checkpoint. Each file in
``tests/fixtures/gguf_models`` is one round trip for them: the configuration of
a tiny random model, the GGUF files that the official converter writes for it,
and what the import must recover, namely the SHA-256 of every original tensor.
``tests/gguf_models.rs`` also compares the logits of the imported model with
those of the original one and, where Transformers implements the architecture,
with the logits stored here.

The converter drops some settings of the original without a word, because
llama.cpp takes one value for granted. A case names them together with a change
of the configuration that the files do not show. The import has to assume these
settings and to say so. ``--sweep`` finds them: it changes every setting of the
original configurations and reports those that leave the files as they are and
that no case names.

Weights are multiples of 1/32 below two, so storing them as F16 loses nothing
and the files compress well. The exception are logarithms that the converter
exponentiates; these tensors are listed with their values because the round trip
rounds them.

Only the converter's tokenizer hook is replaced: it needs the tokenizer files
of a known model, while these models have a toy vocabulary of 48 tokens.

The tool needs torch, Transformers 5.2.0, and a local llama.cpp checkout at the
pinned commit; it downloads nothing::

    python3 scripts/generate_gguf_model_goldens.py --llama-cpp ~/llama.cpp \\
        --output tests/fixtures/gguf_models [--case NAME ...] [--check | --sweep]

``--check`` compares with the existing files instead of writing them, and
``--sweep`` neither reads nor writes them.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Keep the run local before importing the packages that could use a network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

#: llama.cpp commit whose converter writes the files.
LLAMA_CPP_COMMIT = "f863e4313525bee97d44bd79749cb347f129d511"

#: Parts of the checkout that take part in a conversion.
CONVERTER_PATHS = ("conversion", "gguf-py/gguf")

#: Transformers release that computes the reference logits.
TRANSFORMERS_VERSION = "5.2.0"

#: Tokens of the toy vocabulary: three special ones, characters, and merges.
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>")
CHARACTERS = "abcdefghijklmnopqrstuvwxyz0123456789.,\u0120\u010a"
MERGES = ("t h", "th e", "\u0120 the", "i n", "\u0120 a")
TOKENS = (*SPECIAL_TOKENS, *CHARACTERS, *(merge.replace(" ", "") for merge in MERGES))

#: Input of the reference logits: longer than every sliding window.
TOKEN_IDS = (1, 22, 10, 7, 39, 41, 5, 30, 17, 44, 3, 12)

#: Weights are multiples of the inverse of this number.
WEIGHT_STEPS = 32

#: Epsilon of DeepSeek's norms of latent queries and keys. Its code fixes this
#: value whatever the configuration says. DeepSeek-V2 and V3 state the same one
#: for the other norms, and so do these cases; Moonlight states 1e-5.
LATENT_NORM_EPSILON = 1e-6

#: Settings that the tiny models share unless a case overrides them.
COMMON: dict[str, Any] = {
    "vocab_size": len(TOKENS),
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "max_position_embeddings": 512,
    "rms_norm_eps": 0.003,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "tie_word_embeddings": False,
}

#: Settings that never change what a converted model computes. They concern
#: training or the file, or name tokens, which the toy vocabulary replaces.
WITHOUT_EFFECT = frozenset(
    {
        "attention_dropout",
        "bos_token_id",
        "dtype",
        "eos_token_id",
        "initializer_range",
        "output_router_logits",
        "pad_token_id",
        "pretraining_tp",
        "router_aux_loss_coef",
        "transformers_version",
        "use_cache",
    }
)

#: Settings that the names and the shapes of the stored tensors show.
SHOWN_BY_TENSORS = frozenset({"attention_bias", "mlp_bias", "tie_word_embeddings", "vocab_size"})

#: Other values for settings that only have certain ones.
CHOICES: dict[str, tuple[Any, ...]] = {
    "architectures": (),
    "hidden_act": ("gelu", "relu"),
    "hidden_activation": ("gelu", "relu"),
    "mlp_hidden_act": ("silu",),
    "model_type": (),
    "rope_type": ("dynamic", "llama3"),
    "scoring_func": ("softmax", "sigmoid"),
    "topk_method": ("greedy", "group_limited_greedy", "noaux_tc"),
}

#: Settings of YaRN that Transformers reads although it writes none of them.
YARN_SETTINGS = {
    "attention_factor": 0.5,
    "beta_fast": 16.0,
    "beta_slow": 2.0,
    "mscale": 0.5,
    "mscale_all_dim": 0.5,
    "truncate": True,
}

#: A scaling of the rotary embedding that the converter writes for no model.
DYNAMIC_SCALING = {"rope_type": "dynamic", "factor": 2.0}

#: One that it only writes for models of Llama's kind.
LLAMA_3_SCALING = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 16,
}

#: Changes that limit the attention of all layers to a sliding window.
SLIDING_TWO_LAYERS, SLIDING_THREE_LAYERS = (
    {
        "use_sliding_window": True,
        "sliding_window": 4,
        "max_window_layers": 0,
        "layer_types": ["sliding_attention"] * layers,
    }
    for layers in (2, 3)
)

#: A Mistral model, which has the tensors of a Llama model and may have a window.
SLIDING_MISTRAL = {
    "architectures": ["MistralForCausalLM"],
    "model_type": "mistral",
    "sliding_window": 4,
}


@dataclass(frozen=True)
class Case:
    """One tiny model and the options of its conversion."""

    #: What the case shows.
    purpose: str
    #: Differences of its configuration from ``COMMON``.
    config: dict[str, Any]
    #: Transformers model type, or ``None`` if the layout below is used.
    model_type: str | None = None
    #: Layout of the original checkpoint if Transformers does not create it.
    layout: str | None = None
    #: Constructor options of the converter.
    options: dict[str, Any] = field(default_factory=dict)
    #: Settings that the converter drops although the original depends on them,
    #: each with a change of the configuration that leaves the files as they are.
    unstored: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Further dropped settings: tensors, one of the above, or a stored setting
    #: decide what they mean.
    implied: tuple[str, ...] = ()


CASES: dict[str, Case] = {
    "llama3": Case(
        "Reordered queries and keys; frequency factors of Llama 3's rotary embedding.",
        {
            "rope_parameters": {
                "rope_type": "llama3",
                "rope_theta": 500000.0,
                "factor": 32.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
        },
        "llama",
        unstored={"hidden_act": {"hidden_act": "gelu"}, "sliding_window": SLIDING_MISTRAL},
    ),
    "llama-fused": Case(
        "Biases, tied embeddings, linear RoPE scaling, and joined projections.",
        {
            "attention_bias": True,
            "mlp_bias": True,
            "tie_word_embeddings": True,
            "rope_parameters": {"rope_type": "linear", "rope_theta": 5000.0, "factor": 4.0},
        },
        "llama",
        options={"fuse_qkv": True},
        unstored={"hidden_act": {"hidden_act": "gelu"}, "sliding_window": SLIDING_MISTRAL},
    ),
    "mistral-split": Case(
        "Mistral under the architecture name of Llama, in two files.",
        {
            "sliding_window": None,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        },
        "mistral",
        options={"split_max_tensors": 12},
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "rope_parameters.rope_type": {"rope_parameters": DYNAMIC_SCALING},
            "sliding_window": {"sliding_window": 4},
        },
    ),
    "qwen2": Case(
        "Biases of queries, keys, and values.",
        {"rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}},
        "qwen2",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "rope_parameters.rope_type": {"rope_parameters": LLAMA_3_SCALING},
            "use_sliding_window": SLIDING_TWO_LAYERS,
        },
        implied=("layer_types", "max_window_layers", "sliding_window"),
    ),
    "qwen3": Case(
        "Norms of queries and keys; YaRN with the magnitude that follows from its factor.",
        {
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 10000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 128,
            },
        },
        "qwen3",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "rope_parameters.mscale": {"rope_parameters": {"mscale": 2.0, "mscale_all_dim": 1.0}},
            "rope_parameters.mscale_all_dim": {
                "rope_parameters": {"mscale": 1.0, "mscale_all_dim": 2.0}
            },
            "use_sliding_window": SLIDING_TWO_LAYERS,
        },
        implied=("layer_types", "max_window_layers", "sliding_window"),
    ),
    "qwen3-moe": Case(
        "Stacked experts in every layer.",
        {
            "moe_intermediate_size": 12,
            "num_experts": 3,
            "num_experts_per_tok": 2,
            "norm_topk_prob": True,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        },
        "qwen3_moe",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "norm_topk_prob": {"norm_topk_prob": False},
            "rope_parameters.rope_type": {"rope_parameters": LLAMA_3_SCALING},
            "use_sliding_window": {"use_sliding_window": True, "sliding_window": 4},
        },
        implied=("decoder_sparse_step", "sliding_window"),
    ),
    "smollm3": Case(
        "Layers without RoPE in a pattern of their own.",
        {
            "num_hidden_layers": 3,
            "no_rope_layers": [1, 0, 1],
            "no_rope_layer_interval": 2,
            "tie_word_embeddings": True,
            "rope_parameters": {"rope_type": "default", "rope_theta": 5000000.0},
        },
        "smollm3",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "rope_parameters.rope_type": {"rope_parameters": DYNAMIC_SCALING},
            "use_sliding_window": SLIDING_THREE_LAYERS,
        },
        # Any number but zero in the list of the layers stands for a RoPE.
        implied=("layer_types", "no_rope_layer_interval", "no_rope_layers", "sliding_window"),
    ),
    "olmo2": Case(
        "Norms after the sublayers and across the width of all heads.",
        {
            "head_dim": None,
            "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
        },
        "olmo2",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "rope_parameters.rope_type": {"rope_parameters": LLAMA_3_SCALING},
        },
    ),
    "gemma2": Case(
        "Shifted norms, soft caps, and alternating sliding windows.",
        {
            "num_hidden_layers": 3,
            "query_pre_attn_scalar": 8,
            "sliding_window": 4,
            "attn_logit_softcapping": 5.0,
            "final_logit_softcapping": 3.0,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
            "tie_word_embeddings": True,
            "hidden_activation": "gelu_pytorch_tanh",
        },
        "gemma2",
        unstored={
            "hidden_activation": {"hidden_activation": "silu"},
            "layer_types": {
                "layer_types": ["full_attention", "sliding_attention", "sliding_attention"]
            },
            "query_pre_attn_scalar": {"query_pre_attn_scalar": 20},
            "rope_parameters.rope_type": {"rope_parameters": LLAMA_3_SCALING},
            "use_bidirectional_attention": {"use_bidirectional_attention": True},
        },
    ),
    "gemma3": Case(
        "Shifted norms, a rotary base per kind of layer, and scaling of the global one.",
        {
            "num_hidden_layers": 7,
            "intermediate_size": 12,
            "query_pre_attn_scalar": 8,
            "sliding_window": 4,
            "layer_types": [
                *["sliding_attention"] * 5,
                "full_attention",
                "sliding_attention",
            ],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 5000.0},
                "full_attention": {
                    "rope_type": "linear",
                    "rope_theta": 1000000.0,
                    "factor": 8.0,
                },
            },
            "tie_word_embeddings": True,
            "hidden_activation": "gelu_pytorch_tanh",
        },
        "gemma3_text",
        unstored={
            "hidden_activation": {"hidden_activation": "silu"},
            "layer_types": {
                "layer_types": [*["sliding_attention", "sliding_attention", "full_attention"] * 2]
                + ["sliding_attention"]
            },
            "query_pre_attn_scalar": {"query_pre_attn_scalar": 20},
            "rope_parameters.sliding_attention.rope_type": {
                "rope_parameters": {"sliding_attention": LLAMA_3_SCALING}
            },
        },
        implied=("_sliding_window_pattern",),
    ),
    "gpt-oss": Case(
        "Interleaved and transposed experts, attention sinks, and YaRN without rounding.",
        {
            "max_position_embeddings": 131072,
            "num_local_experts": 3,
            "num_experts_per_tok": 2,
            "intermediate_size": 12,
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "full_attention"],
            "attention_bias": True,
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 150000.0,
                "factor": 32.0,
                "beta_fast": 24.0,
                "beta_slow": 2.0,
                "original_max_position_embeddings": 4096,
                "truncate": False,
            },
        },
        "gpt_oss",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "layer_types": {"layer_types": ["full_attention", "sliding_attention"]},
            "rope_parameters.mscale": {"rope_parameters": {"mscale": 2.0, "mscale_all_dim": 1.0}},
            "rope_parameters.mscale_all_dim": {
                "rope_parameters": {"mscale": 1.0, "mscale_all_dim": 2.0}
            },
        },
    ),
    "qwen35": Case(
        "Delta nets with renumbered value heads, joined projections, and a draft head.",
        {
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 12,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 3,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "layer_types": [*["linear_attention"] * 3, "full_attention"],
            "full_attention_interval": 4,
            "mtp_num_hidden_layers": 1,
            "partial_rotary_factor": 0.5,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 1],
                "mrope_interleaved": True,
            },
        },
        "qwen3_5_text",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "rope_parameters.rope_type": {"rope_parameters": LLAMA_3_SCALING},
        },
        # Each kind of layer has tensors of its own, the rotated share is stated
        # twice, and interleaving only concerns the positions in images.
        implied=("layer_types", "partial_rotary_factor", "rope_parameters.mrope_interleaved"),
    ),
    "deepseek-v2": Case(
        "Latent attention, a dense first layer, and scaled softmax experts.",
        {
            "head_dim": None,
            "rms_norm_eps": LATENT_NORM_EPSILON,
            "num_key_value_heads": 4,
            "q_lora_rank": 6,
            "kv_lora_rank": 8,
            "qk_nope_head_dim": 6,
            "qk_rope_head_dim": 4,
            "v_head_dim": 5,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "moe_intermediate_size": 12,
            "n_routed_experts": 4,
            "n_shared_experts": 2,
            "num_experts_per_tok": 2,
            "n_group": 1,
            "topk_group": 1,
            "topk_method": "greedy",
            "norm_topk_prob": False,
            "routed_scaling_factor": 1.0,
            "scoring_func": "softmax",
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 10000.0,
                "factor": 40.0,
                "beta_fast": 24,
                "beta_slow": 2,
                "mscale": 0.707,
                "mscale_all_dim": 0.707,
                "original_max_position_embeddings": 64,
            },
        },
        "deepseek_v2",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "rope_parameters.mscale": {"rope_parameters": {"mscale": 1.0}},
        },
        # The width of a head follows from its parts, the experts of a layer
        # from its tensors, and the method from the scores and the groups.
        implied=("head_dim", "moe_layer_freq", "topk_method"),
    ),
    "deepseek-v3": Case(
        "Latent attention with sigmoid experts that are normalized, scaled, and biased.",
        {
            "head_dim": None,
            "rms_norm_eps": LATENT_NORM_EPSILON,
            "num_key_value_heads": 4,
            "q_lora_rank": 6,
            "kv_lora_rank": 8,
            "qk_nope_head_dim": 6,
            "qk_rope_head_dim": 4,
            "v_head_dim": 5,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "moe_intermediate_size": 12,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "n_group": 2,
            "topk_group": 1,
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.5,
            "scoring_func": "sigmoid",
            "num_nextn_predict_layers": 0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "deepseek_v3",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "rope_parameters.rope_type": {"rope_parameters": DYNAMIC_SCALING},
        },
        # As above; Transformers adds the order of the rotated pairs, which is
        # the same in all checkpoints.
        implied=(
            "head_dim",
            "moe_layer_freq",
            "num_nextn_predict_layers",
            "qk_head_dim",
            "rope_interleave",
            "topk_method",
        ),
    ),
    "deepseek-dense": Case(
        "Latent attention with biases and direct queries, and no experts.",
        {
            "head_dim": None,
            "rms_norm_eps": LATENT_NORM_EPSILON,
            "num_key_value_heads": 4,
            "q_lora_rank": None,
            "kv_lora_rank": 8,
            "qk_nope_head_dim": 6,
            "qk_rope_head_dim": 4,
            "v_head_dim": 5,
            "attention_bias": True,
            "first_k_dense_replace": 2,
            "n_routed_experts": None,
            # Without experts these have no meaning. The converter writes them.
            "moe_intermediate_size": 1408,
            "n_shared_experts": 2,
            "num_experts_per_tok": 6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "deepseek_v2",
        unstored={
            "hidden_act": {"hidden_act": "gelu"},
            "rope_parameters.rope_type": {"rope_parameters": DYNAMIC_SCALING},
        },
        implied=("head_dim", "topk_method"),
    ),
    "nemotron-h": Case(
        "State-space, attention, and feed-forward layers without positions.",
        {
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "num_hidden_layers": 4,
            "hybrid_override_pattern": "M-M*",
            "rms_norm_eps": 0.003,
            "layer_norm_epsilon": 0.003,
            "mamba_num_heads": 4,
            "mamba_head_dim": 16,
            "ssm_state_size": 3,
            "n_groups": 2,
            "conv_kernel": 4,
            "expand": 2,
            "mlp_hidden_act": "relu2",
            "attention_bias": False,
            "mlp_bias": False,
            "use_bias": False,
            "use_conv_bias": True,
        },
        layout="nemotron_h",
        unstored={"mlp_hidden_act": {"mlp_hidden_act": "silu"}},
        implied=("expand", "use_bias", "use_conv_bias"),
    ),
    "nemotron-h-moe": Case(
        "State-space, attention, and expert layers with a draft head.",
        {
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "num_hidden_layers": 3,
            "hybrid_override_pattern": "ME*",
            "layer_norm_epsilon": 0.003,
            "mamba_num_heads": 4,
            "mamba_head_dim": 16,
            "ssm_state_size": 3,
            "n_groups": 2,
            "conv_kernel": 4,
            "expand": 2,
            "mlp_hidden_act": "relu2",
            "attention_bias": False,
            "mlp_bias": False,
            "use_bias": False,
            "use_conv_bias": True,
            "moe_intermediate_size": 10,
            "moe_shared_expert_intermediate_size": 14,
            "moe_latent_size": 6,
            "n_routed_experts": 3,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.5,
            "num_nextn_predict_layers": 1,
            "mtp_hybrid_override_pattern": "*E",
        },
        layout="nemotron_h",
        unstored={"mlp_hidden_act": {"mlp_hidden_act": "silu"}},
        # The model has no plain feed-forward layer, and the tensors show the rest.
        implied=(
            "expand",
            "intermediate_size",
            "mtp_hybrid_override_pattern",
            "use_bias",
            "use_conv_bias",
        ),
    ),
    "muse-glimmer": Case(
        "An attention gate, shifted norms, and a query scale stored as norm weights.",
        {
            "num_hidden_layers": 4,
            "hidden_activation": "silu",
            "post_norm_eps": 1e-8,
            "sliding_window": 4,
            "layer_types": [*["sliding_attention"] * 3, "full_attention"],
            "final_logit_softcapping": 3.0,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "rope_parameters": {"rope_type": "default", "rope_theta": 5000.0},
        },
        layout="muse_glimmer",
        unstored={
            "hidden_activation": {"hidden_activation": "gelu"},
            "layer_rope_theta": {"layer_rope_theta": [5000.0, 50.0, 5000.0, 0.0]},
            "post_norm_eps": {"post_norm_eps": 0.5},
            "rope_parameters.rope_type": {"rope_parameters": DYNAMIC_SCALING},
        },
    ),
}


def settings(case: Case) -> dict[str, Any]:
    """Merge the settings of a case with the shared ones, without unset ones."""

    merged = {**COMMON, **case.config}
    unset = {name for name, value in case.config.items() if value is None and name == "head_dim"}
    return {name: value for name, value in merged.items() if name not in unset}


def changed(config: dict[str, Any], change: dict[str, Any]) -> dict[str, Any]:
    """Apply a change to the settings of the text model, descending into objects."""

    def merge(settings: dict[str, Any], change: dict[str, Any]) -> dict[str, Any]:
        """Replace settings and those inside of objects."""

        for name, value in change.items():
            nested = isinstance(value, dict) and isinstance(settings.get(name), dict)
            settings[name] = merge(settings[name], value) if nested else value
        return settings

    result = copy.deepcopy(config)
    merge(result.get("text_config", result), copy.deepcopy(change))
    return result


def nemotron_h_shapes(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """List the tensors of a Nemotron-H checkpoint in the released layout."""

    width = config["hidden_size"]
    heads, head = config["num_attention_heads"], config["head_dim"]
    keys = config["num_key_value_heads"]
    state_heads = config["mamba_num_heads"]
    inner = state_heads * config["mamba_head_dim"]
    states = 2 * config["n_groups"] * config["ssm_state_size"]

    def attention(prefix: str) -> dict[str, tuple[int, ...]]:
        """List the projections of an attention layer."""

        return {
            f"{prefix}.q_proj.weight": (heads * head, width),
            f"{prefix}.k_proj.weight": (keys * head, width),
            f"{prefix}.v_proj.weight": (keys * head, width),
            f"{prefix}.o_proj.weight": (width, heads * head),
        }

    def experts(prefix: str) -> dict[str, tuple[int, ...]]:
        """List the router and the experts of a mixture layer."""

        latent = config["moe_latent_size"]
        expert = config["moe_intermediate_size"]
        shared = config["moe_shared_expert_intermediate_size"]
        count = config["n_routed_experts"]
        shapes: dict[str, tuple[int, ...]] = {
            f"{prefix}.gate.weight": (count, width),
            f"{prefix}.gate.e_score_correction_bias": (count,),
            f"{prefix}.fc1_latent_proj.weight": (latent, width),
            f"{prefix}.fc2_latent_proj.weight": (width, latent),
            f"{prefix}.shared_experts.up_proj.weight": (shared, width),
            f"{prefix}.shared_experts.down_proj.weight": (width, shared),
        }
        for index in range(count):
            shapes[f"{prefix}.experts.{index}.up_proj.weight"] = (expert, latent)
            shapes[f"{prefix}.experts.{index}.down_proj.weight"] = (latent, expert)
        return shapes

    shapes: dict[str, tuple[int, ...]] = {
        "backbone.embeddings.weight": (config["vocab_size"], width)
    }
    for block, kind in enumerate(config["hybrid_override_pattern"]):
        prefix = f"backbone.layers.{block}.mixer"
        shapes[f"backbone.layers.{block}.norm.weight"] = (width,)
        if kind == "M":
            shapes |= {
                f"{prefix}.A_log": (state_heads,),
                f"{prefix}.D": (state_heads,),
                f"{prefix}.dt_bias": (state_heads,),
                f"{prefix}.conv1d.weight": (inner + states, 1, config["conv_kernel"]),
                f"{prefix}.conv1d.bias": (inner + states,),
                f"{prefix}.in_proj.weight": (2 * inner + states + state_heads, width),
                f"{prefix}.norm.weight": (inner,),
                f"{prefix}.out_proj.weight": (width, inner),
            }
        elif kind == "*":
            shapes |= attention(prefix)
        elif kind == "E":
            shapes |= experts(prefix)
        else:
            shapes[f"{prefix}.up_proj.weight"] = (config["intermediate_size"], width)
            shapes[f"{prefix}.down_proj.weight"] = (width, config["intermediate_size"])
    shapes["backbone.norm_f.weight"] = (width,)
    shapes["lm_head.weight"] = (config["vocab_size"], width)
    if config.get("num_nextn_predict_layers"):
        shapes |= {
            "mtp.layers.0.enorm.weight": (width,),
            "mtp.layers.0.hnorm.weight": (width,),
            "mtp.layers.0.eh_proj.weight": (width, 2 * width),
            "mtp.layers.0.norm.weight": (width,),
            "mtp.layers.1.norm.weight": (width,),
            "mtp.layers.1.final_layernorm.weight": (width,),
        }
        shapes |= attention("mtp.layers.0.mixer")
        shapes |= experts("mtp.layers.1.mixer")
    return shapes


def muse_glimmer_shapes(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """List the text tensors of a Muse Glimmer checkpoint in the released layout."""

    width, inner = config["hidden_size"], config["intermediate_size"]
    heads, head = config["num_attention_heads"], config["head_dim"]
    keys = config["num_key_value_heads"]
    shapes: dict[str, tuple[int, ...]] = {
        "model.language_model.embed_tokens.weight": (config["vocab_size"], width)
    }
    for block in range(config["num_hidden_layers"]):
        prefix = f"model.language_model.layers.{block}"
        shapes |= {
            f"{prefix}.self_attn.q_proj.weight": (heads * head, width),
            f"{prefix}.self_attn.k_proj.weight": (keys * head, width),
            f"{prefix}.self_attn.v_proj.weight": (keys * head, width),
            f"{prefix}.self_attn.o_proj.weight": (width, heads * head),
            f"{prefix}.self_attn.gate_proj.weight": (heads * head, width),
            f"{prefix}.mlp.gate_proj.weight": (inner, width),
            f"{prefix}.mlp.up_proj.weight": (inner, width),
            f"{prefix}.mlp.down_proj.weight": (width, inner),
            f"{prefix}.input_layernorm.weight": (width,),
            f"{prefix}.post_attention_layernorm.weight": (width,),
            f"{prefix}.pre_feedforward_layernorm.weight": (width,),
            f"{prefix}.post_feedforward_layernorm.weight": (width,),
        }
    shapes["model.language_model.norm.weight"] = (width,)
    shapes["lm_head.weight"] = (config["vocab_size"], width)
    return shapes


def qwen35_draft_shapes(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """List the draft head of Qwen3.5, which Transformers does not create."""

    width, inner = config["hidden_size"], config["intermediate_size"]
    heads, head = config["num_attention_heads"], config["head_dim"]
    keys = config["num_key_value_heads"]
    shapes: dict[str, tuple[int, ...]] = {
        "mtp.fc.weight": (width, 2 * width),
        "mtp.norm.weight": (width,),
        "mtp.pre_fc_norm_embedding.weight": (width,),
        "mtp.pre_fc_norm_hidden.weight": (width,),
    }
    for block in range(config["mtp_num_hidden_layers"]):
        prefix = f"mtp.layers.{block}"
        shapes |= {
            f"{prefix}.self_attn.q_proj.weight": (2 * heads * head, width),
            f"{prefix}.self_attn.k_proj.weight": (keys * head, width),
            f"{prefix}.self_attn.v_proj.weight": (keys * head, width),
            f"{prefix}.self_attn.o_proj.weight": (width, heads * head),
            f"{prefix}.self_attn.q_norm.weight": (head,),
            f"{prefix}.self_attn.k_norm.weight": (head,),
            f"{prefix}.mlp.gate_proj.weight": (inner, width),
            f"{prefix}.mlp.up_proj.weight": (inner, width),
            f"{prefix}.mlp.down_proj.weight": (width, inner),
            f"{prefix}.input_layernorm.weight": (width,),
            f"{prefix}.post_attention_layernorm.weight": (width,),
        }
    return shapes


def zero_centered(case: Case, name: str) -> bool:
    """Tell whether a norm stores the difference of its scale from one."""

    kind = case.model_type or case.layout or ""
    if kind == "muse_glimmer":
        return name.endswith("layernorm.weight")
    if kind == "qwen3_5_text":
        return "linear_attn" not in name
    return kind.startswith("gemma")


def rounded(name: str) -> bool:
    """Tell whether the converter rounds a tensor, which it stores as an exponential."""

    return name.endswith("A_log")


def draw(case: Case, name: str, shape: tuple[int, ...], generator: Any, torch: Any) -> Any:
    """Draw the weights of one tensor as multiples of a step, from above -1 to below 1.5.

    None is a negative zero, whose sign is lost in a norm that is stored as ``1 + w``.
    """

    if rounded(name):
        return torch.log(1.0 + 15.0 * torch.rand(shape, generator=generator))
    noise = torch.randn(shape, generator=generator)
    if "norm" in name and len(shape) == 1:
        values = 0.1 * noise + (0.0 if zero_centered(case, name) else 1.0)
    else:
        values = 0.2 * noise
    steps = (values * WEIGHT_STEPS).round() + 0.0
    return steps.clamp(1 - WEIGHT_STEPS, 3 * WEIGHT_STEPS // 2 - 1).div(WEIGHT_STEPS)


def restore_softmax_scale(model: Any) -> None:
    """Apply the YaRN factor of attention scores that Transformers leaves out.

    DeepSeek's own code multiplies the scale of the softmax by the square of
    ``1 + 0.1 * mscale_all_dim * ln(factor)`` (``modeling_deepseek.py`` of
    ``deepseek-ai/DeepSeek-V2-Lite`` at ``604d5664dddd``, lines 745 to 751).
    The DeepSeek-V2 port in Transformers 5.2.0 does not.
    """

    rope = model.config.rope_parameters
    if rope["rope_type"] != "yarn":
        return
    magnitude = 1.0 + 0.1 * rope["mscale_all_dim"] * math.log(rope["factor"])
    for layer in model.model.layers:
        layer.self_attn.scaling *= magnitude**2


def original_model(name: str, case: Case, directory: Path) -> tuple[dict[str, Any], list[float] | None]:
    """Write the original checkpoint and return its configuration and logits."""

    import torch
    import transformers
    from safetensors.torch import load_file, save_file

    config = settings(case)
    generator = torch.Generator().manual_seed(int.from_bytes(name.encode()[:7], "little"))
    if case.layout is not None:
        shapes = {"nemotron_h": nemotron_h_shapes, "muse_glimmer": muse_glimmer_shapes}
        tensors = {
            tensor: draw(case, tensor, shape, generator, torch)
            for tensor, shape in shapes[case.layout](config).items()
        }
        if case.layout == "muse_glimmer":
            config = {
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "model_type": "muse_glimmer",
                "text_config": {"model_type": "muse_glimmer_text", **config},
            }
        save_file(tensors, directory / "model.safetensors", metadata={"format": "pt"})
        (directory / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
        return config, None

    hugging_face = transformers.CONFIG_MAPPING[case.model_type](**config)
    hugging_face._attn_implementation = "eager"
    model = transformers.AutoModelForCausalLM.from_config(hugging_face, torch_dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        for tensor, parameter in model.named_parameters():
            parameter.copy_(draw(case, tensor, tuple(parameter.shape), generator, torch))
        for tensor, buffer in model.named_buffers():
            if tensor.endswith("e_score_correction_bias"):
                buffer.copy_(draw(case, tensor, tuple(buffer.shape), generator, torch))
        if case.model_type == "deepseek_v2":
            restore_softmax_scale(model)
        logits = model(input_ids=torch.tensor([TOKEN_IDS]), use_cache=False).logits
    model.save_pretrained(directory, safe_serialization=True)
    (directory / "generation_config.json").unlink(missing_ok=True)
    if case.model_type == "qwen3_5_text":
        tensors = load_file(directory / "model.safetensors")
        for tensor, shape in qwen35_draft_shapes(config).items():
            tensors[tensor] = draw(case, tensor, shape, generator, torch)
        save_file(tensors, directory / "model.safetensors", metadata={"format": "pt"})
    written = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    values = [float(format(value, ".9g")) for value in logits.reshape(-1).tolist()]
    return written, values


def write_toy_vocabulary(converter: Any) -> None:
    """Replace the converter's tokenizer hook, which needs a known tokenizer."""

    import gguf

    writer = converter.gguf_writer
    kinds = [gguf.TokenType.CONTROL] * len(SPECIAL_TOKENS)
    kinds += [gguf.TokenType.NORMAL] * (len(TOKENS) - len(SPECIAL_TOKENS))
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("smollm")
    writer.add_token_list(list(TOKENS))
    writer.add_token_types(kinds)
    writer.add_token_merges(list(MERGES))
    writer.add_pad_token_id(0)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)


def convert(name: str, case: Case, source: Path) -> dict[str, bytes]:
    """Run the official converter and return the files that it wrote.

    Gemma 3's converter counts the tokens in ``tokenizer.json`` in order to
    drop surplus rows of the embedding, so the folder gets that much of one.
    """

    import gguf
    import torch
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class

    vocabulary = {token: number for number, token in enumerate(TOKENS)}
    tokenizer = {"model": {"vocab": vocabulary}, "added_tokens": []}
    (source / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    hparams = ModelBase.load_hparams(source, False)
    converter = get_model_class(get_model_architecture(hparams, ModelType.TEXT))
    # The base class requires that every subclass names its architecture.
    members = {"model_arch": converter.model_arch, "set_vocab": write_toy_vocabulary}
    patched = type(converter.__name__, (converter,), members)
    with tempfile.TemporaryDirectory() as output:
        with torch.inference_mode():
            patched(
                source,
                gguf.LlamaFileType.MOSTLY_F16,
                Path(output) / f"{name}.gguf",
                model_name=name,
                **case.options,
            ).write()
        return {file.name: file.read_bytes() for file in sorted(Path(output).glob("*.gguf"))}


def convert_with(name: str, case: Case, source: Path, config: dict[str, Any]) -> dict[str, bytes]:
    """Convert the original with another configuration."""

    (source / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    return convert(name, case, source)


def describe_tensors(source: Path) -> dict[str, dict[str, Any]]:
    """Describe the original tensors: shape and either digest or values."""

    from safetensors.torch import load_file

    described = {}
    for name, tensor in sorted(load_file(source / "model.safetensors").items()):
        if str(tensor.dtype) != "torch.float32":
            raise SystemExit(f"{name} is stored as {tensor.dtype}")
        entry: dict[str, Any] = {"shape": list(tensor.shape)}
        if rounded(name):
            entry["values"] = [float(format(value, ".9g")) for value in tensor.reshape(-1).tolist()]
        else:
            entry["sha256"] = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        described[name] = entry
    return described


def generate(name: str) -> dict[str, Any]:
    """Build one tiny model, convert it, and return the golden document."""

    case = CASES[name]
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary) / name
        source.mkdir()
        config, logits = original_model(name, case, source)
        files = convert(name, case, source)
        for setting, change in case.unstored.items():
            if convert_with(name, case, source, changed(config, change)) != files:
                raise SystemExit(f"{name}: the converter does not drop {setting}")
        return {
            "generator": "scripts/generate_gguf_model_goldens.py",
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "transformers": TRANSFORMERS_VERSION if logits is not None else None,
            "purpose": case.purpose,
            "config": config,
            "unstored": case.unstored,
            "files": {
                file: base64.b64encode(content).decode("ascii") for file, content in files.items()
            },
            "tensors": describe_tensors(source),
            "token_ids": list(TOKEN_IDS),
            "logits": logits,
        }


def leaves(settings: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """List the paths and the values of all settings, also inside of objects."""

    for name, value in settings.items():
        if isinstance(value, dict):
            yield from leaves(value, f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", value


def alternatives(name: str, value: Any) -> list[Any]:
    """Propose other values for a setting, of the same kind where that is known."""

    if name in CHOICES:
        return [other for other in CHOICES[name] if other != value]
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, int):
        return [value + 1, 2 * value or 7]
    if isinstance(value, float):
        return [2 * value or 1.0]
    if isinstance(value, str):
        kinds = {"sliding_attention": "full_attention", "full_attention": "sliding_attention"}
        return [kinds.get(value, "full_attention" if value.endswith("_attention") else f"{value}x")]
    if isinstance(value, list):
        return [
            [*value[:index], other, *value[index + 1 :]]
            for index in sorted({0, len(value) - 1} if value else ())
            for other in alternatives(name, value[index])
        ]
    return [4, True, 0.5]


def dropped_settings(name: str) -> dict[str, list[Any]]:
    """Return the settings and values that the files of a case do not show.

    A value with which the converter fails shows itself.
    """

    case = CASES[name]
    dropped: dict[str, list[Any]] = {}
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary) / name
        source.mkdir()
        config, _ = original_model(name, case, source)
        files = convert(name, case, source)
        settings = config.get("text_config", config)
        candidates = {
            path: alternatives(path.rpartition(".")[2], value) for path, value in leaves(settings)
        }
        rope = settings.get("rope_parameters", {})
        if rope.get("rope_type") == "yarn":
            absent = YARN_SETTINGS.keys() - rope.keys()
            candidates |= {f"rope_parameters.{key}": [YARN_SETTINGS[key]] for key in absent}
        for path, values in candidates.items():
            for value in values:
                change: Any = value
                for key in reversed(path.split(".")):
                    change = {key: change}
                try:
                    found = convert_with(name, case, source, changed(config, change))
                except Exception:  # noqa: BLE001 - the converter raises whatever it likes
                    continue
                if found == files:
                    dropped.setdefault(path, []).append(value)
    return dropped


def sweep(names: Iterable[str]) -> int:
    """Report settings that the converter drops and no case names."""

    unnamed = 0
    for name in names:
        case = CASES[name]
        known = {*case.unstored, *case.implied, *WITHOUT_EFFECT, *SHOWN_BY_TENSORS}
        dropped = dropped_settings(name)
        for setting in sorted(dropped.keys() - known):
            print(f"{name}: {setting} is dropped, also as {dropped[setting]}", file=sys.stderr)
            unnamed += 1
        print(f"{name}: {len(dropped)} settings are dropped", flush=True)
    return int(unnamed > 0)


def require_commit(checkout: Path) -> None:
    """Refuse another converter than the pinned one."""

    def git(*arguments: str) -> str:
        """Return the output of a git command in the checkout."""

        # An inherited GIT_DIR would win over -C and name another repository.
        environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
        command = ["git", "-C", str(checkout), *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True, env=environment).stdout.strip()

    commit = git("rev-parse", "HEAD")
    if commit != LLAMA_CPP_COMMIT:
        raise SystemExit(f"{checkout} is at {commit}, expected {LLAMA_CPP_COMMIT}")
    if changes := git("status", "--porcelain", "--", *CONVERTER_PATHS):
        raise SystemExit(f"{checkout} has local changes:\n{changes}")


def require_transformers() -> None:
    """Refuse another reference than the pinned one."""

    import transformers

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise SystemExit(f"Transformers {transformers.__version__}, expected {TRANSFORMERS_VERSION}")


def equal(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Compare two documents, allowing logits the rounding of another processor."""

    logits = [document.get("logits") for document in (first, second)]
    others = [{**document, "logits": None} for document in (first, second)]
    if others[0] != others[1] or (logits[0] is None) != (logits[1] is None):
        return False
    pairs = zip(logits[0] or [], logits[1] or [], strict=True)
    return all(math.isclose(one, other, abs_tol=1e-4) for one, other in pairs)


def main(arguments: list[str] | None = None) -> int:
    """Parse arguments, then write or check the golden files."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=sorted(CASES))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--sweep", action="store_true")
    options = parser.parse_args(arguments)
    checkout = options.llama_cpp.expanduser()
    require_commit(checkout)
    require_transformers()
    sys.path[:0] = [str(checkout), str(checkout / "gguf-py")]
    if options.sweep:
        logging.disable(logging.CRITICAL)
        return sweep(options.case or CASES)
    logging.disable(logging.INFO)

    different = []
    for name in options.case or CASES:
        document = generate(name)
        path = options.output / f"{name}.json"
        if not options.check:
            options.output.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        elif not path.is_file() or not equal(json.loads(path.read_text(encoding="utf-8")), document):
            different.append(str(path))
    if different:
        print(f"differ from the regenerated goldens: {', '.join(different)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
