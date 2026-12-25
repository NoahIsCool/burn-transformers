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

Weights are multiples of 1/32 below two, so storing them as F16 loses nothing
and the files compress well. The exception are logarithms that the converter
exponentiates; these tensors are listed with their values because the round trip
rounds them.

Only the converter's tokenizer hook is replaced: it needs the tokenizer files
of a known model, while these models have a toy vocabulary of 48 tokens.

The tool needs torch, Transformers 5.2.0, and a local llama.cpp checkout at the
pinned commit; it downloads nothing::

    python3 scripts/generate_gguf_model_goldens.py --llama-cpp ~/llama.cpp \\
        --output tests/fixtures/gguf_models [--case NAME ...] [--check]

``--check`` compares with the existing files instead of writing them.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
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
#: value whatever the configuration says, and every released configuration gives
#: the same one for the other norms, so these cases do, too.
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
    ),
    "mistral-split": Case(
        "Mistral under the architecture name of Llama, in two files.",
        {
            "sliding_window": None,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        },
        "mistral",
        options={"split_max_tensors": 12},
    ),
    "qwen2": Case(
        "Biases of queries, keys, and values.",
        {"rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}},
        "qwen2",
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
    ),
    "olmo2": Case(
        "Norms after the sublayers and across the width of all heads.",
        {
            "head_dim": None,
            "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
        },
        "olmo2",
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
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "original_max_position_embeddings": 4096,
                "truncate": False,
            },
        },
        "gpt_oss",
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
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 0.707,
                "mscale_all_dim": 0.707,
                "original_max_position_embeddings": 64,
            },
        },
        "deepseek_v2",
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
    ),
}


def settings(case: Case) -> dict[str, Any]:
    """Merge the settings of a case with the shared ones, without unset ones."""

    merged = {**COMMON, **case.config}
    unset = {name for name, value in case.config.items() if value is None and name == "head_dim"}
    return {name: value for name, value in merged.items() if name not in unset}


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


def convert(name: str, case: Case, source: Path, output: Path) -> list[Path]:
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
    with torch.inference_mode():
        patched(
            source,
            gguf.LlamaFileType.MOSTLY_F16,
            output / f"{name}.gguf",
            model_name=name,
            **case.options,
        ).write()
    return sorted(output.glob("*.gguf"))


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
        source, output = Path(temporary) / name, Path(temporary) / "gguf"
        source.mkdir()
        output.mkdir()
        config, logits = original_model(name, case, source)
        files = convert(name, case, source, output)
        return {
            "generator": "scripts/generate_gguf_model_goldens.py",
            "llama_cpp_commit": LLAMA_CPP_COMMIT,
            "transformers": TRANSFORMERS_VERSION if logits is not None else None,
            "purpose": case.purpose,
            "config": config,
            "files": {
                file.name: base64.b64encode(file.read_bytes()).decode("ascii") for file in files
            },
            "tensors": describe_tensors(source),
            "token_ids": list(TOKEN_IDS),
            "logits": logits,
        }


def require_commit(checkout: Path) -> None:
    """Refuse another converter than the pinned one."""

    def git(*arguments: str) -> str:
        """Return the output of a git command in the checkout."""

        command = ["git", "-C", str(checkout), *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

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
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args(arguments)
    checkout = options.llama_cpp.expanduser()
    require_commit(checkout)
    require_transformers()
    sys.path[:0] = [str(checkout), str(checkout / "gguf-py")]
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
