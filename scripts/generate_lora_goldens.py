#!/usr/bin/env python3
"""Generate tiny low-rank adapters and their reference logits with the official PEFT package.

Every case takes a tiny random model of one architecture and two adapters that
together use the options of ``adapter_config.json`` which change the result:
exceptions for rank and alpha, rank stabilization, expressions, layer choices,
transposed base weights, and parameters without a linear layer. PEFT writes the
adapters, loads them again, and evaluates the model

* ``attached``: with the first adapter,
* ``merged``: with the first adapter added to the weights,
* ``both``: with both adapters at once.

The condition ``base`` is the model without any, so that a difference in the model
itself is not taken for one of the adapters.

A case may also have an adapter ``per-expert``, whose modules are the single
matrices of every expert under the names of the checkpoint. Adapters that were
trained with Transformers 4 have such names, but Transformers 5 stacks experts and
cannot load them. Its reference is therefore the official model with the updates
added to the stacked weights by this script.

Each folder holds the adapters as PEFT wrote them, F32 logits of every position in
``golden.safetensors``, and ``golden.json`` with the inputs and with the
deviations of the official evaluations in F32, BF16 and F16. Those follow the rule
of ``tests/support/half_precision_calibration.rs``: the largest and the mean
absolute difference from the F32 logits of one row, for each of the four graphs
CPU or MPS with eager or SDPA attention, as far as they exist (``UNAVAILABLE``).
In F32 every graph must reproduce the reference (``SPREAD``). Bases that
``scripts/generate_tiny_goldens.py`` already provides are not stored twice.

Most cases use a release of Transformers. Those of architectures that the release
lacks (``Case.checkout``) use a clean checkout of the source at the commit
``CHECKOUT``, which ``--transformers-source`` names. Every run handles the cases of
one of the two. The script never contacts a model hub.

Usage::

    python3 -I scripts/generate_lora_goldens.py --output tests/fixtures/lora_goldens \\
        [--transformers-source CHECKOUT_DIR] [--case NAME ...]
    python3 -I scripts/generate_lora_goldens.py --verify FOLDER \\
        [--transformers-source CHECKOUT_DIR] [--case NAME ...]

The second form checks adapters that the Rust library wrote, one folder per case
with ``first`` and ``second`` inside: PEFT loads them, and the logits must be those
of the committed goldens. ``tests/lora_goldens.rs`` says how to write them.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Keep the reference deterministic and local before importing ML packages.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

#: Vocabulary of every base; ID 0 is padding.
VOCAB_SIZE = 96
#: Number of positions in each row.
SEQUENCE_LENGTH = 12
#: Left-padding width of the second row.
PADDING = 4
#: Standard deviation of the factors, so that updates are as large as the weights.
FACTOR_DEVIATION = 0.15
#: Largest deviation of an official F32 graph from the reference, by attention.
#:
#: A tiny random model can amplify rounding errors until a comparison in F32 depends on
#: the CPU. The eager graphs may therefore differ by a quarter of the tolerance of
#: ``tests/lora_goldens.rs`` at most; other seeds for the factors help. SDPA leaves out
#: Gemma 2's soft cap of the scores, and only has to be exact beside half precision.
SPREAD = {"eager": 2.5e-6, "sdpa": 1e-4}
#: Committed goldens that ``--verify`` compares with.
GOLDENS = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "lora_goldens"
#: Tiny bases of ``generate_tiny_goldens.py``.
TINY_GOLDENS = GOLDENS.with_name("tiny_goldens")
#: Commit of Transformers for the architectures that release 5.2.0 lacks. The references of
#: their real checkpoints use the same one.
CHECKOUT = "cfa309cfa34b5497a32fd50af49aa97aac94c054"

#: Dimensions of the bases that this script adds.
SMALL: dict[str, Any] = {
    "vocab_size": VOCAB_SIZE,
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "max_position_embeddings": 64,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "tie_word_embeddings": False,
}

#: Matrices of a decoder block in the Llama family.
BLOCK = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclasses.dataclass(frozen=True)
class Case:
    """One base model with its adapters."""

    #: What the case covers.
    purpose: str
    #: Options of ``LoraConfig`` for the first adapter.
    first: dict[str, Any]
    #: Options of ``LoraConfig`` for the second adapter.
    second: dict[str, Any]
    #: Case of ``generate_tiny_goldens.py`` that provides the base, if one does.
    base: str | None = None
    #: Model type and configuration of a base that this script writes.
    model: tuple[str, dict[str, Any]] | None = None
    #: Seeds of the factors of the first and the second adapter.
    seeds: tuple[int, int] = (1, 2)
    #: Half-precision dtypes that the official graphs are measured in to bound the crate.
    half: tuple[str, ...] = ("BF16", "F16")
    #: Whether to add the adapter with one module per expert.
    per_expert: bool = False
    #: Whether the architecture needs the checkout of Transformers.
    checkout: bool = False


#: PyTorch's names of the dtypes that the goldens name as the crate does.
DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}

#: Graphs that the installed packages do not have, by model type.
UNAVAILABLE = {
    # Transformers 5.2.0 implements these with eager attention only.
    "gpt_oss": [("cpu", "sdpa"), ("mps", "sdpa")],
    "t5": [("cpu", "sdpa"), ("mps", "sdpa")],
    # PyTorch 2.10.0 needs values as wide as keys on MPS; latent attention has others.
    "deepseek_v2": [("mps", "sdpa")],
}

CASES: dict[str, Case] = {
    "llama3": Case(
        purpose="Every matrix and an untied head; exceptions for rank and alpha; an expression with rank stabilization.",
        base="llama3",
        first={
            "r": 2,
            "lora_alpha": 4,
            "target_modules": [*BLOCK, "lm_head"],
            "rank_pattern": {"q_proj": 1, r"layers\.1\.mlp\..*": 3},
            "alpha_pattern": {"lm_head": 3, r"^model\.layers\.0\.self_attn\.q_proj": 1},
        },
        second={
            "r": 3,
            "lora_alpha": 3,
            "use_rslora": True,
            "target_modules": r".*\.(q|v)_proj",
        },
    ),
    "qwen3": Case(
        purpose="Selected layers in the first adapter, excluded modules in the second.",
        base="qwen3",
        first={
            "r": 2,
            "lora_alpha": 2,
            "target_modules": ["q_proj", "k_proj", "down_proj"],
            "layers_to_transform": [1, 3],
            "layers_pattern": "layers",
        },
        second={
            "r": 1,
            "lora_alpha": 2,
            "target_modules": ["o_proj", "lm_head"],
            "exclude_modules": ["lm_head"],
        },
    ),
    "gemma2": Case(
        purpose="Every matrix of a decoder with a tied head and soft-capped logits.",
        base="gemma2",
        first={"r": 2, "lora_alpha": 2, "target_modules": BLOCK},
        second={"r": 1, "lora_alpha": 1, "target_modules": ["down_proj"]},
    ),
    "gemma3-text": Case(
        purpose="The names of the text-only Gemma 3 class; the crate refuses Gemma 3 in F16.",
        base="gemma3-text",
        first={"r": 2, "lora_alpha": 2, "target_modules": BLOCK, "layers_to_transform": 2},
        second={"r": 1, "lora_alpha": 1, "target_modules": ["o_proj"]},
        half=("BF16",),
    ),
    "gpt-oss": Case(
        purpose="Stacked experts with alternating gate and up columns, and the router's weight.",
        base="gpt-oss",
        first={
            "r": 2,
            "lora_alpha": 2,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "target_parameters": [
                "mlp.experts.gate_up_proj",
                "mlp.experts.down_proj",
                "mlp.router.weight",
            ],
        },
        second={"r": 1, "lora_alpha": 2, "target_modules": ["o_proj", "lm_head"]},
    ),
    "gpt2": Case(
        purpose="Convolutions whose weights are stored transposed, with query, key and value side by side.",
        model=(
            "gpt2",
            {
                "vocab_size": VOCAB_SIZE,
                "n_embd": 16,
                "n_inner": 24,
                "n_layer": 2,
                "n_head": 2,
                "n_positions": 64,
                "pad_token_id": 0,
                "bos_token_id": 1,
                "eos_token_id": 2,
            },
        ),
        first={
            "r": 2,
            "lora_alpha": 4,
            "target_modules": ["c_attn", "c_proj", "c_fc"],
            "fan_in_fan_out": True,
        },
        second={"r": 1, "lora_alpha": 1, "target_modules": ["c_attn"], "fan_in_fan_out": True},
    ),
    "gpt-neox": Case(
        purpose="Query, key and value interleaved head by head, and the untied output embedding.",
        # Transformers 5.2.0 loads any other fraction than 0.25 from its own files as 0.25.
        model=("gpt_neox", {**SMALL, "rotary_pct": 0.25}),
        first={
            "r": 2,
            "lora_alpha": 4,
            "target_modules": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h", "embed_out"],
        },
        second={"r": 1, "lora_alpha": 1, "target_modules": ["query_key_value"]},
    ),
    "t5": Case(
        # Transformers 5.2.0 always ties the head to the embedding, so it has no adapter.
        purpose="Encoder, decoder, cross-attention and feed-forward layers of T5.",
        model=(
            "t5",
            {
                "vocab_size": VOCAB_SIZE,
                "d_model": 16,
                "d_kv": 8,
                "d_ff": 24,
                "num_layers": 2,
                "num_heads": 2,
                "feed_forward_proj": "relu",
                "tie_word_embeddings": True,
                "pad_token_id": 0,
                "eos_token_id": 2,
                "decoder_start_token_id": 0,
            },
        ),
        first={
            "r": 2,
            "lora_alpha": 4,
            "target_modules": ["q", "k", "v", "o", "wi", "wo"],
        },
        second={"r": 1, "lora_alpha": 1, "target_modules": r"decoder\..*\.(q|v)"},
    ),
    "qwen3-moe": Case(
        purpose="Stacked experts in PyTorch's order, the router's weight, and the single matrices of every expert.",
        model=(
            "qwen3_moe",
            {
                **SMALL,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "moe_intermediate_size": 12,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "mlp_only_layers": [0],
                "norm_topk_prob": True,
            },
        ),
        first={
            "r": 2,
            "lora_alpha": 2,
            "target_modules": [*BLOCK, "lm_head"],
            "target_parameters": [
                "mlp.experts.gate_up_proj",
                "mlp.experts.down_proj",
                "mlp.gate.weight",
            ],
            "rank_pattern": {"mlp.experts.down_proj": 1},
        },
        second={"r": 1, "lora_alpha": 1, "target_modules": ["v_proj"]},
        per_expert=True,
    ),
    "deepseek-v2": Case(
        # The router is left out: Transformers 5.2.0 multiplies its weight directly, so
        # PEFT's wrapper around it has no effect until it is merged.
        purpose="Latent attention, dense and shared feed-forward layers, and stacked experts.",
        model=(
            "deepseek_v2",
            {
                **SMALL,
                "num_key_value_heads": 2,
                "moe_intermediate_size": 12,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "first_k_dense_replace": 1,
                "kv_lora_rank": 8,
                "q_lora_rank": 12,
                "qk_rope_head_dim": 4,
                "qk_nope_head_dim": 4,
                "v_head_dim": 6,
            },
        ),
        first={
            "r": 2,
            "lora_alpha": 2,
            "target_modules": [
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        },
        second={"r": 1, "lora_alpha": 1, "target_modules": ["kv_b_proj"]},
        per_expert=True,
    ),
    "qwen3-5": Case(
        purpose="The gated delta rule and gated attention of Qwen3.5's text model.",
        model=(
            "qwen3_5_text",
            {
                **SMALL,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 6,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
            },
        ),
        first={
            "r": 2,
            "lora_alpha": 2,
            "target_modules": [
                *BLOCK,
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_a",
                "in_proj_b",
                "out_proj",
                "lm_head",
            ],
        },
        second={"r": 1, "lora_alpha": 1, "target_modules": ["in_proj_qkv", "q_proj"]},
        # The first adapters drawn with seeds 1 to 5 violate the limit on the spread.
        seeds=(6, 2),
    ),
    "nemotron-h": Case(
        purpose="Every kind of block of Nemotron-H: Mamba-2, attention, a feed-forward layer, and latent experts.",
        model=(
            "nemotron_h",
            {
                **{key: value for key, value in SMALL.items() if key != "num_hidden_layers"},
                "layers_block_type": ["linear_attention", "moe", "full_attention", "mlp"],
                "num_key_value_heads": 1,
                "head_dim": 8,
                "mamba_num_heads": 4,
                "mamba_head_dim": 8,
                "ssm_state_size": 3,
                "n_groups": 2,
                "conv_kernel": 4,
                "expand": 2,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 12,
                "moe_shared_expert_intermediate_size": 14,
                "moe_latent_size": 6,
                "routed_scaling_factor": 2.5,
            },
        ),
        first={
            "r": 2,
            "lora_alpha": 2,
            "target_modules": [
                "in_proj",
                "out_proj",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "up_proj",
                "down_proj",
                "fc1_latent_proj",
                "fc2_latent_proj",
                "lm_head",
            ],
            "target_parameters": ["mixer.experts.up_proj", "mixer.experts.down_proj", "mixer.gate.weight"],
        },
        second={"r": 1, "lora_alpha": 1, "target_modules": ["in_proj", "v_proj"]},
        # `NEMOTRON_H_ACCEPTANCE.md` does not adopt the envelope of the official graphs as a
        # rule for this family.
        half=(),
        per_expert=True,
        checkout=True,
    ),
    "muse-glimmer": Case(
        purpose="Gated attention of Muse Glimmer's text model beside an image encoder that has no adapter.",
        model=(
            "muse_glimmer",
            {
                "text_config": {
                    **SMALL,
                    "num_hidden_layers": 4,
                    "num_key_value_heads": 1,
                    "head_dim": 8,
                    "sliding_window": 4,
                    "layer_types": [*["sliding_attention"] * 3, "full_attention"],
                    "final_logit_softcapping": 3.0,
                },
                "vision_config": {
                    "hidden_size": 8,
                    "intermediate_size": 8,
                    "num_attention_heads": 2,
                    "num_hidden_layers": 1,
                    "patch_size": 2,
                    "pos_emb_height": 2,
                    "pos_emb_width": 2,
                    "max_position_embeddings": 4,
                },
                "out_hidden_size": 32,
                "projector_hidden_size": 8,
            },
        ),
        first={
            "r": 2,
            "lora_alpha": 2,
            "target_modules": r"(.*\.language_model\.layers\.\d+\.(self_attn|mlp)\.\w+_proj|lm_head)",
        },
        second={"r": 1, "lora_alpha": 2, "target_modules": ["self_attn.gate_proj", "o_proj"]},
        # The rule needs official graphs that admit each other. In BF16, SDPA on MPS deviates
        # 1.58 times as much as the other three here, and 1.5 is allowed.
        half=(),
        checkout=True,
    ),
}


def file_sha256(path: Path) -> str:
    """Hash a file's exact bytes."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_folder(name: str, output: Path) -> Path:
    """Return the folder with the base checkpoint of a case."""

    base = CASES[name].base
    return output / name if base is None else TINY_GOLDENS / base


def inputs(torch: Any) -> dict[str, Any]:
    """Build the inputs of ``generate_tiny_goldens.py``: seeded tokens, one row left-padded."""

    generator = torch.Generator().manual_seed(1234)
    ids = torch.randint(3, VOCAB_SIZE, (2, SEQUENCE_LENGTH), generator=generator)
    mask = torch.ones_like(ids)
    ids[1, :PADDING] = 0
    mask[1, :PADDING] = 0
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    return {"input_ids": ids, "attention_mask": mask, "position_ids": positions}


def write_base(name: str, folder: Path) -> None:
    """Draw and save the base checkpoint of a case that has its own.

    The weights follow ``generate_tiny_goldens.py``: matrices from N(0, 0.08^2), biases
    from N(0, 0.02^2) and normalization weights near one.
    """

    import torch
    import transformers

    model_type, settings = CASES[name].model
    config = transformers.CONFIG_MAPPING[model_type](**settings)
    model = model_class(model_type).from_config(config, dtype=torch.float32)
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter_name, parameter in model.named_parameters():
            if "norm" in parameter_name or "ln_" in parameter_name:
                parameter.normal_(0.0, 0.1)
                if parameter_name.endswith("weight"):
                    parameter.add_(1.0)
            elif parameter.ndim == 1:
                parameter.normal_(0.0, 0.02)
            else:
                parameter.normal_(0.0, 0.08)
    model.save_pretrained(folder)
    (folder / "generation_config.json").unlink(missing_ok=True)


def model_class(model_type: str) -> Any:
    """Return the automatic class for a model type."""

    import transformers

    if model_type == "t5":
        return transformers.AutoModelForSeq2SeqLM
    if model_type == "muse_glimmer":
        # The only class with a vocabulary head; without images it is a causal model.
        return transformers.AutoModelForImageTextToText
    return transformers.AutoModelForCausalLM


def load_base(folder: Path, name: str, graph: tuple[str, str], dtype: str = "F32") -> Any:
    """Load a base checkpoint for one device, attention implementation and dtype."""

    import torch

    device, attention = graph
    config = json.loads((folder / "config.json").read_text())
    model = model_class(config["model_type"]).from_pretrained(
        folder,
        dtype=getattr(torch, DTYPES[dtype]),
        attn_implementation=attention,
        # The fused alternatives compute the same sums; MPS lacks one of them.
        experts_implementation="eager",
        local_files_only=True,
    )
    # PEFT writes this name into the adapter, where a local path must not appear.
    model.name_or_path = f"tiny/{name}"
    return model.to(device).eval()


def logits(model: Any, rows: dict[str, Any]) -> Any:
    """Return the F32 logits of every position, on the CPU."""

    import torch

    device = next(model.parameters()).device
    batch = {key: value.to(device) for key, value in rows.items()}
    if model.config.is_encoder_decoder:
        del batch["position_ids"]
        # The decoder reads the same tokens backwards, without padding.
        batch["decoder_input_ids"] = batch["input_ids"].flip(1)
    with torch.no_grad():
        return model(**batch, use_cache=False).logits.float().cpu()


def write_adapter(name: str, which: str, folder: Path, base: Path, seed: int) -> None:
    """Let PEFT create one adapter with random factors and save it."""

    import peft
    import torch

    options = dict(getattr(CASES[name], which))
    model = load_base(base, name, ("cpu", "eager"))
    task = "SEQ_2_SEQ_LM" if model.config.is_encoder_decoder else "CAUSAL_LM"
    config = peft.LoraConfig(task_type=task, **options)
    adapted = peft.get_peft_model(model, config)
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter_name, parameter in adapted.named_parameters():
            if "lora_" in parameter_name:
                parameter.normal_(0.0, FACTOR_DEVIATION)
    save(adapted, folder)


def save(adapted: Any, folder: Path) -> None:
    """Save the active adapter without PEFT's model card and with sorted lists.

    PEFT keeps lists of names as sets, whose order changes from run to run.
    """

    # Without this argument PEFT asks the hub whether the vocabulary was resized.
    adapted.save_pretrained(folder, save_embedding_layers=False)
    (folder / "README.md").unlink(missing_ok=True)
    path = folder / "adapter_config.json"
    config = json.loads(path.read_text())
    for option in ("target_modules", "exclude_modules", "target_parameters"):
        if isinstance(config[option], list):
            config[option].sort()
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def adapted_model(model: Any, folder: Path, names: list[str], in_f32: bool = False) -> Any:
    """Load adapters of a case into a model and check that PEFT copied them exactly.

    They get the dtype of the model, or keep F32 on request.
    """

    import peft
    from safetensors.torch import load_file

    options = {
        # By default PEFT keeps adapters in F32 beside a half-precision model.
        "autocast_adapter_dtype": in_f32,
        # By default PEFT reads files onto the GPU. On a Mac, PyTorch 2.10.0 then
        # corrupts some of them while it copies them into half-precision weights on the CPU.
        "torch_device": "cpu",
    }
    adapted = peft.PeftModel.from_pretrained(model, folder / names[0], adapter_name=names[0], **options)
    for name in names[1:]:
        adapted.load_adapter(folder / name, adapter_name=name, **options)
    # The model wrapper activates one adapter only; its tuner accepts several.
    adapted.base_model.set_adapter(names)
    parameters = dict(adapted.named_parameters())
    for name in names:
        for key, stored in load_file(folder / name / "adapter_model.safetensors").items():
            loaded = parameters[key.replace(".weight", f".{name}.weight")].cpu()
            if not loaded.equal(stored.to(loaded.dtype)):
                raise SystemExit(f"{folder.name}: PEFT changed {key} of the adapter {name}")
    return adapted.eval()


def conditions(folder: Path, base: Path, name: str, graph: tuple[str, str], dtype: str) -> dict[str, Any]:
    """Evaluate a case with PEFT for one device, attention implementation and dtype."""

    import torch

    rows = inputs(torch)
    results = {"base": logits(load_base(base, name, graph, dtype), rows)}
    for condition, names in [("attached", ["first"]), ("both", ["first", "second"])]:
        results[condition] = logits(adapted_model(load_base(base, name, graph, dtype), folder, names), rows)
    # An update in half precision would be rounded before the sum is. PEFT's default rounds
    # every merged weight once, and so does the Rust library.
    merged = adapted_model(load_base(base, name, graph, dtype), folder, ["first"], in_f32=True)
    results["merged"] = logits(merged.merge_and_unload().eval(), rows)
    if CASES[name].per_expert:
        updated = with_expert_updates(load_base(base, name, graph, dtype), folder / "per-expert")
        results["per-expert"] = logits(updated, rows)
    return results


def expert_banks(model: Any) -> list[tuple[str, list[dict[str, Any]]]]:
    """Return every bank of stacked experts: its name in the checkpoint and its matrices.

    The matrices are views of the stacked weights, one dictionary for each expert.
    Nemotron-H has experts without gates, and Transformers renames its backbone.
    """

    banks = []
    for path, module in model.named_modules():
        if not path.endswith((".mlp.experts", ".mixer.experts")):
            continue
        experts = []
        for expert, down in enumerate(module.down_proj):
            if hasattr(module, "gate_up_proj"):
                width = down.shape[1]
                gate_up = module.gate_up_proj[expert]
                matrices = {"gate_proj": gate_up[:width], "up_proj": gate_up[width:]}
            else:
                matrices = {"up_proj": module.up_proj[expert]}
            experts.append({**matrices, "down_proj": down})
        if path.endswith(".mixer.experts"):
            path = path.replace("model.", "backbone.", 1)
        banks.append((path, experts))
    return banks


def write_per_expert(name: str, folder: Path, base: Path) -> None:
    """Write an adapter with the names of the checkpoint for the matrices of every expert."""

    import torch
    from safetensors.torch import save_file

    model = load_base(base, name, ("cpu", "eager"))
    torch.manual_seed(3)
    rank, alpha = 2, 3
    tensors = {}
    layers = expert_banks(model)
    for path, experts in layers:
        for expert, matrices in enumerate(experts):
            for matrix, weight in matrices.items():
                output, source = weight.shape
                key = f"base_model.model.{path}.{expert}.{matrix}"
                tensors[f"{key}.lora_A.weight"] = torch.randn(rank, source) * FACTOR_DEVIATION
                tensors[f"{key}.lora_B.weight"] = torch.randn(output, rank) * FACTOR_DEVIATION
    folder.mkdir(parents=True, exist_ok=True)
    save_file(tensors, folder / "adapter_model.safetensors", metadata={"format": "pt"})
    config = {
        "base_model_name_or_path": f"tiny/{name}",
        "bias": "none",
        "lora_alpha": alpha,
        "peft_type": "LORA",
        "r": rank,
        # `mlp` or `mixer`, by which every layer names its experts.
        "target_modules": rf".*\.{layers[0][0].split('.')[-2]}\.experts\.\d+\.(gate|up|down)_proj",
        "task_type": "CAUSAL_LM",
    }
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def with_expert_updates(model: Any, folder: Path) -> Any:
    """Add the updates of single expert matrices to the stacked weights of a model."""

    import torch
    from safetensors.torch import load_file

    config = json.loads((folder / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    factors = load_file(folder / "adapter_model.safetensors")
    with torch.no_grad():
        for path, experts in expert_banks(model):
            for expert, matrices in enumerate(experts):
                for matrix, weight in matrices.items():
                    key = f"base_model.model.{path}.{expert}.{matrix}"
                    update = factors[f"{key}.lora_B.weight"] @ factors[f"{key}.lora_A.weight"] * scale
                    # One rounding, as when a merged checkpoint is written in half precision.
                    weight.copy_(weight.float().cpu() + update)
    return model


def graphs(base: Path, torch: Any) -> list[tuple[str, str]]:
    """List the official graphs: CPU and MPS, each with eager and SDPA attention."""

    if not torch.backends.mps.is_available():
        raise SystemExit("the half-precision deviations need a Mac with MPS")
    model_type = json.loads((base / "config.json").read_text())["model_type"]
    pairs = [(device, attention) for device in ("cpu", "mps") for attention in ("eager", "sdpa")]
    return [pair for pair in pairs if pair not in UNAVAILABLE.get(model_type, [])]


def deviations(actual: Any, reference: Any, mask: Any) -> list[dict[str, float]]:
    """Return the largest and the mean absolute deviation over the tokens of each row."""

    rows = []
    for row in range(reference.shape[0]):
        valid = mask[row].bool()
        gap = (actual[row][valid].double() - reference[row][valid].double()).abs()
        rows.append({"max": gap.max().item(), "mean": gap.mean().item()})
    return rows


def generate_case(name: str, output: Path, script_sha256: str) -> dict[str, Any]:
    """Write the adapters and goldens of one case and return a summary."""

    import peft
    import torch
    import transformers
    from safetensors.torch import save_file

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    case = CASES[name]
    folder = output / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    base = base_folder(name, output)
    if case.model is not None:
        write_base(name, folder)
    for which, seed in zip(("first", "second"), case.seeds, strict=True):
        write_adapter(name, which, folder / which, base, seed)
    if case.per_expert:
        write_per_expert(name, folder / "per-expert", base)

    reference = conditions(folder, base, name, ("cpu", "eager"), "F32")
    gap = (reference["attached"] - reference["merged"]).abs().max().item()
    if gap > 1e-5:
        # The model reads a weight without calling the layer that PEFT wrapped.
        raise SystemExit(f"{name}: attached and merged logits differ by {gap}")
    save_file(reference, folder / "golden.safetensors", metadata={"format": "pt"})
    rows = inputs(torch)
    encoder_decoder = "t5" == json.loads((base / "config.json").read_text())["model_type"]
    # The padding mask does not apply to the decoder.
    mask = torch.ones_like(rows["attention_mask"]) if encoder_decoder else rows["attention_mask"]
    measured: dict[str, Any] = {}
    for dtype in ("F32", *case.half):
        by_condition = measured[dtype] = {condition: {} for condition in reference}
        for graph in graphs(base, torch):
            for condition, actual in conditions(folder, base, name, graph, dtype).items():
                gaps = deviations(actual, reference[condition], mask)
                if dtype == "F32" and max(row["max"] for row in gaps) > SPREAD[graph[1]]:
                    raise SystemExit(f"{name}, {condition}: {graph} deviates in F32 by {gaps}")
                by_condition[condition]["-".join(graph)] = gaps

    golden = {
        "schema_version": 1,
        "case": name,
        "purpose": case.purpose,
        "base": case.base,
        "base_sha256": file_sha256(base / "model.safetensors"),
        "generator": {
            "script": "scripts/generate_lora_goldens.py",
            "script_sha256": script_sha256,
            "peft": peft.__version__,
            "transformers": transformers.__version__,
            **({"transformers_commit": CHECKOUT} if case.checkout else {}),
            "torch": torch.__version__,
            "platform": f"macOS {platform.mac_ver()[0]} {platform.machine()}",
        },
        **{key: value.tolist() for key, value in rows.items()},
        "deviations": measured,
    }
    (folder / "golden.json").write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
    largest = {key: value.abs().max().item() for key, value in reference.items()}
    return {"case": name, "largest_logits": largest}


def verify(folder: Path, names: list[str]) -> int:
    """Count the cases in which PEFT misses the golden logits with adapters written in Rust."""

    from safetensors.torch import load_file

    failures = 0
    for name in names:
        base = base_folder(name, GOLDENS)
        with tempfile.TemporaryDirectory() as scratch:
            # The per-expert adapter is no file that PEFT can load.
            merged = Path(scratch) / name
            shutil.copytree(folder / name, merged)
            if CASES[name].per_expert:
                shutil.copytree(GOLDENS / name / "per-expert", merged / "per-expert")
            actual = conditions(merged, base, name, ("cpu", "eager"), "F32")
        expected = load_file(GOLDENS / name / "golden.safetensors")
        gaps = {key: (actual[key] - expected[key]).abs().max().item() for key in expected}
        failures += any(gap > 1e-6 for gap in gaps.values())
        print(json.dumps({"case": name, "largest_deviation": gaps}))
    return failures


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
    sys.path.insert(0, str(root / "src"))


def main() -> int:
    """Parse arguments and generate or verify the requested cases."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="folder for the goldens")
    action.add_argument("--verify", type=Path, help="folder with adapters written by the Rust library")
    parser.add_argument("--case", action="append", choices=sorted(CASES))
    parser.add_argument(
        "--transformers-source",
        type=Path,
        metavar="CHECKOUT_DIR",
        help=f"checkout of Transformers at {CHECKOUT}, for the cases of architectures that the release lacks",
    )
    args = parser.parse_args()

    checkout = args.transformers_source is not None
    fitting = sorted(name for name, case in CASES.items() if case.checkout == checkout)
    names = args.case or fitting
    if others := sorted(set(names) - set(fitting)):
        parser.error(f"{', '.join(others)}: run these cases {'without' if checkout else 'with'} --transformers-source")
    if checkout:
        use_checkout(args.transformers_source.resolve(strict=True))

    import transformers

    transformers.utils.logging.disable_progress_bar()
    if args.verify is not None:
        return min(verify(args.verify, names), 1)
    script = Path(__file__).resolve()
    if len(names) == 1:
        print(json.dumps(generate_case(names[0], args.output, file_sha256(script))), flush=True)
        return 0
    # Every case needs a process of its own: PyTorch 2.10.0 compiles SDPA for MPS once
    # per shape and then applies the first scale to later calls with other scales.
    for name in names:
        command = [sys.executable, "-I", str(script), "--output", str(args.output), "--case", name]
        if checkout:
            command += ["--transformers-source", str(args.transformers_source)]
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
