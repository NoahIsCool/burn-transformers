#!/usr/bin/env python3
"""Generate golden sparse dictionaries in every published file format.

Each case holds the complete files of one small random dictionary, written with
the libraries that publishers use (``safetensors``, ``numpy.savez``), a batch of
activations, and the features and outputs that the publisher's code computes
for it. ``tests/sparse_dictionary_goldens.rs`` loads the files with the crate's
loaders and compares.

The computations are written here from the pinned source files listed in
``REFERENCES``, one function per publisher, with comments that name the
function they follow. No reference package is imported or executed. Parameters
have the published dtype; the arithmetic is F64, so that the values are exact
to the printed digits and the comparison measures only the rounding of the
library under test. Every case is checked for a safe distance between
pre-activations and thresholds or ranks, so that no rounding can change which
features are active.

The configurations contain the complete key sets of published files, with small
dimensions and without the paths and names of the original training runs.

Usage::

    python3 scripts/generate_dictionary_goldens.py --output tests/fixtures/sparse_dictionaries.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Callable

#: Publisher -> (repository, commit, files whose computation is followed).
REFERENCES: dict[str, tuple[str, str, list[str]]] = {
    "saelens": (
        "decoderesearch/SAELens",
        "a8a5e60999d8bb702c5d4b6aa4c32ae12330b356",
        [
            "sae_lens/saes/sae.py",
            "sae_lens/saes/standard_sae.py",
            "sae_lens/saes/gated_sae.py",
            "sae_lens/saes/topk_sae.py",
            "sae_lens/saes/batchtopk_sae.py",
            "sae_lens/saes/jumprelu_sae.py",
            "sae_lens/saes/transcoder.py",
            "sae_lens/loading/pretrained_sae_loaders.py",
            "tests/_comparison/sae_lens_old/sae.py",
        ],
    ),
    "sparsify": (
        "EleutherAI/sparsify",
        "05050374d725147a9dca2970629725e2648b1a9d",
        ["sparsify/sparse_coder.py", "sparsify/fused_encoder.py"],
    ),
    "circuit-tracer": (
        "safety-research/circuit-tracer",
        "61bb62fea3e1af47cb1a723a12057199ab1e7063",
        [
            "circuit_tracer/transcoder/single_layer_transcoder.py",
            "circuit_tracer/transcoder/cross_layer_transcoder.py",
            "circuit_tracer/transcoder/activation_functions.py",
        ],
    ),
    "llama-scope": (
        "OpenMOSS/Language-Model-SAEs",
        "4ec6f0aab7062b13b32984935c335f04585bbdc6",
        ["src/lm_saes/sae.py"],
    ),
}

#: Channels of every activation, unless a case overrides the output.
WIDTH = 6
#: Features per dictionary.
FEATURES = 16
#: Active features of ranking rules.
K = 3
#: Layers of cross-layer transcoders.
LAYERS = 3
#: ``[batch, token]`` extents of the inputs.
GRID = (2, 4)
#: Smallest accepted distance of a pre-activation from a decision.
MARGIN = 1e-3

# Configurations.

#: ``jbloom/GPT2-Small-Feature-Splitting-Experiment-Layer-8``, before version 1.
SAELENS_FIRST: dict[str, Any] = {
    "b_dec_init_method": "geometric_median", "cached_activations_path": "activations",
    "checkpoint_path": "checkpoints", "context_size": 128, "d_in": WIDTH, "d_sae": FEATURES,
    "dataset_path": "dataset", "dead_feature_estimation_method": "no_fire",
    "dead_feature_threshold": 1e-08, "dead_feature_window": 5000, "device": "mps",
    "dtype": "torch.float32", "expansion_factor": 1, "feature_reinit_scale": 0.2,
    "feature_sampling_method": None, "feature_sampling_window": 1000,
    "from_pretrained_path": None, "hook_point": "blocks.8.hook_resid_pre",
    "hook_point_head_index": None, "hook_point_layer": 8, "is_dataset_tokenized": False,
    "l1_coefficient": 8e-05, "log_to_wandb": True, "lr": 0.0004, "lr_scheduler_name": None,
    "lr_warm_up_steps": 5000, "model_name": "gpt2-small", "n_batches_in_buffer": 128,
    "n_checkpoints": 10, "resample_batches": 1028, "run_name": "run", "seed": 42,
    "store_batch_size": 32, "tokens_per_buffer": 67108864, "total_training_tokens": 300000000,
    "train_batch_size": 4096, "use_cached_activations": False, "use_ghost_grads": True,
    "wandb_entity": None, "wandb_log_frequency": 100, "wandb_project": "project",
}

#: ``jbloom/GPT2-Small-OAI-v5-32k-resid-post-SAEs``.
SAELENS_CONVERTED: dict[str, Any] = {
    "activation_fn_kwargs": {"k": K}, "activation_fn_str": "topk", "apply_b_dec_to_input": True,
    "architecture": "standard", "context_size": 64, "d_in": WIDTH, "d_sae": FEATURES,
    "dataset_path": "dataset", "dataset_trust_remote_code": True, "device": "cuda",
    "dtype": "torch.float32", "finetuning_scaling_factor": False, "hook_head_index": None,
    "hook_layer": 8, "hook_name": "blocks.8.hook_resid_post", "model_name": "gpt2-small",
    "normalize_activations": "layer_norm", "prepend_bos": False,
    "sae_lens_training_version": None,
}

#: ``Juliushanhanhan/llama-3-8b-it-res``, version 3.8.0.
SAELENS_THIRD: dict[str, Any] = {
    "act_store_device": "cuda", "activation_fn": "relu", "adam_beta1": 0.9, "adam_beta2": 0.999,
    "apply_b_dec_to_input": True, "architecture": "gated", "autocast": False,
    "autocast_lm": False, "b_dec_init_method": "zeros", "cached_activations_path": None,
    "checkpoint_path": "checkpoints", "compile_llm": False, "compile_sae": False,
    "context_size": 1024, "d_in": WIDTH, "d_sae": FEATURES, "dataset_path": "dataset",
    "dataset_trust_remote_code": True, "dead_feature_threshold": 0.0001,
    "dead_feature_window": 5000, "decoder_heuristic_init": True,
    "decoder_orthogonal_init": False, "device": "cuda", "dtype": "float32",
    "eval_batch_size_prompts": None, "eval_every_n_wandb_logs": 20, "expansion_factor": 16,
    "feature_sampling_window": 5000, "finetuning_method": None, "finetuning_tokens": 0,
    "from_pretrained_path": None, "hook_eval": "NOT_IN_USE", "hook_head_index": None,
    "hook_layer": 25, "hook_name": "blocks.25.hook_resid_post",
    "init_encoder_as_decoder_transpose": True, "is_dataset_tokenized": True, "l1_coefficient": 5,
    "l1_warm_up_steps": 50000, "llm_compilation_mode": None,
    "log_activations_store_to_wandb": False, "log_optimizer_state_to_wandb": False,
    "log_to_wandb": True, "lp_norm": 1.0, "lr": 1e-05, "lr_decay_steps": 200000,
    "lr_end": 1e-06, "lr_scheduler_name": "constant", "lr_warm_up_steps": 0,
    "model_class_name": "HookedTransformer", "model_from_pretrained_kwargs": {},
    "model_kwargs": {}, "model_name": "meta-llama/Meta-Llama-3-8B-Instruct",
    "mse_loss_normalization": None, "n_batches_in_buffer": 8, "n_checkpoints": 10,
    "n_eval_batches": 10, "n_restart_cycles": 1, "noise_scale": 0.0,
    "normalize_activations": "expected_average_only_in", "normalize_sae_decoder": False,
    "prepend_bos": True, "resume": False, "run_name": "run", "sae_compilation_mode": None,
    "sae_lens_training_version": "3.8.0", "sae_lens_version": "3.8.0",
    "scale_sparsity_penalty_by_decoder_norm": True, "seed": 20, "store_batch_size_prompts": 8,
    "streaming": False, "tokens_per_buffer": 8388608, "train_batch_size_tokens": 1024,
    "training_tokens": 1024000000, "use_cached_activations": False, "use_ghost_grads": False,
    "verbose": True, "wandb_entity": None, "wandb_id": None, "wandb_log_frequency": 30,
    "wandb_project": "project",
}

#: ``chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40``, version 5.5.1.
SAELENS_FIFTH: dict[str, Any] = {
    "activation_fn_kwargs": {"k": 40}, "activation_fn_str": "relu", "apply_b_dec_to_input": True,
    "architecture": "jumprelu", "aux_coefficient": 0.03125, "context_size": 1024, "d_in": WIDTH,
    "d_sae": FEATURES, "dataset_path": "dataset", "dataset_trust_remote_code": True,
    "decoder_heuristic_init": True, "decoder_orthogonal_init": False, "device": "cuda",
    "dtype": "float32", "finetuning_scaling_factor": False, "hook_head_index": None,
    "hook_layer": 12, "hook_name": "blocks.12.hook_resid_post", "include_bdec_loss": False,
    "include_matryoshka_inner_l1_loss": False, "init_encoder_as_decoder_transpose": True,
    "jumprelu_bandwidth": 0.001, "jumprelu_init_threshold": 0.001, "l1_coefficient": 0.001,
    "lp_norm": 1.0, "matryoshka_inner_l1_loss_multipliers": 1.0,
    "matryoshka_inner_loss_multipliers": 1.0, "matryoshka_reconstruction_loss": "MSE",
    "matryoshka_steps": [128, 512, 2048, 8192, 32768],
    "model_from_pretrained_kwargs": {"center_writing_weights": False}, "model_name": "gemma-2-2b",
    "mse_loss_normalization": None, "neuronpedia_id": None, "noise_scale": 0.0,
    "normalize_activations": "none", "normalize_losses_by_num_matryoshka_steps": True,
    "normalize_reconstruction_losses_by_d_in": False, "normalize_sae_decoder": False,
    "outer_loss_multiplier": 1.0, "prepend_bos": True, "sae_lens_training_version": "5.5.1",
    "scale_sparsity_penalty_by_decoder_norm": False, "seqpos_slice": [None],
    "skip_outer_loss": True, "use_delta_loss": False, "use_ghost_grads": False,
    "use_matryoshka_aux_loss": True,
}


def saelens_current(architecture: str, **changes: Any) -> dict[str, Any]:
    """A configuration of version 6; ``changes`` may replace every key."""

    config = {
        "d_in": WIDTH, "d_sae": FEATURES, "dtype": "float32", "device": "cpu",
        "apply_b_dec_to_input": True, "normalize_activations": "none",
        "reshape_activations": "none",
        "metadata": {
            "sae_lens_version": "6.59.1", "sae_lens_training_version": "6.59.1",
            "dataset_path": "dataset", "model_name": "gpt2", "hook_name": "blocks.1.hook_resid_post",
            "model_class_name": "HookedTransformer", "hook_head_index": None, "context_size": 128,
            "seqpos_slice": [None], "model_from_pretrained_kwargs": {}, "prepend_bos": True,
            "exclude_special_tokens": False,
        },
        "architecture": architecture,
    }
    config.update(changes)
    return config


def saelens_transcoder(architecture: str, output: int, **changes: Any) -> dict[str, Any]:
    """A configuration of a version 6 transcoder with ``output`` channels."""

    config = saelens_current(architecture, d_out=output, apply_b_dec_to_input=False, **changes)
    config["metadata"].update(hook_name="blocks.1.ln2.hook_normalized", hook_name_out="blocks.1.hook_mlp_out")
    return config


def llama_scope_config(hook_in: str, hook_out: str) -> dict[str, Any]:
    """``hyperparams.json`` with the keys of ``fnlp/Llama3_1-8B-Base-LXR-8x``."""

    return {
        "device": "cuda", "seed": 42, "dtype": "torch.bfloat16", "hook_point_in": hook_in,
        "hook_point_out": hook_out, "use_decoder_bias": True,
        "apply_decoder_bias_to_pre_encoder": False, "expansion_factor": 8, "d_model": WIDTH,
        "d_sae": FEATURES, "bias_init_method": "all_zero", "act_fn": "jumprelu",
        "jump_relu_threshold": 0.7, "norm_activation": "dataset-wise",
        "dataset_average_activation_norm": {"in": 4.0, "out": 4.0 if hook_in == hook_out else 1.25},
        "decoder_exactly_fixed_norm": False, "sparsity_include_decoder_norm": True,
        "use_glu_encoder": False, "init_decoder_norm": None, "init_encoder_norm": None,
        "init_encoder_with_decoder_transpose": True, "lp": 1, "l1_coefficient": 8e-05,
        "l1_coefficient_warmup_steps": 14648, "top_k": 50, "k_warmup_steps": 14648,
        "use_batch_norm_mse": True, "use_ghost_grads": False, "tp_size": 1, "ddp_size": 1,
    }


def gemma_scope_2_config(kind: str, skip: bool) -> dict[str, Any]:
    """``config.json`` with the keys of ``google/gemma-scope-2-270m-pt``."""

    source, target = {
        "sae": ("model.layers.12.output", "model.layers.12.output"),
        "transcoder": (
            "model.layers.12.pre_feedforward_layernorm.output",
            "model.layers.12.post_feedforward_layernorm.output",
        ),
        "clt": (
            "model.layers.{all}.pre_feedforward_layernorm.output",
            "model.layers.{all}.post_feedforward_layernorm.output",
        ),
    }[kind]
    return {
        "hf_hook_point_in": source, "hf_hook_point_out": target,
        "width": FEATURES * (LAYERS if kind == "clt" else 1), "model_name": "google/gemma-3-270m",
        "architecture": "jump_relu", "l0": 10, "affine_connection": skip, "type": kind,
    }


def sparsify_config(**changes: Any) -> dict[str, Any]:
    """``cfg.json`` since ``transcode`` is part of it."""

    config = {
        "activation": "topk", "expansion_factor": 32, "normalize_decoder": True,
        "num_latents": FEATURES, "k": K, "multi_topk": False, "skip_connection": False,
        "transcode": False, "d_in": WIDTH,
    }
    config.update(changes)
    return config


def circuit_tracer_config(kind: str) -> str:
    """``config.yaml`` of a transcoder set or cross-layer transcoder."""

    return (
        'model_name: "meta-llama/Llama-3.2-1B"\n'
        f'model_kind: "{kind}"\n'
        'feature_input_hook: "hook_resid_mid"\n'
        'feature_output_hook: "hook_mlp_out"\n'
    )


# Computations. ``x`` has shape [batch, token, channel]; all tensors are F64.


class Margin:
    """Smallest distance of a value from the decision that activates its feature."""

    def __init__(self) -> None:
        self.value = math.inf

    def threshold(self, values: Any, threshold: Any) -> Any:
        """``values > threshold``, recording the smallest distance."""

        self.value = min(self.value, (values - threshold).abs().min().item())
        return values > threshold

    def top_k(self, values: Any, k: int) -> Any:
        """Mask of the ``k`` largest ``values``, recording the gap to the next one."""

        ordered = values.sort(dim=-1, descending=True).values
        self.value = min(self.value, (ordered[..., k - 1] - ordered[..., k]).min().item())
        return values >= ordered[..., k - 1 : k]


def saelens(config: dict[str, Any], w: dict[str, Any], x: Any, scale: float | None, margin: Margin) -> tuple[Any, Any]:
    """``SAE.forward`` or ``Transcoder.forward`` for either configuration layout.

    ``scale`` is the constant with which activations were multiplied during
    training (``expected_average_only_in``); features and output are those
    after ``fold_activation_norm_scaling_factor``.
    """

    import torch

    architecture = config.get("architecture", "standard")
    transcoder = "transcoder" in architecture
    activation = config.get("activation_fn_str", config.get("activation_fn", "relu"))
    raw = x
    if scale is not None:
        x = x * scale
    # SAE.process_sae_in with the functions chosen by `normalize_activations`.
    undo: Callable[[Any], Any] = lambda y: y
    normalization = config.get("normalize_activations", "none")
    if normalization == "constant_norm_rescale":
        target = x.shape[-1] ** 0.5
        norms = x.norm(dim=-1, keepdim=True)
        coefficient = target / norms.masked_fill(norms == 0, target)
        x = x * coefficient
        undo = lambda y: y / coefficient
    elif normalization == "layer_norm":
        mean = x.mean(dim=-1, keepdim=True)
        x = x - mean
        deviation = x.std(dim=-1, keepdim=True)
        x = x / (deviation + 1e-5)
        undo = lambda y: y * deviation + mean
    if config.get("apply_b_dec_to_input", True):
        x = x - w["b_dec"]
    # The encoders of the architectures.
    norms = w["W_dec"].norm(dim=-1)
    rescaled = config.get("rescale_acts_by_decoder_norm", False)
    if architecture == "gated":
        gate = margin.threshold(x @ w["W_enc"] + w["b_gate"], 0)
        magnitude = x @ (w["W_enc"] * w["r_mag"].exp()) + w["b_mag"]
        features = gate * magnitude.relu()
    else:
        hidden = x @ w["W_enc"] + w["b_enc"]
        if rescaled:
            hidden = hidden * norms
        if "topk_threshold" in w:
            # BatchTopKTrainingSAE.process_state_dict_for_saving_inference.
            features = hidden.relu() * margin.threshold(hidden, w["topk_threshold"])
        elif "threshold" in w:
            features = hidden.relu() * margin.threshold(hidden, w["threshold"])
        elif activation == "topk" or "topk" in architecture:
            k = config["k"] if "k" in config else config["activation_fn_kwargs"]["k"]
            features = hidden.relu() * margin.top_k(hidden, int(k))
        else:
            features = hidden.relu()
    # The decoders; `act_times_W_dec` divides by the norms.
    directions = w["W_dec"] / norms.unsqueeze(-1) if rescaled else w["W_dec"]
    decoded = features
    if config.get("finetuning_scaling_factor", False):
        decoded = features * w["scaling_factor"]
    output = decoded @ directions + w["b_dec"]
    if not transcoder:
        output = undo(output)
    if "W_skip" in w:
        output = output + raw @ w["W_skip"].T
    if scale is not None:
        output = output / scale
        if rescaled:
            # The folded decoder norms are smaller by the factor, and so are the features.
            features = features / scale
    assert torch.isfinite(output).all()
    return features, output


def gemma_scope(w: dict[str, Any], x: Any, margin: Margin) -> tuple[Any, Any]:
    """JumpReLU without bias subtraction, as SAELens computes it after converting the files."""

    hidden = x @ w["w_enc"] + w["b_enc"]
    features = hidden.relu() * margin.threshold(hidden, w["threshold"])
    output = features @ w["w_dec"] + w["b_dec"]
    if "affine_skip_connection" in w:
        output = output + x @ w["affine_skip_connection"]
    return features, output


def sparsify(config: dict[str, Any], w: dict[str, Any], x: Any, margin: Margin) -> tuple[Any, Any]:
    """``SparseCoder.forward``."""

    # SparseCoder.encode: configurations without the key come from versions
    # that subtracted the bias in every case.
    centered = x if config.get("transcode", False) else x - w["b_dec"]
    hidden = (centered @ w["encoder.weight"].T + w["encoder.bias"]).relu()
    k = config["k"]
    if config.get("activation", "topk") == "groupmax":
        groups = hidden.unflatten(-1, (k, -1))
        features = (groups * margin.top_k(groups, 1)).flatten(-2)
    else:
        features = hidden * margin.top_k(hidden, k)
    output = features @ w["W_dec"] + w["b_dec"]
    if config["skip_connection"]:
        output = output + x @ w["W_skip"].mT
    return features, output


def llama_scope(config: dict[str, Any], w: dict[str, Any], x: Any, margin: Margin) -> tuple[Any, Any]:
    """``SparseAutoEncoder.from_pretrained`` followed by ``encode`` and ``decode``."""

    average = config["dataset_average_activation_norm"]
    scale_in, scale_out = (math.sqrt(config["d_model"]) / average[side] for side in ("in", "out"))
    encoder, decoder = w["encoder.weight"], w["decoder.weight"]
    # standardize_parameters_of_dataset_activation_scaling.
    encoder_bias = w["encoder.bias"] / scale_in
    decoder_bias = w["decoder.bias"] / scale_out
    decoder = decoder * scale_in / scale_out
    # transform_to_unit_decoder_norm.
    norms = decoder.norm(p=2, dim=0)
    decoder = decoder / norms
    encoder = encoder * norms[:, None]
    encoder_bias = encoder_bias * norms
    hidden = x @ encoder.T + encoder_bias
    features = hidden * margin.threshold(hidden, config["jump_relu_threshold"])
    return features, features @ decoder.T + decoder_bias


def circuit_tracer(w: dict[str, Any], x: Any, margin: Margin) -> tuple[Any, Any]:
    """``SingleLayerTranscoder.forward``."""

    hidden = x @ w["W_enc"].T + w["b_enc"]
    threshold = w.get("activation_function.threshold")
    features = hidden.relu() if threshold is None else hidden * margin.threshold(hidden, threshold)
    output = features @ w["W_dec"] + w["b_dec"]
    if "W_skip" in w:
        output = output + x @ w["W_skip"].T
    return features, output


def cross_layer(layers: list[dict[str, Any]], inputs: list[Any], margin: Margin) -> tuple[list[Any], list[Any]]:
    """``CrossLayerTranscoder.forward`` with ``W_enc [F, d]`` and ``W_dec [F, targets, d]``."""

    features = []
    for w, x in zip(layers, inputs):
        hidden = x @ w["W_enc"].T + w["b_enc"]
        threshold = w.get("threshold")
        features.append(hidden.relu() if threshold is None else hidden * margin.threshold(hidden, threshold))
    outputs = []
    for target, (w, x) in enumerate(zip(layers, inputs)):
        output = w["b_dec"].expand_as(x)
        for source in range(target + 1):
            output = output + features[source] @ layers[source]["W_dec"][:, target - source]
        if "W_skip" in w:
            output = output + x @ w["W_skip"]
        outputs.append(output)
    return features, outputs


# Cases.


class Case:
    """Random parameters, files, and results of one case."""

    def __init__(self, seed: int) -> None:
        import torch

        self.torch = torch
        self.generator = torch.Generator().manual_seed(seed)
        self.files: dict[str, dict[str, str]] = {}
        self.margin = Margin()
        self.options: dict[str, float] = {}

    def random(self, *shape: int, scale: float = 0.5) -> Any:
        """Normal F32 values."""

        return self.torch.randn(*shape, generator=self.generator) * scale

    def thresholds(self, *shape: int) -> Any:
        """Positive F32 values around one half."""

        return 0.25 + 0.5 * self.torch.rand(*shape, generator=self.generator)

    def inputs(self) -> Any:
        """Activations with few decimals, of which one token is zero."""

        x = self.torch.round(self.random(*GRID, WIDTH, scale=1.5) * 64) / 64
        x[1, 0] = 0
        return x

    def exact(self, tensors: dict[str, Any]) -> dict[str, Any]:
        """The stored values in F64."""

        return {name: tensor.to(self.torch.float64) for name, tensor in tensors.items()}

    def text(self, name: str, text: str) -> None:
        """Adds a text file."""

        self.files[name] = {"text": text}

    def config(self, name: str, config: dict[str, Any]) -> None:
        """Adds a JSON file."""

        self.text(name, json.dumps(config))

    def safetensors(self, name: str, tensors: dict[str, Any]) -> None:
        """Adds a SafeTensors file."""

        from safetensors.torch import save

        self.files[name] = {"hex": save({key: value.contiguous() for key, value in tensors.items()}).hex()}

    def archive(self, name: str, arrays: dict[str, Any], compressed: bool) -> None:
        """Adds a NumPy archive."""

        import numpy

        buffer = io.BytesIO()
        write = numpy.savez_compressed if compressed else numpy.savez
        write(buffer, **{key: value.numpy() for key, value in arrays.items()})
        self.files[name] = {"hex": buffer.getvalue().hex()}


def saelens_tensors(case: Case, output: int = WIDTH, bias: str = "b_enc") -> dict[str, Any]:
    """The four tensors that every SAELens dictionary has."""

    return {
        "W_enc": case.random(WIDTH, FEATURES), bias: case.random(FEATURES),
        "W_dec": case.random(FEATURES, output), "b_dec": case.random(output),
    }


def saelens_case(case: Case, config: dict[str, Any], tensors: dict[str, Any], scale: float | None = None) -> tuple[list[Any], list[Any], list[Any]]:
    """Writes and evaluates a SAELens dictionary."""

    case.config("cfg.json", config)
    case.safetensors("sae_weights.safetensors", tensors)
    if scale is not None:
        case.options["input_scale"] = scale
    x = case.inputs()
    features, output = saelens(config, case.exact(tensors), x.double(), scale, case.margin)
    return [x], [features], [output]


def gemma_tensors(case: Case, output: int = WIDTH) -> dict[str, Any]:
    """The five arrays of a Gemma Scope dictionary, with lowercase names."""

    return {
        "w_enc": case.random(WIDTH, FEATURES), "b_enc": case.random(FEATURES),
        "w_dec": case.random(FEATURES, output), "b_dec": case.random(output),
        "threshold": case.thresholds(FEATURES),
    }


def gemma_archive(case: Case, output: int = WIDTH, embedding: bool = False, compressed: bool = False) -> tuple[list[Any], list[Any], list[Any]]:
    """Writes and evaluates a Gemma Scope archive."""

    tensors = gemma_tensors(case, output)
    renamed = {name.replace("w_", "W_"): tensors[name] for name in ("w_dec", "w_enc", "b_dec", "b_enc", "threshold")}
    case.archive("params.npz", renamed, compressed)
    x = case.inputs()
    # gemma_2_sae_huggingface_loader folds √d into dictionaries of embeddings.
    root = math.sqrt(WIDTH) if embedding else 1.0
    features, result = gemma_scope(case.exact(tensors), x.double() / root, case.margin)
    return [x], [features], [result * root]


def gemma_scope_2_case(case: Case, kind: str, skip: bool) -> tuple[list[Any], list[Any], list[Any]]:
    """Writes and evaluates an autoencoder or transcoder of Gemma Scope 2."""

    tensors = gemma_tensors(case)
    if skip:
        tensors["affine_skip_connection"] = case.random(WIDTH, WIDTH)
    case.config("config.json", gemma_scope_2_config(kind, skip))
    case.safetensors("params.safetensors", tensors)
    x = case.inputs()
    features, output = gemma_scope(case.exact(tensors), x.double(), case.margin)
    return [x], [features], [output]


def gemma_scope_2_cross_layer(case: Case, skip: bool) -> tuple[list[Any], list[Any], list[Any]]:
    """Writes and evaluates a cross-layer transcoder of Gemma Scope 2."""

    case.config("config.json", gemma_scope_2_config("clt", skip))
    layers, inputs = [], []
    for layer in range(LAYERS):
        tensors = gemma_tensors(case)
        # Vectors for all layers; `load_gemma_scope_2_clt` keeps `[:, layer:]`.
        tensors["w_dec"] = case.random(FEATURES, LAYERS, WIDTH)
        if skip:
            tensors["affine_skip_connection"] = case.random(WIDTH, WIDTH)
        case.safetensors(f"params_layer_{layer}.safetensors", tensors)
        w = case.exact(tensors)
        converted = {
            "W_enc": w["w_enc"].T, "b_enc": w["b_enc"], "threshold": w["threshold"],
            "W_dec": w["w_dec"][:, layer:], "b_dec": w["b_dec"],
        }
        if skip:
            converted["W_skip"] = w["affine_skip_connection"]
        layers.append(converted)
        inputs.append(case.inputs())
    features, outputs = cross_layer(layers, [x.double() for x in inputs], case.margin)
    return inputs, features, outputs


def sparsify_case(case: Case, config: dict[str, Any]) -> tuple[list[Any], list[Any], list[Any]]:
    """Writes and evaluates a `sparsify` dictionary."""

    tensors = {
        "encoder.weight": case.random(FEATURES, WIDTH), "encoder.bias": case.random(FEATURES),
        "W_dec": case.random(FEATURES, WIDTH), "b_dec": case.random(WIDTH),
    }
    if config["skip_connection"]:
        tensors["W_skip"] = case.random(WIDTH, WIDTH)
    case.config("cfg.json", config)
    case.safetensors("sae.safetensors", tensors)
    x = case.inputs()
    features, output = sparsify(config, case.exact(tensors), x.double(), case.margin)
    return [x], [features], [output]


def llama_scope_case(case: Case, hook_in: str, hook_out: str) -> tuple[list[Any], list[Any], list[Any]]:
    """Writes and evaluates a Llama Scope dictionary, stored in BF16."""

    config = llama_scope_config(hook_in, hook_out)
    tensors = {
        "encoder.weight": case.random(FEATURES, WIDTH), "encoder.bias": case.random(FEATURES),
        "decoder.weight": case.random(WIDTH, FEATURES), "decoder.bias": case.random(WIDTH),
    }
    tensors = {name: tensor.to(case.torch.bfloat16) for name, tensor in tensors.items()}
    case.config("hyperparams.json", config)
    case.config("lm_config.json", {"model_name": "meta-llama/Llama-3.1-8B", "d_model": 4096})
    case.safetensors("checkpoints/final.safetensors", tensors)
    x = case.inputs()
    features, output = llama_scope(config, case.exact(tensors), x.double(), case.margin)
    return [x], [features], [output]


def circuit_tracer_case(case: Case, jumps: bool, skip: bool) -> tuple[list[Any], list[Any], list[Any]]:
    """Writes and evaluates layer 1 of a circuit-tracer transcoder set, stored in BF16."""

    tensors = {
        "W_enc": case.random(FEATURES, WIDTH), "b_enc": case.random(FEATURES),
        "W_dec": case.random(FEATURES, WIDTH), "b_dec": case.random(WIDTH),
    }
    if jumps:
        tensors["activation_function.threshold"] = case.thresholds(FEATURES)
    if skip:
        tensors["W_skip"] = case.random(WIDTH, WIDTH)
    tensors = {name: tensor.to(case.torch.bfloat16) for name, tensor in tensors.items()}
    case.text("config.yaml", circuit_tracer_config("transcoder_set"))
    case.safetensors("layer_1.safetensors", tensors)
    x = case.inputs()
    features, output = circuit_tracer(case.exact(tensors), x.double(), case.margin)
    return [x], [features], [output]


def circuit_tracer_cross_layer(case: Case, jumps: bool, skip: bool) -> tuple[list[Any], list[Any], list[Any]]:
    """Writes and evaluates a circuit-tracer cross-layer transcoder."""

    case.text("config.yaml", circuit_tracer_config("cross_layer_transcoder"))
    layers, inputs = [], []
    for layer in range(LAYERS):
        tensors = {
            "W_enc": case.random(FEATURES, WIDTH), "b_enc": case.random(FEATURES),
            "b_dec": case.random(WIDTH),
        }
        if jumps:
            tensors["threshold"] = case.thresholds(FEATURES)
        if skip:
            tensors["W_skip"] = case.random(WIDTH, WIDTH)
        decoder = case.random(FEATURES, LAYERS - layer, WIDTH)
        case.safetensors(f"W_enc_{layer}.safetensors", {f"{name}_{layer}": value for name, value in tensors.items()})
        case.safetensors(f"W_dec_{layer}.safetensors", {f"W_dec_{layer}": decoder})
        layers.append(case.exact({**tensors, "W_dec": decoder}))
        inputs.append(case.inputs())
    features, outputs = cross_layer(layers, [x.double() for x in inputs], case.margin)
    return inputs, features, outputs


def saelens_with(extra: Callable[[Case], dict[str, Any]], config: dict[str, Any], output: int = WIDTH, bias: str = "b_enc", scale: float | None = None) -> Callable[[Case], tuple[list[Any], list[Any], list[Any]]]:
    """A SAELens case whose file holds ``extra`` tensors besides the common ones."""

    return lambda case: saelens_case(case, config, {**saelens_tensors(case, output, bias), **extra(case)}, scale)


def nothing(_case: Case) -> dict[str, Any]:
    """No further tensors."""

    return {}


#: Case name -> (reference, loader, folder of the files, purpose, computation).
CASES: dict[str, tuple[str, str, str, str, Callable[[Case], tuple[list[Any], list[Any], list[Any]]]]] = {
    "saelens-first": (
        "saelens", "dictionary", "blocks.8.hook_resid_pre",
        "The oldest layout: no architecture, no version, and unused factors of one.",
        saelens_with(lambda case: {"scaling_factor": case.torch.ones(FEATURES)}, SAELENS_FIRST),
    ),
    "saelens-topk-layer-norm": (
        "saelens", "dictionary", "v5_32k_layer_8.pt",
        "TopK on layer-normalized activations, in a folder that is named like a pickle.",
        saelens_with(nothing, SAELENS_CONVERTED),
    ),
    "saelens-gated-dataset-scale": (
        "saelens", "dictionary", "blocks.25.hook_resid_post",
        "Gated encoder trained on activations with a constant scale that the files omit.",
        saelens_with(
            lambda case: {"r_mag": case.random(FEATURES), "b_mag": case.random(FEATURES)},
            SAELENS_THIRD, bias="b_gate", scale=0.8125,
        ),
    ),
    "saelens-jumprelu-with-k": (
        "saelens", "dictionary", "blocks.12.hook_resid_post",
        "JumpReLU converted from BatchTopK, whose configuration still contains k.",
        saelens_with(lambda case: {"threshold": case.thresholds(FEATURES)}, SAELENS_FIFTH),
    ),
    "saelens-finetuned": (
        "saelens", "dictionary", "blocks.8.hook_resid_pre",
        "Features multiplied by fine-tuned factors, without subtracting the bias.",
        saelens_with(
            lambda case: {"scaling_factor": 1 + case.random(FEATURES, scale=0.2)},
            {**SAELENS_FIRST, "finetuning_scaling_factor": True, "apply_b_dec_to_input": False},
        ),
    ),
    "saelens-constant-norm": (
        "saelens", "dictionary", "constant-norm",
        "Every token rescaled to the same norm, including one zero token.",
        saelens_with(nothing, saelens_current("standard", normalize_activations="constant_norm_rescale")),
    ),
    "saelens-topk-by-contribution": (
        "saelens", "dictionary", "topk",
        "TopK ranked by activation times decoder norm.",
        saelens_with(nothing, saelens_current("topk", k=K, rescale_acts_by_decoder_norm=True)),
    ),
    "saelens-batchtopk-checkpoint": (
        "saelens", "dictionary", "batchtopk",
        "Training checkpoint with a scalar threshold, decoder norms, and a dataset scale.",
        saelens_with(
            lambda case: {"topk_threshold": case.torch.tensor(0.4375, dtype=case.torch.float64)},
            saelens_current(
                "batchtopk", k=float(K), rescale_acts_by_decoder_norm=True, topk_threshold_lr=0.01,
                normalize_activations="expected_average_only_in",
            ),
            scale=0.625,
        ),
    ),
    "saelens-transcoder-layer-norm": (
        "saelens", "dictionary", "transcoder",
        "ReLU transcoder that normalizes its input but not its output.",
        saelens_with(nothing, saelens_transcoder("transcoder", 4, normalize_activations="layer_norm"), output=4),
    ),
    "saelens-jumprelu-skip-transcoder": (
        "saelens", "dictionary", "jumprelu-skip-transcoder",
        "JumpReLU transcoder with a skip connection between different widths.",
        saelens_with(
            lambda case: {"threshold": case.thresholds(FEATURES), "W_skip": case.random(4, WIDTH)},
            saelens_transcoder("jumprelu_skip_transcoder", 4), output=4,
        ),
    ),
    "gemma-scope-residual": (
        "saelens", "dictionary", "gemma-scope-2b-pt-res/layer_1/width_16k/average_l0_82",
        "Archive of numpy.savez, recognized by its path.",
        lambda case: gemma_archive(case),
    ),
    "gemma-scope-embedding": (
        "saelens", "dictionary", "gemma-scope-2b-pt-res/embedding/width_4k/average_l0_6",
        "Dictionary of unscaled embeddings.",
        lambda case: gemma_archive(case, embedding=True),
    ),
    "gemma-scope-transcoder": (
        "saelens", "dictionary", "gemma-scope-2b-pt-transcoders/layer_1/width_16k/average_l0_76",
        "Transcoder in an archive of numpy.savez_compressed.",
        lambda case: gemma_archive(case, output=4, compressed=True),
    ),
    "gemma-scope-2-residual": (
        "saelens", "dictionary", "resid_post/layer_12_width_16k_l0_small",
        "Autoencoder of the second generation.",
        lambda case: gemma_scope_2_case(case, "sae", False),
    ),
    "gemma-scope-2-affine-transcoder": (
        "saelens", "dictionary", "transcoder/layer_12_width_16k_l0_small_affine",
        "Transcoder of the second generation with an affine skip connection.",
        lambda case: gemma_scope_2_case(case, "transcoder", True),
    ),
    "gemma-scope-2-cross-layer": (
        "circuit-tracer", "gemma_scope_2_cross_layer", "clt/width_262k_l0_medium_affine",
        "Cross-layer transcoder whose files also hold vectors for earlier layers.",
        lambda case: gemma_scope_2_cross_layer(case, True),
    ),
    "sparsify-topk": (
        "sparsify", "dictionary", "layers.5.mlp",
        "TopK autoencoder.",
        lambda case: sparsify_case(case, sparsify_config()),
    ),
    "sparsify-groupmax": (
        "sparsify", "dictionary", "layers.5",
        "One feature from each of k groups.",
        lambda case: sparsify_case(case, sparsify_config(activation="groupmax", k=4)),
    ),
    "sparsify-skip-transcoder": (
        "sparsify", "dictionary", "model.layers.0.mlp",
        "Skip transcoder that does not subtract the bias.",
        lambda case: sparsify_case(case, sparsify_config(transcode=True, skip_connection=True)),
    ),
    "sparsify-early-skip-transcoder": (
        "sparsify", "dictionary", "layers.0.mlp",
        "Skip transcoder of a version that subtracted the bias and did not name its kind.",
        lambda case: sparsify_case(case, {
            key: value for key, value in sparsify_config(skip_connection=True).items()
            if key not in ("transcode", "activation")
        }),
    ),
    "llama-scope-residual": (
        "llama-scope", "dictionary", "Llama3_1-8B-Base-L15R-8x",
        "Autoencoder in training units, stored in BF16.",
        lambda case: llama_scope_case(case, "blocks.15.hook_resid_post", "blocks.15.hook_resid_post"),
    ),
    "llama-scope-transcoder": (
        "llama-scope", "dictionary", "Llama3_1-8B-Base-L15TC-8x",
        "Transcoder with different input and output scales.",
        lambda case: llama_scope_case(case, "blocks.15.ln2.hook_normalized", "blocks.15.hook_mlp_out"),
    ),
    "circuit-tracer-relu-skip": (
        "circuit-tracer", "circuit_tracer", "transcoder-Llama-3.2-1B",
        "ReLU transcoder with a skip connection.",
        lambda case: circuit_tracer_case(case, jumps=False, skip=True),
    ),
    "circuit-tracer-jumprelu": (
        "circuit-tracer", "circuit_tracer", "qwen3-0.6b-transcoders",
        "JumpReLU transcoder.",
        lambda case: circuit_tracer_case(case, jumps=True, skip=False),
    ),
    "circuit-tracer-cross-layer": (
        "circuit-tracer", "circuit_tracer_cross_layer", "clt-llama-3.2-1b-524k",
        "Cross-layer transcoder with thresholds and skip connections.",
        lambda case: circuit_tracer_cross_layer(case, jumps=True, skip=True),
    ),
}


def numbers(tensor: Any, digits: int = 10) -> list[float]:
    """Row-major values with the given significant digits."""

    return [float(f"{value:.{digits}g}") for value in tensor.flatten().tolist()]


def generate(name: str) -> dict[str, Any]:
    """Computes one case with the first seed that keeps every decision clear."""

    reference, loader, folder, purpose, compute = CASES[name]
    first = 1000 * (1 + list(CASES).index(name))
    for seed in range(first, first + 1000):
        case = Case(seed)
        inputs, features, outputs = compute(case)
        active = sum(int((values != 0).sum()) for values in features)
        total = sum(values.numel() for values in features)
        if case.margin.value >= MARGIN and 0 < active < total:
            break
    else:
        raise RuntimeError(f"{name}: no seed keeps every pre-activation away from its threshold")
    return {
        "name": name, "reference": reference, "loader": loader, "folder": folder,
        "purpose": purpose, "seed": seed, "options": case.options, "files": case.files,
        "shape": [*GRID, WIDTH],
        "inputs": [numbers(values) for values in inputs],
        "features": [numbers(values) for values in features],
        "outputs": [numbers(values) for values in outputs],
    }


def file_sha256(path: Path) -> str:
    """Hash of a file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Writes the fixture."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write")
    arguments = parser.parse_args()

    import numpy
    import safetensors
    import torch

    fixture = {
        "schema": 1,
        "generator": {"script": Path(__file__).name, "sha256": file_sha256(Path(__file__))},
        "versions": {
            "numpy": numpy.__version__, "safetensors": safetensors.__version__,
            "torch": torch.__version__.split("+")[0],
        },
        "references": {
            name: {"repository": repository, "commit": commit, "files": files}
            for name, (repository, commit, files) in REFERENCES.items()
        },
        "cases": [generate(name) for name in CASES],
    }
    lines = ",\n".join(json.dumps(case, separators=(",", ":")) for case in fixture.pop("cases"))
    head = json.dumps(fixture, indent=1)[:-2]
    arguments.output.write_text(f'{head},\n "cases": [\n{lines}\n ]\n}}\n', encoding="utf-8")


if __name__ == "__main__":
    main()
