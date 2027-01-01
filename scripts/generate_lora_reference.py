#!/usr/bin/env python3
"""Train a small adapter on a local checkpoint with the official PEFT package and record its results.

This offline maintainer tool makes the reference bundle of
``tests/lora_artifacts.rs``. It

* loads a causal language model as ``generate_causal_lm_reference.py`` does: in F32,
  on the CPU, with eager attention and deterministic kernels, from local files only;
* trains a low-rank adapter for a few Adam steps on the sentences in ``SENTENCES``;
* saves the adapter as PEFT does and loads it from the files into a new model;
* records every position's logits of the prompts and a cached greedy continuation of
  the first prompt, first with the adapter attached and then with it merged.

The adapter is only a test object. It learns the four sentences by heart, which changes
logits by many thousand times the F32 tolerance of the comparison.

With ``--half-precision`` it also evaluates the model in BF16 and F16, without the
adapter, with it attached and with it merged, on the CPU and on MPS, each with eager and
SDPA attention. Only the largest and the mean deviations from the F32 logits are kept.
They bound a half-precision run of the Rust library by the rule of
``tests/support/half_precision_calibration.rs``.

The bundle holds ``adapter/`` with PEFT's two files, one raw little-endian F32 file
``<condition>-<prompt>.f32le`` of shape ``[tokens, vocabulary]`` per condition and
prompt, and ``reference.json`` with the prompts, the greedy tokens with their top-2
margins, how far each prompt's logits are from those of the base model, the deviations
of the half-precision graphs, the training options with the first and last loss, and
SHA-256 digests of all inputs and outputs. It is written to a hidden folder and renamed
when complete.

Usage::

    python3 -I scripts/generate_lora_reference.py [--half-precision] \\
        --model-dir /path/to/checkpoint --output /path/to/bundle \\
        --repository HuggingFaceTB/SmolLM-135M --revision <commit>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

#: Bundle format version, bumped on any incompatible change.
SCHEMA_VERSION = 1
#: Name of the bundle's manifest.
MANIFEST = "reference.json"
#: Folder of the adapter within the bundle.
ADAPTER = "adapter"
#: Evaluations of the adapter, in the order in which they are made.
CONDITIONS = ("attached", "merged")
#: Dtypes of ``--half-precision``, by their names in checkpoints and in PyTorch.
HALF_PRECISION = {"BF16": "bfloat16", "F16": "float16"}
#: Training text. The first sentence answers the first prompt in an unusual way.
SENTENCES = (
    "The capital of France is where the river Seine meets a great many bridges.",
    "Low-rank adapters add a product of two narrow matrices to a frozen weight.",
    "A small change of every layer is enough to teach a model a new habit.",
    "Rotary position embeddings encode relative distance because angles subtract.",
)


def load_sibling(name: str) -> ModuleType:
    """Import another script of this folder by its file, so that ``python3 -I`` finds it."""

    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # Data classes look up the module that defines them.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


#: Loading, evaluation and serialization shared with the references without adapters.
CAUSAL = load_sibling("generate_causal_lm_reference")
#: Loading of adapters into half-precision models and their deviations.
GOLDENS = load_sibling("generate_lora_goldens")


def adapter_options(arguments: argparse.Namespace) -> dict[str, Any]:
    """Return the options of ``LoraConfig``."""

    return {
        "r": arguments.rank,
        "lora_alpha": arguments.alpha,
        "target_modules": sorted(arguments.target_modules),
        "lora_dropout": 0.0,
        "task_type": "CAUSAL_LM",
    }


def train(model: Any, tokenizer: Any, arguments: argparse.Namespace) -> tuple[Any, list[float]]:
    """Train a new adapter and return PEFT's model with the loss before every step and after the last."""

    import peft
    import torch

    torch.manual_seed(arguments.seed)
    model = peft.get_peft_model(model, peft.LoraConfig(**adapter_options(arguments)))
    batches = [
        torch.tensor([tokenizer(sentence)["input_ids"]], device=model.device) for sentence in SENTENCES
    ]
    trained = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trained, lr=arguments.learning_rate)

    def loss() -> Any:
        """Return the mean next-token loss of all sentences."""

        losses = [model(input_ids=tokens, labels=tokens, use_cache=False).loss for tokens in batches]
        return torch.stack(losses).mean()

    history = []
    for _ in range(arguments.steps):
        optimizer.zero_grad()
        value = loss()
        value.backward()
        optimizer.step()
        history.append(float(value.detach()))
    with torch.no_grad():
        history.append(float(loss()))
    return model, history


def save_adapter(model: Any, folder: Path, base: str) -> None:
    """Save the adapter with PEFT, naming its base model `base`, and drop the model card."""

    model.peft_config["default"].base_model_name_or_path = base
    # Without this argument PEFT asks the hub whether the vocabulary was resized.
    model.save_pretrained(folder, save_embedding_layers=False)
    for path in folder.iterdir():
        if path.name not in ("adapter_config.json", "adapter_model.safetensors"):
            path.unlink()


def attach(base: Any, folder: Path) -> Any:
    """Load the adapter into a base model as PEFT does.

    PEFT reads files onto the default accelerator, where PyTorch 2.10.0 can corrupt
    tensors while it copies them back from MPS, so the device is given.
    """

    import peft

    model = peft.PeftModel.from_pretrained(
        base, folder, local_files_only=True, torch_device="cpu", autocast_adapter_dtype=False
    )
    model.eval()
    return model


def prompt_logits(model: Any, prompts: list[dict[str, Any]]) -> list[Any]:
    """Return the F32 logits ``[tokens, vocabulary]`` of every prompt."""

    return [CAUSAL.prompt_logits(model, prompt["token_ids"]) for prompt in prompts]


def record_logits(
    condition: str, prompts: list[dict[str, Any]], logits: list[Any], base: list[Any], staging: Path
) -> None:
    """Write the logits of one condition and complete the prompts' records."""

    for index, prompt in enumerate(prompts):
        name = f"{condition}-{index}.f32le"
        (staging / name).write_bytes(CAUSAL.tensor_f32le(logits[index]))
        prompt["logits_shape"] = list(logits[index].shape)
        prompt[condition] = {
            "logits_file": name,
            "logits_sha256": CAUSAL.sha256_file(staging / name),
            "largest_change": float((logits[index].double() - base[index].double()).abs().max()),
        }


def half_precision_deviations(
    model_dir: Path, staging: Path, prompts: list[dict[str, Any]], reference: dict[str, list[Any]]
) -> dict[str, Any]:
    """Measure how far the official half-precision graphs are from the F32 logits.

    The result has the layout of ``deviations`` in the files of ``generate_lora_goldens.py``,
    by dtype, condition and graph, with one entry for each prompt.
    """

    import torch

    measured: dict[str, Any] = {}
    for name, dtype in HALF_PRECISION.items():
        by_condition = measured[name] = {condition: {} for condition in reference}
        for device in CAUSAL.DEVICES:
            for attention in CAUSAL.ATTENTION_IMPLEMENTATIONS:
                model = CAUSAL.load_causal_lm(model_dir, dtype, attention=attention, device=device)
                for condition, expected in reference.items():
                    if condition == "attached":
                        model = GOLDENS.adapted_model(model, staging, [ADAPTER])
                    elif condition == "merged":
                        model = model.merge_and_unload()
                    by_condition[condition][f"{device}-{attention}"] = [
                        GOLDENS.deviations(actual[None], truth[None], torch.ones(1, len(truth)))[0]
                        for actual, truth in zip(prompt_logits(model, prompts), expected, strict=True)
                    ]
    return measured


def build_bundle(arguments: argparse.Namespace, staging: Path) -> dict[str, Any]:
    """Train, save and evaluate the adapter; write everything but the manifest, and return that."""

    import peft
    import torch
    import transformers

    model_dir = arguments.model_dir.resolve(strict=True)
    tokenizer, base = CAUSAL.load_model(model_dir)
    prompts: list[dict[str, Any]] = [
        {"text": text, "token_ids": tokenizer(text)["input_ids"]} for text in arguments.prompts
    ]
    first = prompts[0]["token_ids"]
    logits = {"base": prompt_logits(base, prompts)}
    greedy = {"base": CAUSAL.greedy_continuation(base, first, arguments.greedy_tokens)}

    trained, losses = train(base, tokenizer, arguments)
    save_adapter(trained, staging / ADAPTER, arguments.repository or model_dir.name)
    model = attach(CAUSAL.load_model(model_dir)[1], staging / ADAPTER)
    for condition in CONDITIONS:
        if condition == "merged":
            model = model.merge_and_unload()
        logits[condition] = prompt_logits(model, prompts)
        record_logits(condition, prompts, logits[condition], logits["base"], staging)
        greedy[condition] = CAUSAL.greedy_continuation(model, first, arguments.greedy_tokens)
    deviations = {}
    if arguments.half_precision:
        deviations = half_precision_deviations(model_dir, staging, prompts, logits)

    return {
        "schema_version": SCHEMA_VERSION,
        "model_type": model.config.model_type,
        "vocabulary_size": prompts[0]["logits_shape"][1],
        "provenance": {
            "script": f"scripts/{Path(__file__).name}",
            "script_sha256": CAUSAL.sha256_file(Path(__file__).resolve()),
            "peft": peft.__version__,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "repository": arguments.repository,
            "revision": arguments.revision,
            "config_sha256": CAUSAL.sha256_file(model_dir / "config.json"),
            "weights_sha256": {path.name: CAUSAL.sha256_file(path) for path in CAUSAL.weight_files(model_dir)},
        },
        "training": {
            "options": adapter_options(arguments),
            "sentences": list(SENTENCES),
            "seed": arguments.seed,
            "learning_rate": arguments.learning_rate,
            "steps": arguments.steps,
            "first_loss": losses[0],
            "last_loss": losses[-1],
        },
        "adapter": {
            "folder": ADAPTER,
            "sha256": {path.name: CAUSAL.sha256_file(path) for path in sorted((staging / ADAPTER).iterdir())},
        },
        "prompts": prompts,
        "greedy": {"prompt_index": 0, **greedy},
        "deviations": deviations,
    }


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and check the command line."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True, help="local checkpoint folder")
    parser.add_argument("--output", type=Path, required=True, help="bundle folder to create")
    parser.add_argument("--repository", help="upstream repository, recorded only")
    parser.add_argument("--revision", help="upstream commit, recorded only")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument(
        "--target-module",
        dest="target_modules",
        action="append",
        help="module to adapt (repeatable); q_proj, v_proj and down_proj by default",
    )
    parser.add_argument("--steps", type=int, default=20, help="Adam steps on all sentences")
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--greedy-tokens", type=int, default=CAUSAL.DEFAULT_GREEDY_TOKENS)
    parser.add_argument(
        "--prompt", dest="prompts", action="append", help="prompt text (repeatable); three fixed ones by default"
    )
    parser.add_argument(
        "--half-precision",
        action="store_true",
        help="also measure the official BF16 and F16 graphs, which needs a Mac with MPS",
    )
    arguments = parser.parse_args(argv)
    for name in ("rank", "alpha", "steps", "greedy_tokens"):
        if getattr(arguments, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least one")
    if arguments.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    arguments.target_modules = arguments.target_modules or ["q_proj", "v_proj", "down_proj"]
    arguments.prompts = arguments.prompts or list(CAUSAL.DEFAULT_PROMPTS)
    return arguments


def main(argv: Sequence[str] | None = None) -> int:
    """Build the bundle in a hidden folder and publish it; a failed run leaves nothing behind."""

    arguments = parse_arguments(argv)
    destination = arguments.output.resolve()
    if destination.exists():
        raise FileExistsError(f"refusing to replace existing bundle {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        manifest = build_bundle(arguments, staging)
        text = json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False)
        (staging / MANIFEST).write_text(text + "\n")
        CAUSAL.publish(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    training = manifest["training"]
    print(json.dumps({"bundle": str(destination), "losses": [training["first_loss"], training["last_loss"]]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
