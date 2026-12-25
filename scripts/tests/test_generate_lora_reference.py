"""Tests for the generator of real-weight adapter references.

`ArgumentTests` is pure. `BundleTests` needs PyTorch, Transformers and PEFT and is
skipped without them; it trains an adapter on a committed tiny fixture in a few seconds.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from repository_evidence import repository_evidence


SCRIPT = Path(__file__).resolve().parents[1] / "generate_lora_reference.py"
SPEC = importlib.util.spec_from_file_location("generate_lora_reference", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
REFERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REFERENCE)

#: Whether adapters can be trained here.
HAS_PEFT = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "peft", "tokenizers")
)
#: Tiny Llama checkpoint of 96 tokens, without a tokenizer.
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "tiny_goldens" / "llama3"


class ArgumentTests(unittest.TestCase):
    """Check the command line."""

    def parse(self, *options: str) -> object:
        """Parse `options` after the required ones."""

        return REFERENCE.parse_arguments(["--model-dir", "model", "--output", "bundle", *options])

    def test_defaults_name_modules_and_prompts(self) -> None:
        """Lists have defaults, and one option replaces the whole list."""

        arguments = self.parse()
        self.assertEqual(arguments.target_modules, ["q_proj", "v_proj", "down_proj"])
        self.assertEqual(arguments.prompts, list(REFERENCE.CAUSAL.DEFAULT_PROMPTS))
        arguments = self.parse("--target-module", "o_proj", "--prompt", "one", "--prompt", "two")
        self.assertEqual((arguments.target_modules, arguments.prompts), (["o_proj"], ["one", "two"]))

    def test_impossible_numbers_are_refused(self) -> None:
        """Counts must be at least one and the learning rate positive."""

        for option in ("--rank", "--alpha", "--steps", "--greedy-tokens", "--learning-rate"):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()) as printed:
                with self.assertRaises(SystemExit):
                    self.parse(option, "0")
                self.assertIn(option, printed.getvalue())


@unittest.skipUnless(HAS_PEFT, "needs PyTorch, Transformers, PEFT and Tokenizers")
class BundleTests(unittest.TestCase):
    """Train, save and evaluate an adapter of a tiny model."""

    @classmethod
    def setUpClass(cls) -> None:
        """Skip these tests in the published crate, which leaves the model out."""

        repository_evidence(FIXTURE / "model.safetensors")

    def checkpoint(self, folder: Path) -> Path:
        """Copy the fixture and give it a tokenizer with one token per printable ASCII character."""

        from tokenizers import Regex, Tokenizer, models, pre_tokenizers

        checkpoint = folder / "checkpoint"
        checkpoint.mkdir()
        for name in ("config.json", "model.safetensors"):
            shutil.copy(FIXTURE / name, checkpoint)
        vocabulary = {"<pad>": 0} | {chr(31 + index): index for index in range(1, 96)}
        tokenizer = Tokenizer(models.WordLevel(vocab=vocabulary, unk_token="<pad>"))
        tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
        tokenizer.save(str(checkpoint / "tokenizer.json"))
        settings = {"tokenizer_class": "PreTrainedTokenizerFast"}
        (checkpoint / "tokenizer_config.json").write_text(json.dumps(settings))
        return checkpoint

    def options(self, folder: Path) -> list[str]:
        """Return the command line that makes a small bundle for two prompts in `folder`."""

        return [
            "--model-dir", str(self.checkpoint(folder)), "--output", str(folder / "bundle"), "--steps", "3",
            "--rank", "2", "--greedy-tokens", "4", "--prompt", "abc", "--prompt", "a longer one",
            "--learning-rate", "0.05",
        ]  # fmt: skip

    def test_a_bundle_is_complete_and_consistent(self) -> None:
        """The files have the recorded digests and shapes, and the adapter changes the logits."""

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            bundle = folder / "bundle"
            options = self.options(folder)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(REFERENCE.main(options), 0)
                with self.assertRaises(FileExistsError):
                    REFERENCE.main(options)
            self.assertEqual(sorted(path.name for path in folder.iterdir()), ["bundle", "checkpoint"])

            manifest = json.loads((bundle / "reference.json").read_text())
            self.assertEqual(manifest["deviations"], {})
            digest = REFERENCE.CAUSAL.sha256_file
            files = {"reference.json"}
            self.assertEqual([len(prompt["token_ids"]) for prompt in manifest["prompts"]], [3, 12])
            for prompt in manifest["prompts"]:
                tokens, vocabulary = prompt["logits_shape"]
                self.assertEqual((tokens, vocabulary), (len(prompt["token_ids"]), 96))
                for condition in REFERENCE.CONDITIONS:
                    record = prompt[condition]
                    file = bundle / record["logits_file"]
                    files.add(file.name)
                    self.assertEqual(digest(file), record["logits_sha256"])
                    self.assertEqual(file.stat().st_size, tokens * vocabulary * 4)
                    self.assertGreater(record["largest_change"], 0.01)
            adapter = bundle / manifest["adapter"]["folder"]
            files.add(adapter.name)
            self.assertEqual({path.name for path in bundle.iterdir()}, files)
            self.assertEqual({path.name: digest(path) for path in adapter.iterdir()}, manifest["adapter"]["sha256"])
            self.assertEqual({len(manifest["greedy"][name]) for name in ("base", *REFERENCE.CONDITIONS)}, {4})
            self.assertLess(manifest["training"]["last_loss"], manifest["training"]["first_loss"])

    def test_half_precision_measures_every_official_graph(self) -> None:
        """Every dtype, condition and graph has a small but nonzero deviation for each prompt."""

        import torch

        if not torch.backends.mps.is_available():
            self.skipTest("two of the graphs need MPS")
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            options = [*self.options(folder), "--half-precision"]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(REFERENCE.main(options), 0)
            manifest = json.loads((folder / "bundle" / "reference.json").read_text())
            measured = manifest["deviations"]
            self.assertEqual(set(measured), {"BF16", "F16"})
            for dtype, by_condition in measured.items():
                self.assertEqual(set(by_condition), {"base", "attached", "merged"})
                for condition, by_graph in by_condition.items():
                    self.assertEqual(set(by_graph), {"cpu-eager", "cpu-sdpa", "mps-eager", "mps-sdpa"})
                    for graph, prompts in by_graph.items():
                        with self.subTest(dtype=dtype, condition=condition, graph=graph):
                            self.assertEqual(len(prompts), 2)
                            for gap in prompts:
                                self.assertGreater(gap["mean"], 0.0)
                                self.assertGreater(gap["max"], gap["mean"])
                                self.assertLess(gap["max"], 0.5)


if __name__ == "__main__":
    unittest.main()
