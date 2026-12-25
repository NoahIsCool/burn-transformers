"""Pure tests for the adapter golden generator and its committed fixtures."""

from __future__ import annotations

import importlib.util
import json
import re
import struct
import sys
import unittest
from pathlib import Path

from repository_evidence import repository_evidence


SCRIPT = Path(__file__).resolve().parents[1] / "generate_lora_goldens.py"
FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "lora_goldens"
SPEC = importlib.util.spec_from_file_location("generate_lora_goldens", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GOLDENS = importlib.util.module_from_spec(SPEC)
# Dataclasses look their module up by name.
sys.modules[SPEC.name] = GOLDENS
SPEC.loader.exec_module(GOLDENS)


def header(path: Path) -> dict[str, dict]:
    """Return the entries of a SafeTensors header without its metadata."""

    data = path.read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    entries = json.loads(data[8 : 8 + length])
    entries.pop("__metadata__", None)
    return entries


class LoraCaseTests(unittest.TestCase):
    """Check the generator's cases without importing PyTorch."""

    def test_every_case_has_one_base(self) -> None:
        """A case either reuses a tiny golden or brings a model with the shared tokens."""

        for name, case in GOLDENS.CASES.items():
            with self.subTest(case=name):
                self.assertTrue(case.purpose.endswith("."))
                self.assertNotEqual(*case.seeds)
                self.assertNotEqual(case.base is None, case.model is None)
                if case.base is not None:
                    self.assertTrue((GOLDENS.TINY_GOLDENS / case.base / "config.json").is_file())
                else:
                    _, settings = case.model
                    settings = settings.get("text_config", settings)
                    self.assertEqual(settings["vocab_size"], GOLDENS.VOCAB_SIZE)
                    self.assertEqual(settings["pad_token_id"], 0)


class LoraGoldenTests(unittest.TestCase):
    """Check the integrity of the committed fixtures without importing PyTorch."""

    @classmethod
    def setUpClass(cls) -> None:
        """Skip these tests in the published crate, which leaves the models out."""

        repository_evidence(FIXTURES)

    def test_committed_fixtures_match_the_case_inventory(self) -> None:
        """Each case has its base, adapters and goldens, and nothing else."""

        self.assertEqual(sorted(path.name for path in FIXTURES.iterdir()), sorted(GOLDENS.CASES))
        for name, case in GOLDENS.CASES.items():
            with self.subTest(case=name):
                folder = FIXTURES / name
                conditions = ["attached", "base", "both", "merged"]
                expected = {"first", "golden.json", "golden.safetensors", "second"}
                if case.model is not None:
                    expected |= {"config.json", "model.safetensors"}
                if case.per_expert:
                    expected.add("per-expert")
                    conditions.append("per-expert")
                self.assertEqual({path.name for path in folder.iterdir()}, expected)

                golden = json.loads((folder / "golden.json").read_text())
                self.assertEqual((golden["case"], golden["base"]), (name, case.base))
                base = GOLDENS.base_folder(name, FIXTURES)
                self.assertEqual(golden["base_sha256"], GOLDENS.file_sha256(base / "model.safetensors"))
                shape = [2, GOLDENS.SEQUENCE_LENGTH, GOLDENS.VOCAB_SIZE]
                logits = header(folder / "golden.safetensors")
                self.assertEqual(sorted(logits), conditions)
                for entry in logits.values():
                    self.assertEqual((entry["dtype"], entry["shape"]), ("F32", shape))

    def test_references_name_their_transformers(self) -> None:
        """Architectures that the release lacks record the commit of the checkout instead."""

        for name, case in GOLDENS.CASES.items():
            with self.subTest(case=name):
                generator = json.loads((FIXTURES / name / "golden.json").read_text())["generator"]
                self.assertEqual(generator["peft"], "0.18.1")
                self.assertEqual(generator["torch"], "2.10.0")
                if case.checkout:
                    self.assertEqual(generator["transformers_commit"], GOLDENS.CHECKOUT)
                    self.assertEqual(generator["transformers"], "5.17.0.dev0")
                else:
                    self.assertNotIn("transformers_commit", generator)
                    self.assertEqual(generator["transformers"], "5.2.0")

    def test_single_expert_adapters_use_checkpoint_names(self) -> None:
        """Every expert has a module for each of its matrices, below its layer's own name."""

        modules = {
            "deepseek-v2": (r"model\.layers\.\d+\.mlp\.experts\.\d+", 3),
            "nemotron-h": (r"backbone\.layers\.\d+\.mixer\.experts\.\d+", 2),
            "qwen3-moe": (r"model\.layers\.\d+\.mlp\.experts\.\d+", 3),
        }
        self.assertEqual(sorted(modules), sorted(name for name, case in GOLDENS.CASES.items() if case.per_expert))
        for name, (bank, matrices) in modules.items():
            with self.subTest(case=name):
                experts: dict[str, set[str]] = {}
                for tensor in header(FIXTURES / name / "per-expert" / "adapter_model.safetensors"):
                    match = re.fullmatch(rf"base_model\.model\.({bank})\.(\w+)\.lora_[AB]\.weight", tensor)
                    self.assertIsNotNone(match, tensor)
                    experts.setdefault(match[1], set()).add(match[2])
                config = json.loads((FIXTURES / name / "per-expert" / "adapter_config.json").read_text())
                for expert, names in experts.items():
                    self.assertEqual(len(names), matrices, expert)
                    for matrix in names:
                        self.assertRegex(f"{expert}.{matrix}", rf"^(?:{config['target_modules']})$")

    def test_adapters_have_reproducible_configurations(self) -> None:
        """Options name no local path, keep PEFT's version, and list modules in order."""

        for name, case in GOLDENS.CASES.items():
            for which in ("first", "second"):
                with self.subTest(case=name, adapter=which):
                    folder = FIXTURES / name / which
                    self.assertEqual(
                        sorted(path.name for path in folder.iterdir()),
                        ["adapter_config.json", "adapter_model.safetensors"],
                    )
                    config = json.loads((folder / "adapter_config.json").read_text())
                    self.assertEqual(config["base_model_name_or_path"], f"tiny/{name}")
                    self.assertEqual(config["peft_version"], "0.18.1")
                    for option, value in getattr(case, which).items():
                        if isinstance(value, list) and all(isinstance(entry, str) for entry in value):
                            value = sorted(value)
                        self.assertEqual(config[option], value, option)
                    for tensor in header(folder / "adapter_model.safetensors"):
                        self.assertRegex(tensor, r"^base_model\.model\..*\.lora_[AB]\.weight$")

    def test_official_graphs_are_complete(self) -> None:
        """In every dtype of a case, each available graph has the statistics of both rows."""

        for name, case in GOLDENS.CASES.items():
            with self.subTest(case=name):
                golden = json.loads((FIXTURES / name / "golden.json").read_text())
                self.assertEqual(sorted(golden["deviations"]), sorted(("F32", *case.half)))
                base = GOLDENS.base_folder(name, FIXTURES)
                model_type = json.loads((base / "config.json").read_text())["model_type"]
                missing = GOLDENS.UNAVAILABLE.get(model_type, [])
                graphs = [
                    f"{device}-{attention}"
                    for device in ("cpu", "mps")
                    for attention in ("eager", "sdpa")
                    if (device, attention) not in missing
                ]
                conditions = sorted(header(FIXTURES / name / "golden.safetensors"))
                for dtype, deviations in golden["deviations"].items():
                    self.assertEqual(sorted(deviations), conditions)
                    for condition, measured in deviations.items():
                        self.assertEqual(sorted(measured), graphs, condition)
                        for graph, rows in measured.items():
                            self.assertEqual(len(rows), 2)
                            for row in rows:
                                if dtype == "F32":
                                    self.assertLessEqual(row["max"], GOLDENS.SPREAD[graph.split("-")[1]])
                                else:
                                    self.assertGreater(row["mean"], 0.0)
                                    self.assertGreater(row["max"], row["mean"])

    def test_the_second_row_is_left_padded(self) -> None:
        """Positions restart at the first token of the padded row, as in the other goldens."""

        golden = json.loads((FIXTURES / "llama3" / "golden.json").read_text())
        tokens = GOLDENS.SEQUENCE_LENGTH - GOLDENS.PADDING
        self.assertEqual(golden["attention_mask"][1], [0] * GOLDENS.PADDING + [1] * tokens)
        self.assertEqual(golden["position_ids"][1][GOLDENS.PADDING :], list(range(tokens)))
        self.assertEqual(golden["input_ids"][1][: GOLDENS.PADDING], [0] * GOLDENS.PADDING)


if __name__ == "__main__":
    unittest.main()
