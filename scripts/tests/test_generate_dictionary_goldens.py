"""Pure tests for the sparse dictionary golden generator and its committed fixture."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "generate_dictionary_goldens.py"
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "sparse_dictionaries.json"
SPEC = importlib.util.spec_from_file_location("generate_dictionary_goldens", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GOLDENS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOLDENS)

#: Loader functions that the Rust test knows.
LOADERS = {"dictionary", "circuit_tracer", "circuit_tracer_cross_layer", "gemma_scope_2_cross_layer"}


class DictionaryGoldenTests(unittest.TestCase):
    """Check generator invariants and fixture integrity without importing PyTorch."""

    @classmethod
    def setUpClass(cls) -> None:
        """Read the committed fixture once."""

        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_references_name_complete_commits(self) -> None:
        """Every computation follows files of one exact revision."""

        for name, (repository, commit, files) in GOLDENS.REFERENCES.items():
            with self.subTest(reference=name):
                self.assertRegex(repository, r"\A[\w.-]+/[\w.-]+\Z")
                self.assertRegex(commit, r"\A[0-9a-f]{40}\Z")
                self.assertTrue(files)
                self.assertTrue(all(path.endswith(".py") for path in files))

    def test_cases_name_known_references_and_loaders(self) -> None:
        """The inventory uses only references with a pinned commit, and all of them."""

        used = set()
        for name, (reference, loader, folder, purpose, compute) in GOLDENS.CASES.items():
            with self.subTest(case=name):
                self.assertIn(reference, GOLDENS.REFERENCES)
                self.assertIn(loader, LOADERS)
                self.assertFalse(Path(folder).is_absolute())
                self.assertNotIn("..", Path(folder).parts)
                self.assertTrue(purpose.endswith("."))
                self.assertTrue(callable(compute))
                used.add(reference)
        self.assertEqual(used, set(GOLDENS.REFERENCES))

    def test_fixture_was_written_by_the_committed_script(self) -> None:
        """Editing the generator without running it again is an error."""

        self.assertEqual(self.fixture["schema"], 1)
        self.assertEqual(self.fixture["generator"], {"script": SCRIPT.name, "sha256": GOLDENS.file_sha256(SCRIPT)})
        self.assertEqual(sorted(self.fixture["versions"]), ["numpy", "safetensors", "torch"])
        self.assertEqual(
            self.fixture["references"],
            {
                name: {"repository": repository, "commit": commit, "files": files}
                for name, (repository, commit, files) in GOLDENS.REFERENCES.items()
            },
        )

    def test_fixture_matches_the_case_inventory(self) -> None:
        """Each case has complete values for every layer, with some but not all features active."""

        self.assertEqual([case["name"] for case in self.fixture["cases"]], list(GOLDENS.CASES))
        for case in self.fixture["cases"]:
            with self.subTest(case=case["name"]):
                reference, loader, folder, purpose, _ = GOLDENS.CASES[case["name"]]
                self.assertEqual(
                    (case["reference"], case["loader"], case["folder"], case["purpose"]),
                    (reference, loader, folder, purpose),
                )
                self.assertLessEqual(set(case["options"]), {"input_scale"})
                batch, tokens, width = case["shape"]
                self.assertEqual((batch, tokens, width), (*GOLDENS.GRID, GOLDENS.WIDTH))
                layers = GOLDENS.LAYERS if loader.endswith("cross_layer") else 1
                self.assertEqual([len(case[key]) for key in ("inputs", "features", "outputs")], [layers] * 3)
                for inputs, features, outputs in zip(case["inputs"], case["features"], case["outputs"]):
                    self.assertEqual(len(inputs), batch * tokens * width)
                    self.assertEqual(len(features), batch * tokens * GOLDENS.FEATURES)
                    self.assertEqual(len(outputs) % (batch * tokens), 0)
                    self.assertTrue(all(map(math.isfinite, [*inputs, *features, *outputs])))
                    self.assertTrue(all((value * 64).is_integer() for value in inputs))
                active = sum(value != 0 for layer in case["features"] for value in layer)
                self.assertTrue(0 < active < layers * batch * tokens * GOLDENS.FEATURES)

    def test_files_are_complete_and_free_of_pickles(self) -> None:
        """Every file is JSON, YAML, a NumPy archive, or SafeTensors data of the stated length."""

        for case in self.fixture["cases"]:
            for name, contents in case["files"].items():
                with self.subTest(case=case["name"], file=name):
                    self.assertEqual(len(contents), 1)
                    if "text" in contents:
                        self.assertRegex(name, r"\.(json|yaml)\Z")
                        if name.endswith(".json"):
                            self.assertIsInstance(json.loads(contents["text"]), dict)
                        continue
                    data = bytes.fromhex(contents["hex"])
                    if name.endswith(".npz"):
                        self.assertEqual(data[:4], b"PK\x03\x04")
                        continue
                    self.assertTrue(name.endswith(".safetensors"))
                    length = int.from_bytes(data[:8], "little")
                    header = json.loads(data[8 : 8 + length])
                    header.pop("__metadata__", None)
                    end = max(tensor["data_offsets"][1] for tensor in header.values())
                    self.assertEqual(8 + length + end, len(data))

    def test_configurations_are_free_of_training_run_names(self) -> None:
        """Paths, runs, and accounts of the original configurations are not copied."""

        text = FIXTURE.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"/home/|/Users/|/mnt/|/scratch/|wandb\.ai|https?://", text))


if __name__ == "__main__":
    unittest.main()
