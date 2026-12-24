"""Pure tests for the GGUF model-golden generator."""

from __future__ import annotations

import base64
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "generate_gguf_model_goldens.py"
GOLDENS = ROOT / "tests" / "fixtures" / "gguf_models"
SPEC = importlib.util.spec_from_file_location("generate_gguf_model_goldens", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GENERATOR = importlib.util.module_from_spec(SPEC)
# Data classes look their module up while it is loaded.
sys.modules[SPEC.name] = GENERATOR
SPEC.loader.exec_module(GENERATOR)


class GgufModelGoldenTests(unittest.TestCase):
    """Check the committed goldens and the pins without torch or llama.cpp."""

    def test_every_case_is_committed_with_its_pins(self) -> None:
        """Each case has one fixture that names the converter and the reference."""

        committed = sorted(path.stem for path in GOLDENS.glob("*.json"))
        self.assertEqual(committed, sorted(GENERATOR.CASES))
        for name, case in GENERATOR.CASES.items():
            with self.subTest(name=name):
                golden = json.loads((GOLDENS / f"{name}.json").read_text(encoding="utf-8"))
                self.assertEqual(golden["generator"], "scripts/generate_gguf_model_goldens.py")
                self.assertEqual(golden["llama_cpp_commit"], GENERATOR.LLAMA_CPP_COMMIT)
                self.assertEqual(golden["purpose"], case.purpose)
                self.assertEqual(golden["token_ids"], list(GENERATOR.TOKEN_IDS))
                reference = GENERATOR.TRANSFORMERS_VERSION if case.model_type else None
                self.assertEqual(golden["transformers"], reference)
                rows = len(GENERATOR.TOKEN_IDS) * len(GENERATOR.TOKENS)
                self.assertEqual(golden["logits"] and len(golden["logits"]), reference and rows)

    def test_the_files_are_gguf_and_the_tensors_have_content(self) -> None:
        """Every file starts with the magic, and every tensor has a digest or values."""

        for name in GENERATOR.CASES:
            with self.subTest(name=name):
                golden = json.loads((GOLDENS / f"{name}.json").read_text(encoding="utf-8"))
                for content in golden["files"].values():
                    self.assertTrue(base64.b64decode(content, validate=True).startswith(b"GGUF"))
                for tensor, described in golden["tensors"].items():
                    if GENERATOR.rounded(tensor):
                        count = 1
                        for extent in described["shape"]:
                            count *= extent
                        self.assertEqual(len(described["values"]), count)
                    else:
                        self.assertRegex(described["sha256"], re.compile("^[0-9a-f]{64}$"))

    def test_settings_replace_the_shared_ones(self) -> None:
        """A case overrides the shared settings and may drop the head width."""

        shared = GENERATOR.settings(GENERATOR.CASES["llama3"])
        self.assertEqual(shared["head_dim"], GENERATOR.COMMON["head_dim"])
        olmo = GENERATOR.settings(GENERATOR.CASES["olmo2"])
        self.assertNotIn("head_dim", olmo)
        mistral = GENERATOR.settings(GENERATOR.CASES["mistral-split"])
        self.assertIsNone(mistral["sliding_window"])

    def test_documents_are_compared_with_a_tolerance_for_logits_only(self) -> None:
        """Another processor may round logits; everything else must be equal."""

        first = {"config": {"a": 1}, "logits": [1.0, 2.0]}
        near = {**first, "logits": [1.0, 2.00001]}
        self.assertTrue(GENERATOR.equal(first, near))
        self.assertFalse(GENERATOR.equal(first, {**first, "logits": [1.0, 2.1]}))
        self.assertFalse(GENERATOR.equal(first, {**first, "logits": None}))
        self.assertFalse(GENERATOR.equal(first, {**first, "config": {"a": 2}}))

    def test_an_unpinned_converter_is_refused(self) -> None:
        """A checkout at another commit stops before anything is imported."""

        with tempfile.TemporaryDirectory() as directory:
            git = ["git", "-C", directory, "-c", "user.name=t", "-c", "user.email=t@localhost"]
            subprocess.run([*git, "init", "--quiet"], check=True)
            subprocess.run([*git, "commit", "--quiet", "--allow-empty", "-m", "empty"], check=True)
            with self.assertRaisesRegex(SystemExit, "expected"):
                GENERATOR.require_commit(Path(directory))


if __name__ == "__main__":
    unittest.main()
