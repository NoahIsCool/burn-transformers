"""Pure tests for the GGUF block-golden generator."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "generate_gguf_block_goldens.py"
GOLDENS = ROOT / "tests" / "fixtures" / "gguf_blocks.json"
SPEC = importlib.util.spec_from_file_location("generate_gguf_block_goldens", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)


class GgufBlockGoldenTests(unittest.TestCase):
    """Check the committed goldens and the pin without llama.cpp or numpy."""

    def test_committed_goldens_carry_the_pin(self) -> None:
        """The fixture names the generator, the commit, and the pinned decoder."""

        goldens = json.loads(GOLDENS.read_text(encoding="utf-8"))
        self.assertEqual(goldens["generator"], "scripts/generate_gguf_block_goldens.py")
        self.assertEqual(goldens["llama_cpp_commit"], GENERATOR.LLAMA_CPP_COMMIT)
        self.assertEqual(goldens["quants_sha256"], GENERATOR.QUANTS_SHA256)
        self.assertEqual(goldens["seed"], GENERATOR.SEED)

    def test_every_type_has_blocks_and_values(self) -> None:
        """Every generated type is committed with a whole number of F32 values."""

        types = json.loads(GOLDENS.read_text(encoding="utf-8"))["types"]
        self.assertEqual(
            list(types), [name.lower().replace("_k", "_K") for name in GENERATOR.TYPES]
        )
        for name, golden in types.items():
            with self.subTest(name=name):
                self.assertTrue(bytes.fromhex(golden["blocks"]))
                self.assertEqual(len(bytes.fromhex(golden["values"])) % 4, 0)

    def test_an_unpinned_decoder_is_refused(self) -> None:
        """A checkout with another ``quants.py`` stops before it is imported."""

        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "gguf"
            package.mkdir()
            (package / "quants.py").write_text("raise RuntimeError\n", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "expected"):
                GENERATOR.generate(Path(directory))


if __name__ == "__main__":
    unittest.main()
