"""Pure tests for the tiny architecture golden generator and its committed fixtures."""

from __future__ import annotations

import base64
import importlib.util
import itertools
import json
import math
import struct
import unittest
from pathlib import Path

from repository_evidence import repository_evidence


SCRIPT = Path(__file__).resolve().parents[1] / "generate_tiny_goldens.py"
FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "tiny_goldens"
SPEC = importlib.util.spec_from_file_location("generate_tiny_goldens", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GOLDENS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOLDENS)


def stored_tensors(case: str) -> dict[str, dict]:
    """Dtype, shape, payload size, and file of every tensor of a fixture, from the SafeTensors headers."""

    tensors = {}
    for path in sorted((FIXTURES / case).glob("*.safetensors")):
        data = path.read_bytes()
        length = int.from_bytes(data[:8], "little")
        for name, entry in json.loads(data[8:8 + length]).items():
            if name != "__metadata__":
                first, last = entry["data_offsets"]
                tensors[name] = {"dtype": entry["dtype"], "shape": entry["shape"], "bytes": last - first, "file": path.name}
    return tensors


class TinyGoldenTests(unittest.TestCase):
    """Check generator invariants and fixture integrity without importing PyTorch."""

    def test_cases_override_only_known_shared_dimensions_consistently(self) -> None:
        """Every case keeps the shared vocabulary and padding token used by the inputs."""

        for name, (model_type, overrides, purpose) in GOLDENS.CASES.items():
            with self.subTest(case=name):
                self.assertTrue(model_type)
                self.assertTrue(purpose.endswith("."))
                self.assertNotIn("vocab_size", overrides)
                self.assertNotIn("pad_token_id", overrides)

    def test_committed_fixtures_match_the_case_inventory(self) -> None:
        """Each case has exactly a config, its checkpoint files, and a golden with consistent shapes."""

        repository_evidence(FIXTURES / "llama3" / "model.safetensors")
        self.assertEqual(sorted(path.name for path in FIXTURES.iterdir()), sorted(GOLDENS.CASES))
        for name in GOLDENS.CASES:
            with self.subTest(case=name):
                directory = FIXTURES / name
                self.assertEqual(
                    sorted(path.name for path in directory.iterdir()),
                    sorted(["config.json", "golden.json", *GOLDENS.checkpoint_files(name)]),
                )
                golden = json.loads((directory / "golden.json").read_text())
                self.assertEqual(golden["case"], name)
                self.assertEqual(golden["checkpoint_sha256"], GOLDENS.checkpoint_sha256(name, directory))
                # A reference that is not the released one says so.
                self.assertEqual(golden["generator"].get("replaced_constant"),
                                 GOLDENS.REPLACED_CONSTANT if name in GOLDENS.NEGATIVE_INFINITY else None)
                batch, sequence, vocabulary = golden["logits_shape"]
                self.assertEqual((batch, sequence, vocabulary), (2, GOLDENS.SEQUENCE_LENGTH, GOLDENS.VOCAB_SIZE))
                self.assertEqual(len(golden["logits"]), batch * sequence * vocabulary)
                layers, positions, hidden = golden["hidden_states_row0_shape"]
                self.assertEqual(len(golden["hidden_states_row0"]), layers * positions * hidden)
                self.assertEqual(len(golden["greedy_tokens"]), GOLDENS.GREEDY_NEW_TOKENS)

    def test_fp8_fixtures_are_stored_as_published(self) -> None:
        """The FP8 cases together have every property of the published files that a loader has to handle."""

        repository_evidence(FIXTURES / "qwen3-fp8" / "model.safetensors")
        crossing, partial, totals, others = 0, [0, 0], set(), set()
        for name, form in GOLDENS.FP8.items():
            with self.subTest(case=name):
                tensors = stored_tensors(name)
                config = json.loads((FIXTURES / name / "config.json").read_text())
                block = config["quantization_config"]["weight_block_size"]
                self.assertEqual(block, form.block_size and list(form.block_size))
                matrices = {key: entry for key, entry in tensors.items() if entry["dtype"] == "F8_E4M3"}
                scales = {f"{key}_scale_inv": entry for key, entry in matrices.items()}
                self.assertEqual({key for key in tensors if "scale" in key}, set(scales))
                for key, entry in scales.items():
                    shape = [math.ceil(length / step) for length, step in zip(entry["shape"], block or [])]
                    self.assertEqual(tensors[key]["shape"], shape)
                    crossing += tensors[key]["file"] != entry["file"]
                    for axis, step in enumerate(block or []):
                        partial[axis] += entry["shape"][axis] % step != 0

                layers = config["num_hidden_layers"]
                draft = {key for key in tensors if key.startswith(f"model.layers.{layers}.")}
                self.assertEqual(bool(draft), form.draft)
                used = [math.prod(entry["shape"]) for key, entry in matrices.items() if key not in draft]
                golden = json.loads((FIXTURES / name / "golden.json").read_text())
                self.assertEqual(golden["fp8"], {"matrices": len(used), "elements": sum(used)})

                kept = set(tensors) - set(matrices) - set(scales)
                others.add((form.scales, frozenset(tensors[key]["dtype"] for key in kept)))
                if form.sharded:
                    index = json.loads((FIXTURES / name / "model.safetensors.index.json").read_text())
                    self.assertEqual(index["weight_map"], {key: entry["file"] for key, entry in tensors.items()})
                    stored = sum(entry["bytes"] for entry in tensors.values())
                    elements = sum(math.prod(entry["shape"]) for entry in tensors.values())
                    self.assertNotEqual(stored, 2 * elements)
                    totals.add({stored: "bytes", 2 * elements: "elements"}[index["metadata"]["total_size"]])
        self.assertEqual(crossing, 2, "one matrix of each sharded case lies apart from its scales")
        self.assertTrue(all(partial), "blocks are cut off at both edges")
        self.assertEqual(totals, {"bytes", "elements"})
        self.assertEqual(others, {
            ("float32", frozenset({"BF16", "F32"})), ("bfloat16", frozenset({"BF16"})), ("float32", frozenset({"F32"})),
        })

    def test_fp8_goldens_tell_converted_weights_apart(self) -> None:
        """Every conversion of the weights moves some logits by 50 times the tolerance of the Rust tests."""

        repository_evidence(FIXTURES / "qwen3-fp8" / "golden.json")
        for name in GOLDENS.FP8:
            golden = json.loads((FIXTURES / name / "golden.json").read_text())
            packed = {"q8", "q4"} if name == GOLDENS.PACKED_CASE else set()
            self.assertEqual(set(golden["converted_logits"]), {"bfloat16", "float16"} | packed)
            logits = {"none": golden["logits"]}
            for conversion, text in golden["converted_logits"].items():
                values = base64.b64decode(text, validate=True)
                logits[conversion] = struct.unpack(f"<{len(golden['logits'])}f", values)
            for left, right in itertools.combinations(logits, 2):
                with self.subTest(case=name, conversions=(left, right)):
                    moved = max(abs(a - b) for a, b in zip(logits[left], logits[right]))
                    self.assertGreater(moved, 50 * 1e-5)

    def test_left_padded_row_positions_restart_at_zero(self) -> None:
        """The padded row's first valid token has position zero, matching generate()."""

        golden = json.loads(repository_evidence(FIXTURES / "llama3" / "golden.json").read_text())
        mask = golden["attention_mask"][1]
        positions = golden["position_ids"][1]
        self.assertEqual(mask, [0] * GOLDENS.PADDING + [1] * (GOLDENS.SEQUENCE_LENGTH - GOLDENS.PADDING))
        self.assertEqual(positions[GOLDENS.PADDING:], list(range(GOLDENS.SEQUENCE_LENGTH - GOLDENS.PADDING)))
        self.assertEqual(golden["position_ids"][0], list(range(GOLDENS.SEQUENCE_LENGTH)))


if __name__ == "__main__":
    unittest.main()
