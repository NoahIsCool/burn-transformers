"""Pure tests for the generator of the experts' activations and for its committed fixture."""

from __future__ import annotations

import importlib.util
import json
import math
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "generate_expert_activations.py"
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "expert_activations.json"
SPEC = importlib.util.spec_from_file_location("generate_expert_activations", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)


class ExpertActivationTests(unittest.TestCase):
    """Check generator invariants and fixture integrity without importing PyTorch."""

    @classmethod
    def setUpClass(cls) -> None:
        """Read the committed fixture once."""

        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_fixture_was_written_by_the_committed_script(self) -> None:
        """Editing the generator without running it again is an error."""

        self.assertEqual(self.fixture["schema"], 1)
        self.assertEqual(self.fixture["generator"], {"script": SCRIPT.name, "sha256": GENERATOR.file_sha256(SCRIPT)})
        self.assertEqual(self.fixture["versions"], {"torch": "2.10.0", "transformers": "5.2.0"})

    def test_passes_split_a_padded_text_that_is_longer_than_the_windows(self) -> None:
        """A prompt and single tokens cover every column, and every column has a token."""

        tokens, valid, passes = (self.fixture[key] for key in ("tokens", "valid", "passes"))
        self.assertEqual((tokens, valid), (GENERATOR.TOKENS, GENERATOR.VALID))
        columns = len(tokens[0])
        self.assertEqual({len(row) for row in tokens + valid}, {columns})
        self.assertEqual([start for start, _ in passes] + [columns], [0] + [end for _, end in passes])
        self.assertTrue(all(end - start == 1 for start, end in passes[1:]))
        self.assertGreater(min(map(sum, valid)), GENERATOR.COMMON["sliding_window"])
        self.assertIn(0, [flag for row in valid for flag in row])
        for row, flags in zip(tokens, valid):
            self.assertEqual(sorted(flags), flags, "padding comes first")
            self.assertTrue(all(0 <= token < GENERATOR.COMMON["vocab_size"] for token in row))

    def test_every_run_has_one_finite_number_per_point(self) -> None:
        """The fixture holds the inventory of models and edits, and each edit changes something."""

        self.assertEqual([model["name"] for model in self.fixture["models"]], list(GENERATOR.MODELS))
        for model in self.fixture["models"]:
            points = model["points"]
            self.assertEqual(len(points), len(set(points)))
            self.assertEqual({run["name"]: run["edit"] for run in model["runs"]}, GENERATOR.runs_of(points))
            plain = dict(zip(points, model["runs"][0]["digests"]))
            for run in model["runs"]:
                with self.subTest(model=model["name"], run=run["name"]):
                    self.assertEqual(len(run["digests"]), len(points))
                    self.assertTrue(all(map(math.isfinite, run["digests"])))
                    if run["edit"] is None:
                        continue
                    self.assertIn(run["edit"]["point"], points)
                    self.assertIn(run["edit"]["change"], GENERATOR.CHANGES)
                    digests = dict(zip(points, run["digests"]))
                    self.assertNotEqual(digests[run["edit"]["point"]], plain[run["edit"]["point"]])
                    self.assertNotEqual(digests["logits"], plain["logits"])

    def test_every_kind_of_point_is_edited(self) -> None:
        """Only the chosen experts and the sinks, which hooks cannot edit, have no run."""

        for model in self.fixture["models"]:
            kinds = {GENERATOR.kind(point) for point in model["points"]}
            edited = {GENERATOR.kind(run["edit"]["point"]) for run in model["runs"] if run["edit"]}
            missing = {name.rpartition(".")[2] for name in kinds - edited}
            sinks = {"sink_probability"} if model["name"] == "gpt_oss" else set()
            self.assertEqual(missing, {"logits", "expert_ids"} | sinks)
            self.assertLessEqual(edited, kinds)
        self.assertEqual(GENERATOR.kind("decoder.layers.12.mlp.input"), "decoder.layers.mlp.input")

    def test_weights_have_the_names_of_released_checkpoints(self) -> None:
        """Qwen3-MoE stores its experts one by one; GPT-OSS stores them together."""

        names = {model["name"]: model["tensors"] for model in self.fixture["models"]}
        self.assertEqual(names["qwen3_moe"]["model.layers.0.mlp.experts.3.up_proj.weight"], [6, 8])
        self.assertEqual(names["qwen3_moe"]["model.layers.0.mlp.experts.3.down_proj.weight"], [8, 6])
        self.assertEqual(names["gpt_oss"]["model.layers.0.mlp.experts.gate_up_proj"], [4, 8, 12])
        self.assertEqual(
            GENERATOR.released("model.layers.2.mlp.experts.gate_up_proj", (2, 12, 8), 2),
            [
                ("model.layers.2.mlp.experts.0.gate_proj.weight", (6, 8)),
                ("model.layers.2.mlp.experts.0.up_proj.weight", (6, 8)),
                ("model.layers.2.mlp.experts.1.gate_proj.weight", (6, 8)),
                ("model.layers.2.mlp.experts.1.up_proj.weight", (6, 8)),
            ],
        )
        self.assertEqual(GENERATOR.released("model.norm.weight", (8,), 2), [("model.norm.weight", (8,))])

    def test_the_formula_depends_on_the_name(self) -> None:
        """Norms stay close to one, other weights within one half, and names tell tensors apart."""

        norm = GENERATOR.formula("model.norm.weight", 8)
        weight = GENERATOR.formula("lm_head.weight", 8)
        self.assertTrue(all(0.9 <= value <= 1.1 for value in norm))
        self.assertTrue(all(abs(value) <= 0.5 for value in weight))
        self.assertAlmostEqual(weight[0], 0.5 * math.sin(0.7 + 0.5 * sum(b"lm_head.weight")))
        self.assertEqual(weight[:4], GENERATOR.formula("lm_head.weight", 4))
        self.assertNotEqual(weight, GENERATOR.formula("model.embed_tokens.weight", 8))


if __name__ == "__main__":
    unittest.main()
