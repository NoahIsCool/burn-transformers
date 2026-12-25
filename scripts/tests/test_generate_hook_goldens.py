"""Pure tests for the generator of hook goldens and its committed fixtures."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "generate_hook_goldens.py"
FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "hook_goldens"
SPEC = importlib.util.spec_from_file_location("generate_hook_goldens", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GOLDENS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOLDENS)


def read(case: str) -> dict:
    """Return a committed golden."""

    return json.loads((FIXTURES / f"{case}.json").read_text())


class HookGoldenTests(unittest.TestCase):
    """Check the integrity of the committed fixtures without importing PyTorch."""

    def test_committed_fixtures_come_from_the_script(self) -> None:
        """Each case has one file, which records the settings of the script."""

        self.assertEqual(sorted(path.stem for path in FIXTURES.iterdir()), sorted(GOLDENS.CASES))
        for name, case in GOLDENS.CASES.items():
            with self.subTest(case=name):
                golden = read(name)
                self.assertEqual(golden["case"], name)
                self.assertEqual(golden["weights"], case["weights"])
                self.assertEqual(golden["config"] | case["config"], golden["config"])
                self.assertEqual(golden["rows"], GOLDENS.ROWS)
                self.assertEqual(golden["padding"], GOLDENS.PADDING)
                self.assertEqual(golden["prompt"], GOLDENS.PROMPT)
                self.assertEqual(golden["bends"], GOLDENS.BENDS)

    def test_references_name_their_transformers(self) -> None:
        """Nemotron-H records the commit of the checkout, because the release lacks it."""

        release = {"torch": "2.10.0", "transformers": "5.2.0"}
        checkout = {"torch": "2.10.0", "transformers": "5.17.0.dev0", "transformers_commit": GOLDENS.CHECKOUT}
        self.assertEqual(read("qwen3-5")["generator"], release)
        self.assertEqual(read("nemotron-h")["generator"], checkout)

    def test_every_token_has_a_checksum(self) -> None:
        """Only padding has none, in every activation and after every edit."""

        width = len(GOLDENS.ROWS[0])
        tokens = [[column >= GOLDENS.PADDING for column in range(width)], [True] * width]
        for name in GOLDENS.CASES:
            golden = read(name)
            runs = {"logits": golden["logits"]} | golden["points"]
            runs |= {f"edit of {point}": rows for point, rows in golden["edits"].items()}
            for quantity, rows in runs.items():
                with self.subTest(case=name, quantity=quantity):
                    self.assertEqual([[value is not None for value in row] for row in rows], tokens)

    def test_every_edit_changes_the_logits(self) -> None:
        """A comparison with a limit of 1e-4 can tell whether an edit has its effect."""

        for name in GOLDENS.CASES:
            golden = read(name)
            points = [point for point in golden["points"] if not point.endswith(".expert_ids")]
            self.assertEqual(list(golden["edits"]), points)
            for point, rows in golden["edits"].items():
                with self.subTest(case=name, point=point):
                    pairs = [pair for row in zip(rows, golden["logits"]) for pair in zip(*row)]
                    effect = max(abs(after - before) for after, before in pairs if after is not None)
                    self.assertGreater(effect, 1e-2)

    def test_edits_leave_earlier_tokens_alone(self) -> None:
        """Every edit starts with one token of a row, and no block looks ahead."""

        for name in GOLDENS.CASES:
            golden = read(name)
            for row in range(len(GOLDENS.ROWS)):
                first = min(column for edited, column, _ in GOLDENS.BENDS if edited == row)
                before = golden["logits"][row][:first]
                for point, rows in golden["edits"].items():
                    with self.subTest(case=name, point=point, row=row):
                        pairs = [pair for pair in zip(rows[row][:first], before) if pair[1] is not None]
                        self.assertTrue(pairs)
                        self.assertLess(max(abs(after - value) for after, value in pairs), 1e-5)


class NumberTests(unittest.TestCase):
    """Check the numbers that the Rust test computes as well."""

    def test_seeded_values_depend_on_the_name_alone(self) -> None:
        """Values are multiples of 2**-25 in the documented range."""

        values = GOLDENS.seeded_values("lm_head.weight", 200)
        self.assertEqual(values[:50], GOLDENS.seeded_values("lm_head.weight", 50))
        self.assertNotEqual(values[:50], GOLDENS.seeded_values("lm_head.bias", 50))
        self.assertTrue(all(-0.25 <= value < 0.25 and (value * 2**25).is_integer() for value in values))
        self.assertLess(min(values), -0.2)
        self.assertGreater(max(values), 0.2)

    def test_the_first_fitting_entry_adjusts_a_weight(self) -> None:
        """Later entries, whose endings also fit, do not count."""

        weights = [[".norm.weight", 2.0, 1.0], ["", 0.5, 0.0]]
        seeds = GOLDENS.seeded_values("layer.norm.weight", 4)
        self.assertEqual(
            GOLDENS.adjusted_values("layer.norm.weight", 4, weights),
            [GOLDENS.single(2.0 * seed + 1.0) for seed in seeds],
        )
        seeds = GOLDENS.seeded_values("layer.weight", 4)
        self.assertEqual(GOLDENS.adjusted_values("layer.weight", 4, weights), [0.5 * seed for seed in seeds])

    def test_checksum_weights_differ(self) -> None:
        """No two of the first thousand positions share a weight, and none dominates."""

        weights = [GOLDENS.checksum_weight(index) for index in range(1000)]
        self.assertTrue(all(-0.5 <= weight < 0.5 for weight in weights))
        ordered = sorted(weights)
        self.assertGreater(min(high - low for low, high in zip(ordered, ordered[1:])), 1e-4)

    def test_published_names_split_experts(self) -> None:
        """The backbone has its published name, and stacked experts become single matrices."""

        name = GOLDENS.checkpoint_name
        self.assertEqual(name("model.layers.0.norm.weight"), ("backbone.layers.0.norm.weight", False))
        self.assertEqual(name("lm_head.weight"), ("lm_head.weight", False))
        self.assertEqual(
            name("model.layers.1.mixer.experts.up_proj"),
            ("backbone.layers.1.mixer.experts.{}.up_proj.weight", True),
        )


if __name__ == "__main__":
    unittest.main()
