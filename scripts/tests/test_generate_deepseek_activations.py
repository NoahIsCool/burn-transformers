"""Pure tests for the generator of the official DeepSeek activations and its committed file."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import re
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "generate_deepseek_activations.py"
SPEC = importlib.util.spec_from_file_location("generate_deepseek_activations", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)


def small_file() -> dict:
    """A file with two calls of one point in one case."""

    return {
        "purpose": "A test.",
        "generator": dict(GENERATOR.PINNED_VERSIONS),
        "program": [{"operation": "reorder", "rows": [1, 0]}],
        "cases": {"tiny": {"points": ["logits"], "calls": [[[0.5, -20.0]], [[1.25, 3.0]]]}},
    }


class DeepseekActivationTests(unittest.TestCase):
    """Check the generator without importing PyTorch or Transformers."""

    def test_coefficients_follow_the_documented_formula(self) -> None:
        """`(2 ((7919 i + 13) mod 10007) - 10007) / 10007` for the first indices, by hand."""

        self.assertEqual(GENERATOR.weight(0), (2 * 13 - 10007) / 10007)
        self.assertEqual(GENERATOR.weight(1), (2 * 7932 - 10007) / 10007)
        self.assertEqual(GENERATOR.weight(2), (2 * (15851 - 10007) - 10007) / 10007)
        # The indices of the longest call: five columns.
        weights = {GENERATOR.weight(i) for i in range(5 * GENERATOR.TOKEN_STRIDE)}
        self.assertEqual(len(weights), 5 * GENERATOR.TOKEN_STRIDE, "no two numbers share one")
        self.assertTrue(all(0 < abs(weight) < 1 for weight in weights))

    def test_a_fingerprint_depends_on_the_place_of_every_number(self) -> None:
        """Column `c` starts at coefficient `256 c`, and exchanged numbers are noticed."""

        weight = GENERATOR.weight
        shown = GENERATOR.fingerprint([(0, [2.0, -1.0]), (3, [4.0])])
        self.assertAlmostEqual(shown, 2 * weight(0) - weight(1) + 4 * weight(768), places=15)
        for other in ([(0, [-1.0, 2.0]), (3, [4.0])], [(3, [2.0, -1.0]), (0, [4.0])],
                      [(0, [2.0, -1.0]), (2, [4.0])]):
            with self.subTest(other=other):
                self.assertGreater(abs(GENERATOR.fingerprint(other) - shown), 1e-3)
        self.assertEqual(GENERATOR.fingerprint([]), 0.0)
        with self.assertRaises(AssertionError):
            GENERATOR.fingerprint([(0, [0.0] * (GENERATOR.TOKEN_STRIDE + 1))])

    def test_the_program_edits_tokens_that_later_calls_still_read(self) -> None:
        """Every edit has a token, later calls read it, and one row loses its edits."""

        # Whether a call edited it, for every token that a row holds.
        rows: list[list[bool]] = [[], []]
        edited: list[list[int]] = [[], []]
        appended = 0
        for step in GENERATOR.PROGRAM:
            if step["operation"] == "truncate":
                rows = [row[:length] for row, length in zip(rows, step["lengths"], strict=True)]
            elif step["operation"] == "reorder":
                rows = [rows[row] for row in step["rows"]]
            else:
                shape = {(len(tokens), len(cells))
                         for tokens, cells in zip(step["tokens"], step["valid"], strict=True)}
                self.assertEqual(len(shape), 1)
                points = [edit["point"] for edit in step["edits"]]
                self.assertEqual(len(points), len(set(points)))
                for edit in step["edits"]:
                    self.assertTrue(step["valid"][edit["row"]][edit["column"]])
                for row, cells in enumerate(step["valid"]):
                    changed = {edit["column"] for edit in step["edits"] if edit["row"] == row}
                    rows[row] = rows[row] + [column in changed
                                             for column, cell in enumerate(cells) if cell]
                    self.assertLessEqual(len(rows[row]), GENERATOR.KEY_STRIDE)
                appended += 1
                edited = [[*counts, sum(row)] for counts, row in zip(edited, rows, strict=True)]
        self.assertEqual(appended, 7)
        # Edited tokens of the first and the second row of the batch after every call.
        self.assertEqual(edited, [[0, 0, 1, 3, 3, 0, 2], [0, 0, 1, 2, 2, 2, 0]])

    def test_the_program_edits_every_kind_of_activation_once(self) -> None:
        """All that the crate shows can be edited but the chosen experts; logits are no point."""

        committed = json.loads(GENERATOR.OUTPUT.read_text(encoding="utf-8"))
        kinds = {re.sub(r"\.\d+\.", ".", point) for case in committed["cases"].values()
                 for point in case["points"]}
        edits = [re.sub(r"\.\d+\.", ".", edit["point"])
                 for step in GENERATOR.PROGRAM for edit in step.get("edits", ())]
        self.assertEqual(sorted(edits), sorted(kinds - {"decoder.layers.mlp.expert_ids", "logits"}))

    def test_the_committed_file_belongs_to_this_generator(self) -> None:
        """It holds every call of the program for every case, in finite numbers."""

        text = GENERATOR.OUTPUT.read_text(encoding="utf-8")
        committed = json.loads(text)
        self.assertEqual(GENERATOR.render(committed), text)
        self.assertEqual(committed["program"], json.loads(json.dumps(GENERATOR.PROGRAM)))
        self.assertEqual(committed["generator"], GENERATOR.PINNED_VERSIONS)
        self.assertEqual(tuple(committed["cases"]), GENERATOR.CASES)
        calls = sum(step["operation"] == "append" for step in GENERATOR.PROGRAM)
        for name, case in committed["cases"].items():
            with self.subTest(case=name):
                points = case["points"]
                self.assertEqual(len(points), len(set(points)))
                self.assertEqual((points[0], points[-1]), ("decoder.embedding", "logits"))
                self.assertEqual(len(case["calls"]), calls)
                for call in case["calls"]:
                    self.assertEqual([len(rows) for rows in call], [2] * len(points))
                    self.assertTrue(all(math.isfinite(number) for rows in call for number in rows))
                edits = {edit["point"] for step in GENERATOR.PROGRAM
                         for edit in step.get("edits", ())}
                # Moonlight projects its queries directly.
                absent = {"decoder.layers.1.attention.query_latent"} & edits - set(points)
                self.assertEqual(edits - set(points), absent)
                self.assertEqual(bool(absent), name == "moonlight")

    def test_differences_ignore_rounding_only(self) -> None:
        """A number may move by the tolerance, relative above one, and nothing else may change."""

        committed = small_file()
        close = copy.deepcopy(committed)
        close["cases"]["tiny"]["calls"][0][0] = [0.500009, -20.0001]
        self.assertEqual(GENERATOR.differences(committed, close), [])
        moved = copy.deepcopy(committed)
        moved["cases"]["tiny"]["calls"][1][0][1] = 3.0001
        problems = GENERATOR.differences(committed, moved)
        self.assertEqual(len(problems), 1)
        self.assertIn("tiny call 1 logits row 1", problems[0])
        for change in ({"program": []}, {"generator": {}}, {"cases": {}}):
            with self.subTest(change=change):
                key = next(iter(change))
                self.assertEqual(GENERATOR.differences(committed, committed | change), [key])
        renamed = copy.deepcopy(committed)
        renamed["cases"]["tiny"]["points"] = ["decoder.embedding"]
        self.assertEqual(GENERATOR.differences(committed, renamed), ["tiny: points or calls"])

    def test_versions_must_be_the_pinned_releases(self) -> None:
        """Pinned releases (with or without a local build suffix) pass; others stop the run."""

        GENERATOR.check_versions({"transformers": "5.2.0", "torch": "2.10.0+cpu"})
        for installed in ({"transformers": "5.3.0", "torch": "2.10.0"}, {"transformers": "5.2.0"}):
            with self.subTest(installed=installed), self.assertRaises(SystemExit):
                GENERATOR.check_versions(installed)


if __name__ == "__main__":
    unittest.main()
