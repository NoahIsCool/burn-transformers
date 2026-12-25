"""Tests of the tool that proves tensor code from assumptions about Burn."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verus_assumptions as TOOL

# A stand-in for the prover. It answers from the file `answers.json` beside it, by crate
# (`burn` for the assumptions, `harness` for the harness) and by whether the run is strict.
FAKE_VERUS = '''#!{python}
import json, sys
from pathlib import Path
arguments = sys.argv[1:]
answers = json.loads(Path(__file__).with_name("answers.json").read_text())
subject = "burn" if "--crate-name" in arguments else "harness"
strict = "--no-cheating" in arguments
if strict != ("--error-format=json" in arguments):
    sys.exit("a strict run must report its errors as JSON")
answer = answers[subject + (" strict" if strict else "")]
sys.stdout.write(answer["stdout"])
sys.stderr.write("\\n".join(answer["stderr"]) + "\\n")
sys.exit(answer["status"])
'''


def rejection(line: int, source: str, file: str = TOOL.ASSUMPTIONS, message: str = TOOL.REJECTION) -> str:
    """One error of a strict run, as Verus writes it."""

    return json.dumps({"level": "error", "message": message, "rendered": f"error: {message}", "spans": [
        {"file_name": file, "line_start": line, "is_primary": True, "text": [{"text": source}]},
    ]})


ABORT = json.dumps({"level": "error", "message": "aborting due to 2 previous errors", "spans": []})
SLICE = rejection(7, "        pub fn slice(self) -> (result: Self)")
VALUE = rejection(3, "        pub uninterp spec fn at(&self, index: Seq<int>) -> K::Value;")


class VerusAssumptionsTests(unittest.TestCase):
    """The tool accepts a proof only if the prover lists the assumptions, all in the one file."""

    def setUp(self):
        """Prepare a crate directory and a prover that proves everything from two assumptions."""

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.crate = Path(directory.name).resolve()
        (self.crate / "verus/assumed").mkdir(parents=True)
        (self.crate / TOOL.ASSUMPTIONS).write_text("//! Assumptions.\n")
        self.verus = self.crate / "verus-stand-in"
        self.verus.write_text(FAKE_VERUS.replace("{python}", sys.executable))
        self.verus.chmod(0o755)
        self.answers = {
            "burn": self.answer(stdout="verification results:: 2 verified, 0 errors\n"),
            "burn strict": self.answer(1, [VALUE, SLICE, ABORT]),
            "harness": self.answer(stdout="note: x\nverification results:: 41 verified, 0 errors\n"),
            "harness strict": self.answer(1, [SLICE, VALUE, ABORT]),
        }

    @staticmethod
    def answer(status: int = 0, stderr: list[str] | None = None, stdout: str = "") -> dict:
        """What the stand-in prints for one kind of run."""

        return {"status": status, "stderr": stderr or [], "stdout": stdout}

    def prove(self) -> tuple[dict[str, int], str]:
        """Run the tool with the prepared answers."""

        (self.crate / "answers.json").write_text(json.dumps(self.answers))
        return TOOL.prove(str(self.verus), self.crate, "verus/tensors.rs")

    def test_a_proof_from_listed_assumptions_passes(self):
        """The result names every assumption with its line, and carries Verus's own result line."""

        self.assertEqual(self.prove(), ({"slice": 7, "at": 3}, "verification results:: 41 verified, 0 errors"))

    def test_a_failed_proof_is_reported(self):
        """Errors in the assumptions file or in the harness end the run."""

        for subject in ("burn", "harness"):
            for answer in (self.answer(1, ["error: postcondition not satisfied"]),
                           self.answer(stdout="verification results:: 40 verified, 1 errors\n"),
                           self.answer()):
                with self.subTest(subject=subject, answer=answer):
                    proved, self.answers[subject] = self.answers[subject], answer
                    with self.assertRaisesRegex(ValueError, "does not verify"):
                        self.prove()
                    self.answers[subject] = proved

    def test_an_assumption_outside_the_file_is_rejected(self):
        """Neither the harness nor an included source may assume anything itself."""

        for file in ("verus/tensors.rs", "verus/../src/layout.rs", "verus/assumed/other.rs"):
            with self.subTest(file=file):
                self.answers["harness strict"]["stderr"] = [SLICE, VALUE, rejection(9, "pub fn free()", file)]
                with self.assertRaisesRegex(ValueError, "assumption outside"):
                    self.prove()

    def test_other_errors_of_a_strict_run_are_rejected(self):
        """`assume`, `admit`, and anything unknown are no assumption about an operation."""

        for subject in ("burn strict", "harness strict"):
            with self.subTest(subject=subject):
                answer = self.answers[subject]
                answer["stderr"].append(rejection(9, "assume(false);", message="assume/admit not allowed with --no-cheating"))
                with self.assertRaisesRegex(ValueError, "unexpected error"):
                    self.prove()
                answer["stderr"].pop()

    def test_only_operations_and_terms_of_the_model_may_be_assumed(self):
        """An axiom has no counterpart in Burn that a test could run."""

        for source in ("    pub axiom fn lemma_free() ensures false;", "    pub proof fn lemma_free()", "    impl Tensor {"):
            with self.subTest(source=source):
                self.answers["harness strict"]["stderr"] = [SLICE, VALUE, rejection(9, source)]
                with self.assertRaisesRegex(ValueError, "no operation of Burn"):
                    self.prove()

    def test_an_unused_assumption_is_rejected(self):
        """The file states no more than the proofs need."""

        self.answers["burn strict"]["stderr"].append(rejection(9, "        pub fn free(self) -> (result: Self)"))
        with self.assertRaisesRegex(ValueError, "more than verus/tensors.rs uses: free"):
            self.prove()

    def test_a_strict_run_without_rejections_is_no_evidence(self):
        """If the prover stopped listing assumptions, the tool must not pass silently."""

        self.answers["harness strict"] = self.answer(stdout="verification results:: 41 verified, 0 errors\n")
        with self.assertRaisesRegex(ValueError, "lists no assumption"):
            self.prove()

    def test_listed_assumptions_are_read_back(self):
        """The release gate records the names on the output's `assumes` lines."""

        log = "assumes verus/assumed/burn.rs:3 at\nassumes verus/assumed/burn.rs:7 slice\nverification results:: 41 verified, 0 errors\n"
        self.assertEqual(TOOL.listed_assumptions(log), ["at", "slice"])


if __name__ == "__main__":
    unittest.main()
