"""Validate the record of the GGUF import comparisons without model files."""

import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "acceptance/measurements/gguf-import-20261224.json"

# Block types that the import decodes, by the names that it reports.
DECODED = {
    "f32", "f16", "bf16", "f64", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "q2_K", "q3_K", "q4_K", "q5_K", "q6_K",
    "iq4_nl", "iq4_xs", "mxfp4",
}


class GgufImportRecordTests(unittest.TestCase):
    """Keep the record consistent with the tests that it names and the text that quotes it."""

    @classmethod
    def setUpClass(cls):
        """Read only committed files, never models."""
        cls.record = json.loads(RECORD.read_text())
        cls.artifact_tests = (ROOT / "tests/gguf_artifacts.rs").read_text()
        text = (ROOT / "ARCHITECTURE_COMPATIBILITY.md").read_text()
        cls.section = re.sub(r"\s+", " ", text.split("### GGUF files\n")[1].split("\n## ")[0])

    def test_record_is_evidence_not_a_support_declaration(self):
        """The record names its sources and advertises nothing."""
        self.assertEqual(self.record["schema_version"], 1)
        self.assertFalse(self.record["advertised_supported"])
        for run in self.record["runs"].values():
            self.assertRegex(run["source_commit"], r"^[0-9a-f]{40}$")
        generator = (ROOT / "scripts/llama_cpp_logits.cpp")
        if generator.exists():  # The published crate leaves it out.
            self.assertIn(self.record["llama_cpp_commit"], generator.read_text())

    def test_logits_meet_the_requirements_of_their_tests(self):
        """Unquantized files are exact, and the others stay within the tolerance of the test."""
        tolerance = float(re.search(r"LLAMA_CPP_TOLERANCE: f32 = (\S+);", self.artifact_tests)[1])
        for entry in self.record["logits"] + self.record["repeated"]["logits"]:
            with self.subTest(file=entry["file"], host=entry["host"]):
                self.assertIn(f"fn {entry['test']}()", self.artifact_tests)
                self.assertIn(entry["host"], self.record["runs"])
                self.assertGreater(entry["positions"], 0)
                for digests in (entry["reference"]["sha256"], entry["file_sha256"]):
                    for digest in [digests] if isinstance(digests, str) else digests:
                        self.assertRegex(digest, r"^[0-9a-f]{64}$")
                if entry["test"] == "quantized_files_reproduce_the_logits_of_llama_cpp":
                    self.assertEqual(entry["tolerance"], tolerance)
                    self.assertLess(entry["largest_difference"], tolerance)
                else:
                    self.assertEqual(entry["largest_difference"], 0)

    def test_every_decoded_type_is_compared_or_listed_as_unmeasured(self):
        """Only F64, which no converter writes, lacks a comparison with real weights."""
        stored = {kind["type"] for entry in self.record["logits"] for kind in entry["storage"]}
        self.assertEqual(DECODED - stored, {"f64"})
        self.assertLessEqual(stored, DECODED)
        self.assertTrue(any(line.startswith("F64 ") for line in self.record["not_measured"]))

    def test_documentation_quotes_the_record(self):
        """The guide's figures are those of the record, rounded up."""
        quantized = [entry for entry in self.record["logits"] if "tolerance" in entry]
        largest = max(entry["largest_difference"] for entry in quantized)
        quoted = float(re.search(r"differ from llama\.cpp's by at most `([\d.e-]+)`", self.section)[1])
        self.assertLessEqual(largest, quoted)
        self.assertLess(quoted, 1.02 * largest)
        self.assertEqual({entry["positions"] for entry in quantized}, {36})
        self.assertIn("in one sequence of 36 tokens, if llama.cpp computes in F32", self.section)
        files = self.record["tokenizers"]["files"]
        self.assertEqual({entry["different_ids"] for entry in files}, {0})
        self.assertEqual({entry["texts"] for entry in files}, {10025})
        self.assertIn("10,025 texts", self.section)
        self.assertIn(f"The tokenizers of {len(files)} files", self.section)
        self.assertIn(f"{sum(entry.get('published', False) for entry in files)} of these files are published",
                      self.section)
        published = self.record["inventories"]["published"]["files"]
        refused = [entry for entry in published if entry.get("refused")]
        self.assertIn(f"{len(published) - len(refused)} of {len(published)} published files", self.section)

    def test_the_repetition_agrees_with_the_first_runs(self):
        """The import after its last changes was compared with the same files, and the guide quotes what is new."""
        repeated = self.record["repeated"]
        self.assertRegex(repeated["source_commit"], r"^[0-9a-f]{40}$")
        self.assertIn(repeated["host"], self.record["runs"])
        digests = {entry["file"]: entry["file_sha256"] for entry in self.record["logits"]}
        for entry in repeated["logits"]:
            self.assertEqual(entry["file_sha256"], digests[entry["file"]])
        others = [entry["largest_difference"] for entry in repeated["logits"] if "note" in entry]
        self.assertEqual(len(others), 3)
        quoted = float(re.search(r"In three more sequences of 36 tokens, .* within `([\d.e-]+)`", self.section)[1])
        self.assertLessEqual(max(others), quoted)
        self.assertLess(quoted, 1.02 * max(others))
        files = {entry["file"]: entry for entry in self.record["tokenizers"]["files"]}
        tokenizers = repeated["tokenizers"]
        self.assertEqual((tokenizers["texts"], tokenizers["different_ids"]), (10025, 0))
        self.assertLessEqual(set(tokenizers["files"]), set(files))
        published = {name for name, entry in files.items() if entry.get("published")}
        self.assertLessEqual(published, set(tokenizers["files"]))
        inventories = repeated["inventories"]
        self.assertEqual(inventories["published"],
                         {"files": len(self.record["inventories"]["published"]["files"]), "different_results": 0})
        refused = [entry["architecture"] for entry in inventories["further"]["files"] if entry.get("refused")]
        self.assertEqual((len(inventories["further"]["files"]), refused), (7, ["clip"]))
        guide = re.sub(r"\s+", " ", (RECORD.parent / "README.md").read_text())
        compared = len(tokenizers["files"]) + len(tokenizers["further"])
        headers = inventories["published"]["files"] + len(inventories["further"]["files"])
        self.assertIn(f"{compared} tokenizers, and {headers} headers again", guide)
        self.assertIn("Of seven more, among them files of gpt-oss-120b and Gemma 3 27B, it plans six", self.section)
        self.assertLess(max(repeated["loading"]["seconds"].values()), 60)

    def test_the_reference_is_not_the_default_path_of_llama_cpp(self):
        """The guide says how far that path is from the one that was compared."""
        path = self.record["llama_cpp_default_path"]
        self.assertIn(path["host"], self.record["runs"])
        self.assertIn(path["file_sha256"], [entry["file_sha256"] for entry in self.record["logits"]])
        self.assertEqual({entry["positions"] for entry in path["sequences"]}, {36})
        largest = max(entry["largest_difference"] for entry in path["sequences"])
        quoted = float(re.search(r"its own F32 mode by up to `([\d.]+)` in these three sequences", self.section)[1])
        self.assertEqual(len(path["sequences"]), 3)
        self.assertEqual(quoted, round(largest, 2))

    def test_loading_rates_follow_from_the_times(self):
        """A file of two gigabytes loads in a few seconds."""
        loading = self.record["loading"]
        self.assertEqual({run["dtype"] for run in loading["runs"]}, {"F32", "F16"})
        for run in loading["runs"]:
            self.assertLess(run["payload_bytes"], loading["file_bytes"])
            self.assertLess(run["seconds"], 60)


if __name__ == "__main__":
    unittest.main()
