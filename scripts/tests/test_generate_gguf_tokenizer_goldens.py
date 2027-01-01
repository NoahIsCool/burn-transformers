"""Pure tests for the GGUF tokenizer-golden generator."""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "generate_gguf_tokenizer_goldens.py"
SPEC = importlib.util.spec_from_file_location("generate_gguf_tokenizer_goldens", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)


def token(content: str, **changes: bool) -> dict[str, object]:
    """Describe an added token as ``tokenizer.json`` does."""

    flags = dict.fromkeys(("single_word", "lstrip", "rstrip", "normalized"), False)
    return {"id": 0, "content": content, **flags, "special": True, **changes}


class GgufTokenizerGoldenTests(unittest.TestCase):
    """Check the committed goldens and the helpers without llama.cpp."""

    def test_every_original_is_converted(self) -> None:
        """Both fixtures have the same cases, and the goldens name their pins."""

        originals = json.loads(GENERATOR.ORIGINALS.read_text(encoding="utf-8"))
        goldens = json.loads(GENERATOR.GOLDENS.read_text(encoding="utf-8"))
        self.assertEqual(list(originals), list(goldens["cases"]))
        self.assertEqual(goldens["generator"], "scripts/generate_gguf_tokenizer_goldens.py")
        self.assertEqual(goldens["llama_cpp_commit"], GENERATOR.LLAMA_CPP_COMMIT)
        self.assertEqual(goldens["versions"], GENERATOR.VERSIONS)
        self.assertEqual(goldens["texts"], list(GENERATOR.TEXTS))
        for name, original in originals.items():
            with self.subTest(name=name):
                self.assertRegex(original["commit"], "^[0-9a-f]{40}$")
                self.assertEqual(set(original["pipeline"]), set(GENERATOR.PIPELINE))
                case = goldens["cases"][name]
                self.assertIn(case["vocabulary"], goldens["vocabularies"])
                self.assertTrue(base64.b64decode(case["gguf"], validate=True).startswith(b"GGUF"))

    def test_the_byte_vocabulary_is_reproducible(self) -> None:
        """Training needs no packages, so it can be repeated here."""

        goldens = json.loads(GENERATOR.GOLDENS.read_text(encoding="utf-8"))
        vocabulary = GENERATOR.byte_vocabulary()
        self.assertEqual(vocabulary, goldens["vocabularies"]["bytes"])
        symbols = GENERATOR.byte_symbols()
        self.assertEqual(len(set(symbols)), 256)
        self.assertEqual((symbols[ord("A")], symbols[ord(" ")]), ("A", "\u0120"))
        self.assertEqual(vocabulary["tokens"][:256], symbols)

    def test_the_most_frequent_pair_is_merged_first(self) -> None:
        """Equally frequent pairs are taken in alphabetical order."""

        merges = GENERATOR.train([list("abab"), list("cabx")], 3)
        self.assertEqual(merges, [("a", "b"), ("ab", "ab"), ("ab", "x")])
        self.assertEqual(GENERATOR.train([["a"]], 3), [])

    def test_templates_get_the_numbers_of_the_toy_vocabulary(self) -> None:
        """Only the token numbers of a template change."""

        template = {
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}},
        }
        numbered = GENERATOR.number_ids(template, {"<s>": 7})
        self.assertEqual(numbered["special_tokens"]["<s>"]["ids"], [7])
        self.assertEqual(numbered["single"], template["single"])

    def test_an_original_is_recorded_without_its_vocabulary(self) -> None:
        """Tokens with a role and two more of every kind are kept."""

        names = [f"<{letter}>" for letter in "abcde"]
        added = [token(name) for name in names] + [token("tool", special=False)]
        options = argparse.Namespace(
            also=["<e>"], source="o/n", commit="0" * 40, architecture="A", pre="p"
        )
        with tempfile.TemporaryDirectory() as directory:
            options.folder = Path(directory)
            model = {"type": "BPE", "vocab": {"a": 0}, "merges": []}
            tokenizer = {"added_tokens": added, "normalizer": None, "model": model}
            settings = {"eos_token": {"content": "<d>"}, "bos_token": None, "add_bos_token": True}
            for name, document in (("tokenizer", tokenizer), ("tokenizer_config", settings)):
                path = options.folder / f"{name}.json"
                path.write_text(json.dumps(document), encoding="utf-8")
            found = GENERATOR.record(options)
            self.assertEqual(
                [entry["content"] for entry in found["added_tokens"]],
                ["<a>", "<b>", "<d>", "<e>", "tool"],
            )
            self.assertEqual(found["roles"], {"eos_token": "<d>"})
            self.assertEqual(found["settings"], {"add_bos_token": True})
            self.assertEqual(found["model"], {"type": "BPE"})

            options.also = ["<z>"]
            with self.assertRaisesRegex(SystemExit, "not among"):
                GENERATOR.record(options)
            tokenizer["added_tokens"] = [token("<a>", lstrip=True)]
            path = options.folder / "tokenizer.json"
            path.write_text(json.dumps(tokenizer), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "cannot express"):
                GENERATOR.record(options)

    def test_an_unpinned_converter_is_refused(self) -> None:
        """A checkout at another commit stops before anything is imported."""

        with tempfile.TemporaryDirectory() as directory:
            checkout, other = Path(directory) / "checkout", Path(directory) / "other"
            commit = new_repository(checkout)
            new_repository(other)
            with self.assertRaisesRegex(SystemExit, f"is at {commit}, expected"):
                GENERATOR.require_pins(checkout)
            # A test run may inherit the variables that name somebody's repository.
            with mock.patch.dict(os.environ, {"GIT_DIR": str(other / ".git")}):
                before = new_repository(other)
                with self.assertRaisesRegex(SystemExit, f"is at {commit}, expected"):
                    GENERATOR.require_pins(checkout)
                new_repository(Path(directory) / "third")
            self.assertEqual(new_repository(other, commits=0), before)


def new_repository(folder: Path, commits: int = 1) -> str:
    """Create a repository in `folder`, or extend it, by empty commits, and return its newest commit.

    Ignores inherited Git variables: with a GIT_DIR, the commits would go into that repository.
    """

    folder.mkdir(exist_ok=True)
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    environment |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}

    def git(*arguments: str) -> str:
        """Return the output of a Git command in the folder."""

        command = ["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@localhost", *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True, env=environment).stdout.strip()

    git("init", "--quiet")
    for number in range(commits):
        git("commit", "--quiet", "--allow-empty", "-m", f"empty {number}")
    return git("rev-parse", "HEAD")


if __name__ == "__main__":
    unittest.main()
