"""Pure tests for the GGUF model-golden generator."""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from repository_evidence import repository_evidence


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

        committed = sorted(path.stem for path in repository_evidence(GOLDENS).glob("*.json"))
        self.assertEqual(committed, sorted(GENERATOR.CASES))
        for name, case in GENERATOR.CASES.items():
            with self.subTest(name=name):
                golden = json.loads((GOLDENS / f"{name}.json").read_text(encoding="utf-8"))
                self.assertEqual(golden["generator"], "scripts/generate_gguf_model_goldens.py")
                self.assertEqual(golden["llama_cpp_commit"], GENERATOR.LLAMA_CPP_COMMIT)
                self.assertEqual(golden["purpose"], case.purpose)
                self.assertEqual(golden["token_ids"], list(GENERATOR.TOKEN_IDS))
                self.assertEqual(golden["unstored"], case.unstored)
                reference = GENERATOR.TRANSFORMERS_VERSION if case.model_type else None
                self.assertEqual(golden["transformers"], reference)
                rows = len(GENERATOR.TOKEN_IDS) * len(GENERATOR.TOKENS)
                self.assertEqual(golden["logits"] and len(golden["logits"]), reference and rows)

    def test_the_files_are_gguf_and_the_tensors_have_content(self) -> None:
        """Every file starts with the magic, and every tensor has a digest or values."""

        folder = repository_evidence(GOLDENS)
        for name in GENERATOR.CASES:
            with self.subTest(name=name):
                golden = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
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

    def test_changes_descend_into_objects_of_the_text_model(self) -> None:
        """A change replaces settings one by one and leaves the original alone."""

        rope = {"rope_type": "default", "rope_theta": 1.0}
        config = {"text_config": {"rope_parameters": rope, "hidden_act": "silu"}, "depth": 1}
        change = {"rope_parameters": {"rope_type": "dynamic"}, "hidden_act": "gelu"}
        found = GENERATOR.changed(config, change)
        expected = {"rope_type": "dynamic", "rope_theta": 1.0}
        self.assertEqual(found["text_config"], {"rope_parameters": expected, "hidden_act": "gelu"})
        self.assertEqual(found["depth"], 1)
        self.assertEqual(rope["rope_type"], "default")
        flat = GENERATOR.changed({"rope_parameters": None}, {"rope_parameters": rope})
        self.assertEqual(flat, {"rope_parameters": rope})

    def test_every_setting_has_other_values_of_its_kind(self) -> None:
        """The sweep tries at least one value that differs from the original."""

        config = {"a": 1, "b": {"c": 0.0, "d": {"e": "x"}}}
        self.assertEqual(list(GENERATOR.leaves(config)), [("a", 1), ("b.c", 0.0), ("b.d.e", "x")])
        for name, value, expected in [
            ("use_cache", True, [False]),
            ("sliding_window", 4, [5, 8]),
            ("sliding_window", 0, [1, 7]),
            ("factor", 0.0, [1.0]),
            ("sliding_window", None, [4, True, 0.5]),
            ("hidden_act", "gelu", ["relu"]),
            ("model_type", "llama", []),
            ("layer_types", ["linear_attention"], [["full_attention"]]),
            ("layer_types", ["full_attention"], [["sliding_attention"]]),
            ("eos_token_id", [2, 3], [[3, 3], [4, 3], [2, 4], [2, 6]]),
            ("no_rope_layers", [], []),
        ]:
            with self.subTest(name=name, value=value):
                self.assertEqual(GENERATOR.alternatives(name, value), expected)

    def test_the_sweep_finds_what_the_files_do_not_show(self) -> None:
        """A setting is dropped if a file stays the same, but not if the converter fails."""

        config = {
            "hidden_act": "silu",
            "hidden_size": 8,
            "head_dim": 4,
            "rope_parameters": {"rope_type": "yarn", "factor": 2.0, "beta_fast": 32.0},
        }

        def convert(_name: str, _case: Any, _source: Path, config: Any = config) -> dict[str, bytes]:
            """Store some settings, refuse others, and drop the rest."""

            if config["head_dim"] != 4:
                raise NotImplementedError("the width of a head")
            stored = [config["hidden_size"], config["rope_parameters"]["factor"]]
            return {"model.gguf": json.dumps(stored).encode()}

        with (
            mock.patch.object(GENERATOR, "original_model", lambda *_: (config, None)),
            mock.patch.object(GENERATOR, "convert", convert),
            mock.patch.object(GENERATOR, "convert_with", convert),
        ):
            dropped = GENERATOR.dropped_settings("llama3")
        absent = GENERATOR.YARN_SETTINGS.keys() - {"beta_fast"}
        names = {"hidden_act", "rope_parameters.rope_type", "rope_parameters.beta_fast"}
        self.assertEqual(dropped.keys(), names | {f"rope_parameters.{name}" for name in absent})
        self.assertEqual(dropped["hidden_act"], ["gelu", "relu"])

    def test_the_sweep_fails_for_settings_that_no_case_names(self) -> None:
        """What a case or a shared list names passes; anything else is reported."""

        def swept(dropped: dict[str, list[Any]]) -> tuple[int, str]:
            """Return the status and the report of a sweep."""

            report = io.StringIO()
            with (
                mock.patch.object(GENERATOR, "dropped_settings", lambda _: dropped),
                contextlib.redirect_stderr(report),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                return GENERATOR.sweep(["qwen2"]), report.getvalue()

        known = {"hidden_act": ["gelu"], "layer_types": [[]], "use_cache": [False]}
        self.assertEqual(swept(known | {"tie_word_embeddings": [True]}), (0, ""))
        status, report = swept(known | {"norm_topk_prob": [True]})
        self.assertEqual(status, 1)
        self.assertEqual(report, "qwen2: norm_topk_prob is dropped, also as [True]\n")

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
            checkout, other = Path(directory) / "checkout", Path(directory) / "other"
            commit = new_repository(checkout)
            new_repository(other)
            with self.assertRaisesRegex(SystemExit, f"is at {commit}, expected"):
                GENERATOR.require_commit(checkout)
            # A test run may inherit the variables that name somebody's repository.
            with mock.patch.dict(os.environ, {"GIT_DIR": str(other / ".git")}):
                before = new_repository(other)
                with self.assertRaisesRegex(SystemExit, f"is at {commit}, expected"):
                    GENERATOR.require_commit(checkout)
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
