"""Checks with real Cargo that the package gate does not disturb tests of the checkout."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "check_release.py"
SPEC = importlib.util.spec_from_file_location("check_release", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GATES = importlib.util.module_from_spec(SPEC)
with mock.patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    SPEC.loader.exec_module(GATES)


@unittest.skipUnless(shutil.which("cargo"), "needs Cargo")
class PackageCopyTests(unittest.TestCase):
    """The gate's commands on a crate without dependencies."""

    def test_a_checkout_notices_edits_after_its_copy_was_tested(self):
        """A test that breaks after the gate must fail, although the copy's test passed."""

        with tempfile.TemporaryDirectory(prefix="tfm package copy ") as temporary:
            crate = Path(temporary).resolve()
            target = crate / "target"
            # Without a name of the library, Cargo itself would tell the two apart.
            (crate / "Cargo.toml").write_text(
                '[package]\nname = "fixture-crate"\nversion = "0.1.0"\nedition = "2021"\n\n'
                '[lib]\nname = "fixture"\npath = "src/lib.rs"\n')
            (crate / "src").mkdir()
            source = crate / "src/lib.rs"
            source.write_text("#[test]\nfn value() {}\n")

            def cargo(*arguments: str) -> subprocess.CompletedProcess:
                """Run Cargo in the checkout."""
                return subprocess.run(
                    ["cargo", *arguments, "--offline"], cwd=crate, capture_output=True, text=True,
                    env={**os.environ, "CARGO_TARGET_DIR": str(target)}, check=False, timeout=120)

            copy = GATES.packaged_copy_options("fixture-crate")
            manifest = target / "package/fixture-crate-0.1.0/Cargo.toml"
            for arguments in (["test"], ["package", "--allow-dirty", *copy],
                              ["test", "--manifest-path", str(manifest), "--target-dir", str(target), *copy]):
                result = cargo(*arguments)
                self.assertEqual(result.returncode, 0, result.stderr)
            source.write_text('#[test]\nfn value() { panic!("edited") }\n')
            result = cargo("test")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("edited", result.stdout)


if __name__ == "__main__":
    unittest.main()
