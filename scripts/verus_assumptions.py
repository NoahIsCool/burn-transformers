"""Prove a Verus harness from the assumptions about Burn, and let the prover list them.

Most harnesses run with ``--no-cheating``, which rejects every assumption. Code that calls
Burn can only be proved from assumptions about what Burn's operations do, and all of these
stand in one file, ``verus/assumed/burn.rs``. This tool proves a harness from that file:

1. It checks the file and exports it as a crate named ``burn``.
2. It proves the harness against that crate.
3. It runs both again with ``--no-cheating``. The runs must fail, and every error must reject
   an item of that one file as an assumption. So the prover itself lists what is assumed, and
   shows that neither the harness nor any source it includes adds to it.

The tool also fails if the file holds an assumption that no harness uses. It prints one
``assumes`` line per assumption and, last, Verus's result line for the harness; the exit
status is zero only if every step succeeds::

    python3 scripts/verus_assumptions.py --verus "$VERUS" verus/tensors.rs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

CRATE = Path(__file__).resolve().parents[1]
# The only file whose items may be assumed, relative to the repository root.
ASSUMPTIONS = "verus/assumed/burn.rs"
# The harnesses that are proved from it, below ``verus/``.
HARNESSES = ("tensors.rs",)
# Flags of every run; the strict runs add STRICT_FLAGS.
FLAGS = ("--crate-type", "lib", "--triggers-mode", "silent")
STRICT_FLAGS = ("--no-cheating", "--error-format=json")
# How ``--no-cheating`` rejects a function without a proof or a definition.
REJECTION = "external_body/assume_specification not allowed with --no-cheating"
RESULT = re.compile(r"^verification results:: \d+ verified, 0 errors\s*$", re.MULTILINE)
# An assumed operation of Burn, or a term of the tensor model. An ``axiom`` or a proof function
# has no counterpart in Burn, so no test could check it.
ASSUMABLE = re.compile(r"^\s*pub (?:uninterp spec )?fn (\w+)")
LISTED = re.compile(r"^assumes (\S+):(\d+) (\w+)$", re.MULTILINE)


def run(verus: str, crate: Path, arguments: list[str]) -> subprocess.CompletedProcess:
    """Run Verus from the repository root, so that messages name repository paths."""

    return subprocess.run([verus, *FLAGS, *arguments], cwd=crate, capture_output=True, text=True, check=False)


def require_proved(completed: subprocess.CompletedProcess, subject: str) -> str:
    """Return the result line of a run without errors."""

    results = RESULT.findall(completed.stdout)
    if completed.returncode != 0 or len(results) != 1:
        raise ValueError(f"{subject} does not verify:\n{completed.stdout}{completed.stderr}")
    return results[0].strip()


def rejected_assumptions(diagnostics: str, crate: Path) -> dict[str, int]:
    """Map every assumption that a strict run rejected to its line in ASSUMPTIONS.

    Any other error means that something else is wrong or assumed, and raises ValueError.
    """

    allowed = (crate / ASSUMPTIONS).resolve()
    assumptions = {}
    for line in diagnostics.splitlines():
        if not line.startswith("{"):
            continue
        diagnostic = json.loads(line)
        if diagnostic.get("level") != "error" or diagnostic["message"].startswith("aborting due to"):
            continue
        spans = [span for span in diagnostic["spans"] if span["is_primary"]]
        if diagnostic["message"] != REJECTION or len(spans) != 1:
            raise ValueError(f"unexpected error in a strict run: {diagnostic.get('rendered') or diagnostic['message']}")
        span, = spans
        if (crate / span["file_name"]).resolve() != allowed:
            raise ValueError(f"assumption outside {ASSUMPTIONS}: {span['file_name']}:{span['line_start']}")
        name = ASSUMABLE.match(span["text"][0]["text"])
        if name is None or name.group(1) in assumptions:
            raise ValueError(f"{ASSUMPTIONS}:{span['line_start']} is no operation of Burn and no term of the model")
        assumptions[name.group(1)] = span["line_start"]
    return assumptions


def strict_run(verus: str, crate: Path, arguments: list[str], subject: str) -> dict[str, int]:
    """Repeat a successful run without assumptions, and return the ones it rejects."""

    completed = run(verus, crate, [*STRICT_FLAGS, *arguments])
    assumptions = rejected_assumptions(completed.stderr, crate)
    if completed.returncode == 0 or not assumptions:
        raise ValueError(f"the strict run of {subject} lists no assumption:\n{completed.stdout}{completed.stderr}")
    return assumptions


def prove(verus: str, crate: Path, harness: str) -> tuple[dict[str, int], str]:
    """Prove a harness, and return its assumptions with their lines, and its result line."""

    with tempfile.TemporaryDirectory(prefix="verus-assumptions-") as directory:
        exported = Path(directory) / "burn.vir"
        burn = ["--crate-name", "burn", ASSUMPTIONS]
        require_proved(
            run(verus, crate, ["--export", str(exported), "--compile", "--out-dir", directory, *burn]), ASSUMPTIONS,
        )
        tensors = ["--import", f"burn={exported}", "--extern", f"burn={directory}/libburn.rlib", harness]
        result = require_proved(run(verus, crate, tensors), harness)
        used = strict_run(verus, crate, tensors, harness)
        assumed = strict_run(verus, crate, burn, ASSUMPTIONS)
    if used != assumed:
        unused = sorted(set(assumed) - set(used))
        raise ValueError(f"{ASSUMPTIONS} assumes more than {harness} uses: {', '.join(unused)}")
    return used, result


def listed_assumptions(log: str) -> list[str]:
    """Return the names on the ``assumes`` lines of this tool's output."""

    return [name for _, _, name in LISTED.findall(log)]


def main() -> int:
    """Prove the harness that the command line names."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verus", required=True, help="the pinned Verus executable")
    parser.add_argument("harness", help="harness to prove, relative to the repository root")
    arguments = parser.parse_args()
    try:
        assumptions, result = prove(arguments.verus, CRATE, arguments.harness)
    except (OSError, ValueError) as error:
        print(f"error: {error}")
        return 1
    for name, line in sorted(assumptions.items(), key=lambda item: item[1]):
        print(f"assumes {ASSUMPTIONS}:{line} {name}")
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
