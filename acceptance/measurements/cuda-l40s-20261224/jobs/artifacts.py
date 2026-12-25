#!/usr/bin/env python3
"""List the test executables in Cargo's JSON build messages as ``name=path`` lines.

Usage: artifacts.py <messages.json>

Reads the output of ``cargo test --no-run --message-format=json`` and prints one line per
test executable, the library's unit tests under the name ``lib``. When Cargo reports a
target twice (a fresh and a rebuilt artifact), the last one wins. Written for the
cluster's system Python 3.6, so it uses nothing newer.
"""
import json
import sys


def executables(lines):
    """Map each test target's name to its executable, from an iterable of JSON lines."""
    found = {}
    for line in lines:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict) or message.get("reason") != "compiler-artifact":
            continue
        if not message.get("executable") or not message.get("profile", {}).get("test"):
            continue
        target = message["target"]
        name = "lib" if "lib" in target.get("kind", []) else target["name"]
        found[name] = message["executable"]
    return found


def main(arguments):
    """Print the executables named in the file ``arguments[0]``, sorted by target name."""
    with open(arguments[0], encoding="utf-8") as handle:
        found = executables(handle)
    for name in sorted(found):
        print("{}={}".format(name, found[name]))


if __name__ == "__main__":
    main(sys.argv[1:])
