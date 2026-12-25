#!/usr/bin/env python3
"""List the Cargo cache files that an offline build of a lockfile needs.

Usage: crates.py Cargo.lock PRESENT > FILES

``PRESENT`` names the crate files that the build host already has, one
``name-version.crate`` per line. The script prints, relative to
``$CARGO_HOME/registry``, the files of every crates.io package of the lockfile
that is missing there: the crate archive and its entry in the sparse index
cache. ``rerun.sh`` copies them from the local cache, so the build host never
contacts a registry. A lockfile package from another source is an error,
because this copy could not provide it.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
# Cargo names a registry's folders after its host and a hash of its URL.
FOLDER = "index.crates.io-1949cf8c6b5b557f"


def packages(lockfile: str) -> list[tuple[str, str]]:
    """``(name, version)`` of every registry package, in lockfile order."""
    found = []
    for package in tomllib.loads(lockfile)["package"]:
        source = package.get("source")
        if source is None:
            continue
        if source != REGISTRY:
            raise ValueError(f"{package['name']} comes from {source}, which this script cannot copy")
        found.append((package["name"], package["version"]))
    return found


def index_entry(name: str) -> str:
    """Path of a crate's entry in the sparse index cache, by Cargo's naming rule."""
    lower = name.lower()
    if len(lower) <= 2:
        return f"{len(lower)}/{lower}"
    if len(lower) == 3:
        return f"3/{lower[0]}/{lower}"
    return f"{lower[:2]}/{lower[2:4]}/{lower}"


def missing_files(lockfile: str, present: set[str]) -> list[str]:
    """Registry files of the packages whose archives are not in ``present``."""
    files = []
    for name, version in packages(lockfile):
        archive = f"{name}-{version}.crate"
        if archive not in present:
            files.append(f"cache/{FOLDER}/{archive}")
            files.append(f"index/{FOLDER}/.cache/{index_entry(name)}")
    # Two versions of one crate share an index entry.
    return list(dict.fromkeys(files))


def main(arguments: list[str]) -> int:
    """Prints the missing files."""
    lockfile, present = arguments
    names = {line.strip() for line in Path(present).read_text(encoding="utf-8").splitlines()}
    for file in missing_files(Path(lockfile).read_text(encoding="utf-8"), names):
        print(file)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
