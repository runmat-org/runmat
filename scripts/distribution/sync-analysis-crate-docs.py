#!/usr/bin/env python3
"""Refresh the docs/simulation copies that the analysis crates package for crates.io.

docs/simulation is the source. runmat-analysis-core and runmat-analysis-language read
it from the workspace when it is present. A published package has no workspace, so
each crate carries a committed copy under `simulation/` that its build script reads
instead. This script writes those copies; `--check` fails when a copy differs from
the source (the release workflow runs it before publishing).

Copies:
- crates/runmat-analysis/core/simulation/ledger.json
- crates/runmat-analysis/language/simulation/: ledger.json plus every .md file the
  language build script embeds (the rule in `reference_markdown` below matches
  `collect` in crates/runmat-analysis/language/build.rs).
"""

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "simulation"
CORE_COPY = ROOT / "crates" / "runmat-analysis" / "core" / "simulation"
LANGUAGE_COPY = ROOT / "crates" / "runmat-analysis" / "language" / "simulation"

# Directories the language build script skips (see its `collect`).
SKIPPED_DIRS = {".artifacts", "examples", "qualification", "cases"}


def reference_markdown(root: Path) -> list[Path]:
    found = []
    for path in sorted(root.iterdir()):
        if path.is_dir():
            if path.name not in SKIPPED_DIRS:
                found.extend(reference_markdown(path))
        elif path.suffix == ".md":
            found.append(path)
    return found


def expected_files() -> dict[Path, Path]:
    """Map each copy path to its source path."""
    files = {CORE_COPY / "ledger.json": SOURCE / "ledger.json"}
    files[LANGUAGE_COPY / "ledger.json"] = SOURCE / "ledger.json"
    for source in reference_markdown(SOURCE):
        files[LANGUAGE_COPY / source.relative_to(SOURCE)] = source
    return files


def present_files() -> set[Path]:
    present = set()
    for copy_root in (CORE_COPY, LANGUAGE_COPY):
        if copy_root.exists():
            present.update(p for p in copy_root.rglob("*") if p.is_file())
    return present


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail when a copy differs from docs/simulation")
    args = parser.parse_args()

    expected = expected_files()
    stale = sorted(p for p in present_files() if p not in expected)
    differing = sorted(
        copy for copy, source in expected.items()
        if not copy.is_file() or not filecmp.cmp(copy, source, shallow=False)
    )

    if args.check:
        for path in differing:
            print(f"differs from docs/simulation: {path.relative_to(ROOT)}", file=sys.stderr)
        for path in stale:
            print(f"not in docs/simulation: {path.relative_to(ROOT)}", file=sys.stderr)
        if differing or stale:
            print("Run scripts/distribution/sync-analysis-crate-docs.py and commit the result.", file=sys.stderr)
            return 1
        print(f"analysis crate docs copies match docs/simulation ({len(expected)} files)")
        return 0

    for path in stale:
        path.unlink()
    for copy in differing:
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(expected[copy], copy)
    for copy_root in (CORE_COPY, LANGUAGE_COPY):
        for directory in sorted((d for d in copy_root.rglob("*") if d.is_dir()), reverse=True):
            if not any(directory.iterdir()):
                directory.rmdir()
    print(f"updated {len(differing)} and removed {len(stale)} of {len(expected)} copied files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
