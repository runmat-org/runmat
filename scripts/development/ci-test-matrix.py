"""Write the build-and-test matrix for this CI run to GITHUB_OUTPUT.

The macOS test suites run only when RELEASE_CANDIDATE is "true" (a Release
workflow call, a workflow_dispatch run or a push to main; see ci.yml).
Every other entry always runs.
"""

import json
import os
from pathlib import Path

MATRIX = Path(__file__).resolve().parents[2] / ".github" / "ci-test-matrix.json"


def select(entries, release_candidate):
    return [e for e in entries if release_candidate or not e["name"].startswith("macos-")]


def main():
    entries = json.loads(MATRIX.read_text())
    chosen = select(entries, os.environ.get("RELEASE_CANDIDATE") == "true")
    print(f"{len(chosen)} of {len(entries)} lanes: " + ", ".join(e["name"] for e in chosen))
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write("test_matrix=" + json.dumps(chosen, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
