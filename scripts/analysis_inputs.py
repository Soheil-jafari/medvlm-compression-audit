#!/usr/bin/env python
"""Print the attached folders one CPU analysis reads (src/medcompress/analysis_inputs.py).

  comparisons   RC-C1: the hand-offs with the test outcomes of its 28 arms at seed 0 and of
                the main tier at seeds 1 and 2
  external      RC-X2S, --only compare: the hand-offs with the 28 models' PolypGen outcomes
  exploratory   RC-EX1: the datasets of its list (seed 0 only)

Paths go to stdout, one per line; counts, notes and what is missing go to stderr. Exit 5 when an
input is missing or two copies of a run differ. No outcomes file is opened.

Example (Kaggle):
    FOLDERS=$(python scripts/analysis_inputs.py comparisons) || exit 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcompress.analysis_inputs import (  # noqa: E402
    comparison_handoffs,
    exploratory_roots,
    external_handoffs,
)
from medcompress.cli import INPUT_CHECK_EXIT_CODE  # noqa: E402

ANALYSES = {
    "comparisons": comparison_handoffs,
    "external": external_handoffs,
    "exploratory": exploratory_roots,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("analysis", choices=sorted(ANALYSES))
    parser.add_argument("--root", type=Path, default=None, help="default /kaggle/input")
    args = parser.parse_args(argv)
    chosen = ANALYSES[args.analysis](args.root)
    for note in chosen.notes:
        print(f"note: {note}", file=sys.stderr)
    for problem in chosen.missing:
        print(f"MISSING {problem}", file=sys.stderr)
    for problem in chosen.conflicts:
        print(f"CONFLICT {problem}", file=sys.stderr)
    what = "datasets" if args.analysis == "exploratory" else "runs"
    found = chosen.wanted - len(chosen.missing) - len(chosen.conflicts)
    print(f"{args.analysis}: {found} of {chosen.wanted} {what} found", file=sys.stderr)
    for folder in chosen.folders:
        print(folder.as_posix())
    return 0 if chosen.complete and chosen.folders else INPUT_CHECK_EXIT_CODE


if __name__ == "__main__":
    sys.exit(main())
