#!/usr/bin/env python
"""The FBR follow-up's analysis, with paired intervals (card RC-FU1; CPU, no model).

Reads ``results/exploratory/fbr_followup/<label>/followup_metrics*.csv`` and the registered
recoveries' ``metrics*.csv`` of the 7 B2 pruning arms and E2 (seed 0), and writes
``results/exploratory/fbr_followup_analysis/followup_comparisons.csv`` and ``NOTES.md``:
differences (recipe against registered recovery, against E2 + recipe, and E2 + recipe against
registered E2), each side with the interval its own row carries, the confounds stated. With
``--outcomes`` (the attached datasets of card section 2b) each difference also gets a paired
image-bootstrap interval with its count of undefined draws (card section 5).

Prints file names and counts only, never a value: the outputs hold test values. Exit 5 when an
input is missing, when two sides' outcomes do not reproduce their rows, or (after writing every
other split) when the sides of a split hold different probes.

Example:
    python scripts/fbr_followup_analysis.py --outcomes /kaggle/input
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from medcompress.cli import INPUT_CHECK_EXIT_CODE  # noqa: E402
from medcompress.evaluation import fbr_followup_analysis as fa  # noqa: E402
from medcompress.evaluation.fbr_followup_intervals import OutcomesMismatch  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-root", type=Path, default=REPO / "results",
                        help="the results tree to read (default: the repository's)")  # fmt: skip
    parser.add_argument("--out", type=Path, default=None,
                        help=f"default: <results-root>/{fa.OUT_DIR.as_posix()}")  # fmt: skip
    parser.add_argument("--outcomes", type=Path, nargs="+", default=None,
                        help="folders holding the per-probe outcomes (card section 2b), "
                             "for the paired intervals")  # fmt: skip
    args = parser.parse_args(argv)
    try:
        found = fa.run(args.results_root, args.out, outcomes=args.outcomes)
    except OutcomesMismatch as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return INPUT_CHECK_EXIT_CODE
    for path in found["files"]:
        print(f"wrote {path}")
    print(f"{found['rows']} comparison rows; {found['not_available']} not available "
          f"(named in {fa.NOTES_FILE}); {found['inputs']} input files read, "
          f"{found['inputs_missing']} missing; difference intervals not computed in "
          f"{found['not_computed']} rows (named in {fa.NOTES_FILE})")  # fmt: skip
    if found.get("splits_stopped"):
        print(f"STOP: probes differ on {', '.join(found['splits_stopped'])} (named in "
              f"{fa.NOTES_FILE}); those splits are not computed, the others are complete",
              file=sys.stderr)  # fmt: skip
        return INPUT_CHECK_EXIT_CODE
    if found["inputs_missing"]:
        print("STOP: an input file is missing (listed in NOTES.md); is the clone complete?",
              file=sys.stderr)  # fmt: skip
        return INPUT_CHECK_EXIT_CODE
    return 0


if __name__ == "__main__":
    sys.exit(main())
