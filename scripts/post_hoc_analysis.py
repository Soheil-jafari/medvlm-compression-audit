#!/usr/bin/env python
"""The CPU analyses of the post hoc additions A to D (exploratory; no p-value, no verdict).

Pre-registration section 10, amendments of 2026-12-27 and, for D, 2026-12-30, made after the
results were seen:

  recipe     A: the follow-up models on PolypGen against the registered arms
  seeds      B: E3 w8 and w4 at three seeds, against E7 and E5 magnitude at B2
  cautious   C: AUROC by polyp size, and small-polyp recall at E2's specificity
  refit      D: a threshold set on some PolypGen images, measured on the others (needs the
             frozen set, external_test.csv, below --outcomes too)

Finds each model's saved outcomes by run path under --outcomes, names every missing one and then
computes nothing. Writes results/exploratory/post_hoc/<part>.csv and
paper/tables/post_hoc_<part>.tex; prints names and counts, never a value.

Examples:
    python scripts/post_hoc_analysis.py --part cautious --outcomes /kaggle/input
    python scripts/post_hoc_analysis.py --part cautious --check --outcomes /kaggle/input
    python scripts/post_hoc_analysis.py --part cautious --table-only
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from medcompress.cli import build_parser, main_guard, resolve_config, run_stage  # noqa: E402


def check(*, part: str, outcomes: list[Path]) -> None:
    """``--check``: only whether every outcomes file of the part is there."""
    from medcompress.evaluation.post_hoc_analysis import find_outcomes

    if part == "refit":
        from medcompress.evaluation.post_hoc_refit import find_set

        find_set(outcomes)
        print("refit: the frozen set is attached")
    print(f"{part}: {len(find_outcomes(part, outcomes))} outcomes files found, none missing")


def main(argv: list[str] | None = None) -> int:
    from medcompress.evaluation import post_hoc_analysis as pa
    from medcompress.evaluation.post_hoc_tables import write_table

    parser = build_parser(__doc__.splitlines()[0], experiment_args=False)
    parser.add_argument("--part", required=True, choices=pa.PARTS)
    parser.add_argument("--outcomes", type=Path, action="append", default=[],
                        help="a folder to search (repeat for more)")  # fmt: skip
    parser.add_argument("--resamples", type=int, default=None,
                        help="Defaults to evaluation.bootstrap_resamples; for refit, "
                             "the random splits (1,000).")  # fmt: skip
    parser.add_argument("--tables-dir", type=Path, default=REPO / "paper" / "tables")
    parser.add_argument("--check", action="store_true", help="only look for the outcomes")
    parser.add_argument("--table-only", action="store_true", help="the table, from the rows")
    args = parser.parse_args(argv)
    if not args.table_only and not args.outcomes:
        parser.error("--outcomes is required")
    if args.check:
        return run_stage("post_hoc_analysis", check, part=args.part, outcomes=args.outcomes)
    config = resolve_config(args)
    if args.table_only:
        return run_stage("post_hoc_analysis", write_table, part=args.part,
                         results_root=Path(config["paths"]["results_root"]),
                         tables_dir=args.tables_dir)  # fmt: skip
    return run_stage("post_hoc_analysis", pa.run_part, config=config, part=args.part,
                     outcomes=args.outcomes, tables_dir=args.tables_dir,
                     n_resamples=args.resamples)  # fmt: skip


if __name__ == "__main__":
    main_guard(main)
