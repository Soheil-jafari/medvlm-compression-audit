#!/usr/bin/env python
"""Check a run's saved test outcomes against its committed results files (CPU, no model).

2026-12-06, for outcomes saved outside a card hand-off (X1 saved E10's outputs folder and
recorded no hashes): the probe-suite rows of each split are computed again from
``outcomes_test.npz`` and ``outcomes_test_unfiltered.npz`` under ``paths.output_root``, with the
evaluation's own code, and compared with the committed ``metrics_test.csv`` and
``metrics_test_unfiltered.csv``. Only the number of rows compared and the largest difference
are printed, never a metric value (these are test files). A difference above the tolerance
(``OUTCOMES_TOLERANCE``, 1e-9), a different probe count or a missing file stops with exit 5.

Example (Kaggle CPU, the outcomes copied under the output root):
    python scripts/check_outcomes.py --exp E10 --seed 0
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcompress.cli import INPUT_CHECK_EXIT_CODE, build_parser, resolve_config  # noqa: E402
from medcompress.config import ConfigError, RunContext  # noqa: E402

SPLITS: tuple[str, ...] = ("test", "test_unfiltered")  # the default


def main(argv: list[str] | None = None) -> int:
    from medcompress.evaluation.runner import check_saved_outcomes

    parser = build_parser(__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+", choices=("val", *SPLITS), default=list(SPLITS),
                        help="add val where the validation outcomes are kept too (E9)")  # fmt: skip
    args = parser.parse_args(argv)
    if args.exp is None:
        parser.error("--exp is required")
    run = RunContext(args.exp, seed=args.seed, budget=args.budget, variant=args.variant)
    config = resolve_config(args)
    for split in args.splits:
        try:
            found = check_saved_outcomes(config, run, split)
        except ConfigError as exc:
            print(f"STOP: {run.experiment_tag} seed {run.seed}, {split}: {exc}", file=sys.stderr)
            return INPUT_CHECK_EXIT_CODE
        print(f"{run.experiment_tag} seed {run.seed}, {found.line()}")
    print(f"OK: the saved outcomes reproduce the committed {' and '.join(args.splits)} rows"
          if args.splits != list(SPLITS)
          else "OK: the saved outcomes reproduce the committed test rows")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
