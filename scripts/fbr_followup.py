#!/usr/bin/env python
"""The FBR study's follow-up: the carried recipe (sampling-only) on one B2 pruning arm or on the
E2 reference, seed 0, then its validation pass and both tests (GPU, one T4; exploratory).

Pre-registration section 10, confirmation of 2026-12-07; docs/decisions/fbr_study_2026-11-22.md
sections 15 and 16. The pruning arm's model before recovery is rebuilt from E2 seed 0 and its
committed removal.json (E2 itself for ``--exp E2``, trained with E5's recovery section); the
recipe is FBR's sampling-only control (margin coefficient 0, fixed); the adapter is saved before
merging and reloaded onto a fresh start model, which must reproduce the validation margins (else
the merged model is the hand-off); thresholds are fitted on all of validation and applied
unchanged to the filtered and the unfiltered test, each scored once. Rows go to
``<out>/<label>/followup_metrics*.csv`` with ``training.json``; the hand-offs
``FBRF_<label>_seed0_model`` (exported before the tests) and ``FBRF_<label>_seed0_tests`` to
``--handoff-dir``.

Examples (Kaggle, one T4; the shared data, the E2 seed 0 adapter, the teacher cache and the
E2 margin cache attached):
    python scripts/fbr_followup.py --exp E2 --seed 0 --margins .../fbr_e2_margins.json \
        --handoff-dir /kaggle/working/handoff --smoke 10
    python scripts/fbr_followup.py --exp E5 --variant magnitude --budget B2 --seed 0 \
        --margins .../fbr_e2_margins.json --handoff-dir /kaggle/working/handoff
    python scripts/fbr_followup.py --exp E7 --budget B2 --seed 0 --tests-only \
        --handoff-dir /kaggle/working/handoff --from .../FBRF_E7_seed0_model
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcompress.cli import (  # noqa: E402
    build_parser,
    main_guard,
    parse_stage_args,
    resolve_config,
    run_stage,
)
from medcompress.compression import fbr_followup as fu  # noqa: E402
from medcompress.config import RunContext  # noqa: E402

SCRIPT = "scripts/05_prune_and_recover.py"


def parse(argv: list[str] | None) -> tuple[object, RunContext, dict]:
    parser = build_parser(__doc__.splitlines()[0])
    parser.add_argument("--margins", type=Path, default=None, help="fbr_e2_margins.json")
    parser.add_argument(
        "--handoff-dir",
        type=Path,
        default=None,
        help="where the hand-off folders go (e.g. /kaggle/working/handoff)",
    )
    parser.add_argument(
        "--smoke",
        type=int,
        default=None,
        metavar="N",
        help="N updates, the save and the reload check, the GPU peaks; no rows",
    )
    parser.add_argument(
        "--tests-only",
        action="store_true",
        help="the tests a run did not reach, from its attached model hand-off",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="default: <results_root>/exploratory/fbr_followup"
    )
    first = parser.parse_args(argv)
    if first.exp == fu.REFERENCE:
        if first.budget or first.variant:
            parser.error("--exp E2 takes no --budget and no --variant")
        run = RunContext(fu.REFERENCE, seed=first.seed)
        first.exp = fu.REFERENCE_CONFIG  # E5's config: its recovery section (section 15.2)
        args = first
    else:
        args, run = parse_stage_args(parser, argv, script=SCRIPT, default_exp=None)
    if args.smoke is not None and args.tests_only:
        parser.error("--smoke and --tests-only do not go together")
    if not args.tests_only and args.margins is None:
        parser.error("--margins is required")
    if args.smoke is None and args.handoff_dir is None:
        parser.error("--handoff-dir is required")
    return args, run, resolve_config(args)


def main(argv: list[str] | None = None) -> int:
    args, run, config = parse(argv)
    out = args.out or Path(config["paths"]["results_root"]) / "exploratory" / fu.SUBDIR
    if args.smoke is not None:
        return run_stage(
            "fbr_followup_smoke",
            fu.run_followup_smoke,
            config=config,
            arm=run,
            margins_file=args.margins,
            out=out,
            updates=args.smoke,
        )
    if args.tests_only:
        return run_stage(
            "fbr_followup_tests",
            fu.run_followup_tests,
            config=config,
            arm=run,
            out=out,
            handoff_root=args.handoff_dir,
        )
    return run_stage(
        "fbr_followup",
        fu.run_followup,
        config=config,
        arm=run,
        margins_file=args.margins,
        out=out,
        handoff_root=args.handoff_dir,
    )


if __name__ == "__main__":
    main_guard(main)
