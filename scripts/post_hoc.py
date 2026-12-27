#!/usr/bin/env python
"""The GPU stages of the post hoc additions of 2026-12-27 (one T4; exploratory).

Pre-registration section 10, amendment of 2026-12-27, made after the results were seen. Run by the
cards RC-E3 (seeds 1 and 2) and RC-PH1, never by hand:

  quantize   E3 w8 or w4 from E2 seed 1 or 2, with seed 0's settings and calibration set
  internal   that model on validation, the filtered and the unfiltered test
  external   one post hoc model on PolypGen (--recipe: the follow-up model of the arm)

Rows go to results/exploratory/post_hoc/<label>/, outcomes to <output_root>/post_hoc/<label>/;
nothing goes into the registered runs' folders. Prints counts and times, never a result.

Examples:
    python scripts/post_hoc.py quantize --exp E3 --variant w8 --seed 1 --calibration-seed 0
    python scripts/post_hoc.py external --recipe --exp E7 --budget B2 --seed 0 \
        -o paths.external_root=... -o paths.external_set=...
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
from medcompress.config import RunContext  # noqa: E402

EVALUATION = "scripts/06_evaluate.py"


def main(argv: list[str] | None = None) -> int:
    from medcompress.compression import fbr_followup as fu
    from medcompress.evaluation import post_hoc

    parser = build_parser(__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("quantize", "internal", "external"))
    parser.add_argument("--recipe", action="store_true", help="external: the follow-up model")
    parser.add_argument("--calibration-seed", type=int, default=None, help="quantize only")
    first = parser.parse_args(argv)
    if first.recipe and first.stage != "external":
        parser.error("--recipe goes with external")
    if (first.calibration_seed is not None) != (first.stage == "quantize"):
        parser.error("quantize, and only quantize, takes --calibration-seed")
    if first.recipe and first.exp == fu.REFERENCE:
        if first.budget or first.variant:
            parser.error("--recipe --exp E2 takes no --budget and no --variant")
        args, run = first, RunContext(fu.REFERENCE, seed=first.seed)
        args.exp = fu.REFERENCE_CONFIG  # the config its follow-up run used (fbr_followup.py)
    else:
        args, run = parse_stage_args(parser, argv, script=EVALUATION)
    config = resolve_config(args)
    if args.stage == "quantize":
        return run_stage("post_hoc_quantize", post_hoc.quantize_seed, config=config, arm=run,
                         calibration_seed=args.calibration_seed)  # fmt: skip
    if args.stage == "internal":
        return run_stage("post_hoc_internal", post_hoc.evaluate_internal, config=config, arm=run)
    return run_stage("post_hoc_external", post_hoc.evaluate_external, config=config, arm=run,
                     recipe=args.recipe)  # fmt: skip


if __name__ == "__main__":
    main_guard(main)
