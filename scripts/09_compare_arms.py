#!/usr/bin/env python
"""Step 09: paired comparisons on the test split (the evidence rows of H1-H4).

Reads the per-probe outcomes (outcomes_test.npz) of every run under paths.output_root,
averages them over seeds and writes results/comparisons/. Needs the frozen pre-registration.
With --strict, the same comparisons on the strict test subset (D02 amendment 3, the
pre-registered sensitivity analysis), to results/comparisons_strict/. With --unfiltered, the same
comparisons on the unfiltered test (outcomes_test_unfiltered.npz; D02 amendment 6, a sensitivity
analysis), to results/comparisons_unfiltered/. With --external, the same comparisons on PolypGen
(outcomes_external.npz; RC-X2 part B), to results/comparisons_external/; with --external-no-c4,
without centre C4, to results/comparisons_external_noC4/.

Example (from the repository root):
    python scripts/09_compare_arms.py -o paths.output_root=/kaggle/working/outputs
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcompress.cli import build_parser, main_guard, resolve_config, run_stage  # noqa: E402
from medcompress.evaluation.compare_stage import run_comparisons  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(__doc__.splitlines()[0], experiment_args=False)
    parser.add_argument(
        "--resamples", type=int, default=None, help="Defaults to evaluation.bootstrap_resamples."
    )
    parser.add_argument("--strict", action="store_true", help="the strict test subset only")
    parser.add_argument("--unfiltered", action="store_true", help="the unfiltered test")
    parser.add_argument("--external", action="store_true", help="PolypGen (RC-X2 part B)")
    parser.add_argument("--external-no-c4", action="store_true", help="PolypGen without C4")
    args = parser.parse_args(argv)
    config = resolve_config(args)
    return run_stage(
        "09_compare_arms", run_comparisons, config=config, n_resamples=args.resamples,
        strict=args.strict, unfiltered=args.unfiltered, external=args.external,
        external_no_c4=args.external_no_c4,
    )  # fmt: skip


if __name__ == "__main__":
    main_guard(main)
