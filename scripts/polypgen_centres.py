#!/usr/bin/env python
"""PolypGen by centre: the main table's four metrics per group (exploratory).

The note of 2026-12-25 under the amendment of 2026-12-18 (pre-registration, section 10). Reads the
outcomes_external.npz of the 28 scored models under paths.output_root and their committed rows, and
writes results/exploratory/polypgen_centres/. Prints counts and the largest difference from the
committed rows, never a value. Run by RC-X2S, --only compare.

Example (from the repository root):
    python scripts/polypgen_centres.py -o paths.output_root=/kaggle/working/outputs
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcompress.cli import build_parser, main_guard, resolve_config, run_stage  # noqa: E402
from medcompress.evaluation.polypgen_centres import run_centres  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(__doc__.splitlines()[0], experiment_args=False)
    parser.add_argument(
        "--resamples", type=int, default=None, help="Defaults to evaluation.bootstrap_resamples."
    )
    args = parser.parse_args(argv)
    return run_stage(
        "polypgen_centres", run_centres, config=resolve_config(args), n_resamples=args.resamples
    )


if __name__ == "__main__":
    main_guard(main)
