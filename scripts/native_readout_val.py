#!/usr/bin/env python
"""The native-format readout on validation, next to the pre-registered readouts (CPU, no model).

Note of 2026-11-25 and its addition of 2026-12-02 (the final parser recorded): reads every
``probe_answers_val.npz`` under the folders given (FBR cell (i)'s decoded validation answers,
dataset ``fbr-probe-answers-acc3``) and writes, per run and finding (and macro), the native
readout (yes-rate, sensitivity, specificity, balanced accuracy, unparsed count) beside the
pre-registered plain and operating-point readouts of the run's committed validation
``metrics.csv``, the pre-registered parser's unparsed count, and the first-token table.
Validation only (exploratory; no verdict changes). Aggregates only, no sample id:
``results/exploratory/native_readout_val/``.

Example (Kaggle CPU notebook, fbr-probe-answers-acc3 attached):
    python scripts/native_readout_val.py --answers /kaggle/input
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers", type=Path, action="append", default=None,
                        help="a folder to search for probe_answers_val.npz (repeatable; "
                        "default /kaggle/input)")  # fmt: skip
    parser.add_argument("--results", type=Path, default=REPO / "results")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "exploratory"
                        / "native_readout_val")  # fmt: skip
    args = parser.parse_args(argv)

    from medcompress.cli import resolve_config
    from medcompress.evaluation.exploratory import _write
    from medcompress.evaluation.native_readout import (
        FINAL_RULES,
        PARSER_RECORDED,
        readout_table,
        validation_readout,
    )
    from medcompress.evaluation.runner import resolve_settings
    from medcompress.registry import REGISTRY

    namespace = argparse.Namespace(config=None, exp="E2", override=[], data_root=None, handoffs=[])
    order = list(resolve_settings(resolve_config(namespace)).findings)
    rows, tokens, notes = validation_readout(args.answers or [Path("/kaggle/input")],
                                             args.results, order, list(REGISTRY))  # fmt: skip
    for note in notes:
        print(f"note: {note}")
    if not rows:
        print("STOP: no decoded validation answers found")
        return 2
    _write(args.out / "native_readout_val.csv", rows)
    _write(args.out / "first_tokens_val.csv", tokens)
    table = readout_table(rows)
    rules = ", ".join(r for r, _reading, _p in FINAL_RULES)
    mismatched = sorted({str(r["run"]) for r in rows if not r["probes_match_committed"]})
    summary = [
        "# Native-format readout on validation (exploratory)",
        "",
        f"Final parser recorded {PARSER_RECORDED} (rules: {rules}). Validation only; the "
        "plain and operating-point columns are the committed pre-registered readouts.",
        "",
        table,
        "",
        "Probes differing from the committed ones: " + (", ".join(mismatched) or "none"),
        *(f"- note: {n}" for n in notes),
        "",
    ]
    (args.out / "SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
    print(table)
    print(f"\nprobes differing from the committed ones: {', '.join(mismatched) or 'none'}")
    print(f"wrote {args.out} ({len(rows)} readout rows, {len(tokens)} first-token rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
