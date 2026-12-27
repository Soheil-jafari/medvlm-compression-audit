#!/usr/bin/env python
"""Write docs/results/SEED0_VALUES.md: the committed seed-0 values of every arm on each test.

It copies rows and computes nothing: ``metrics_test.csv``, ``metrics_test_unfiltered.csv``,
``metrics_external.csv`` and ``efficiency.csv`` of each seed-0 run, and the lesion-mask effect at
the operating point from ``results/exploratory/mask_audit_operating.csv``. A value that is not
committed shows as "-". Used by: the paper's results section.

Example:
    python scripts/seed0_values.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs/results/SEED0_VALUES.md"
ORDER = (
    "E0",
    "E1",
    "E2",
    "E3",
    "E4",
    "E5",
    "E5R",
    "E6",
    "E7",
    "E7U",
    "E8",
    "E9",
    "E10",
    "E10Q",
    "A1",
    "A2",
    "A3",
    "A4",
    "A5",
    "A6",
)
TESTS = (
    ("metrics_test.csv", "test", "The internal filtered test (co-primary)"),
    (
        "metrics_test_unfiltered.csv",
        "test_unfiltered",
        "The internal unfiltered test (sensitivity)",
    ),
    ("metrics_external.csv", None, "PolypGen (external, co-primary; polyp only)"),
)
SIZES = (
    "n_probes_scored",
    "n_positives:polyp",
    "n_negatives:polyp",
    "n_stratum:0",
    "n_stratum:1",
    "n_stratum:2",
    "n_stratum:3",
    "n_probes",
)
NONE = "-"

Rows = Mapping[str, Mapping[str, str]]


def read(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {r["metric"]: r for r in csv.DictReader(handle)}


def value(rows: Rows, metric: str, digits: int = 3) -> str:
    text = rows.get(metric, {}).get("value", "")
    return f"{float(text):.{digits}f}" if text else NONE


def interval(rows: Rows, metric: str) -> str:
    row = rows.get(metric, {})
    if not row.get("ci_low"):
        return value(rows, metric)
    return f"{value(rows, metric)} [{float(row['ci_low']):.3f}, {float(row['ci_high']):.3f}]"


def strata(rows: Rows, prefix: str) -> str:
    return " / ".join(value(rows, f"{prefix}recall_stratum:{i}", 2) for i in range(4))


def arms(results: Path, name: str) -> list[tuple[str, Path]]:
    """``(label, seed-0 folder)`` of every arm of the study with this test's file."""
    found = []
    for exp in ORDER:
        for path in sorted((results / exp).rglob(f"seed0/{name}")):
            parts = path.relative_to(results).parts[:-2]
            variant = f":{parts[1]}" if len(parts) == 3 else ""
            budget = "" if parts[-1] == "nobudget" else f"@{parts[-1]}"
            found.append((f"{exp}{variant}{budget}", path.parent))
    return found


def audit_rows(results: Path) -> dict[tuple[str, str], dict[str, str]]:
    with (results / "exploratory/mask_audit_operating.csv").open(encoding="utf-8") as handle:
        return {(r["run"], r["split"]): r for r in csv.DictReader(handle)}


def table(header: Sequence[str], body: Sequence[Sequence[str]]) -> list[str]:
    return [
        f"| {' | '.join(header)} |",
        "|" + "---|" * len(header),
        *(f"| {' | '.join(row)} |" for row in body),
        "",
    ]


def section(results: Path, name: str, split: str | None, title: str) -> list[str]:
    audit = audit_rows(results)
    main, findings, sizes = [], [], set()
    for arm, folder in arms(results, name):
        rows = read(folder / name)
        sizes.add(tuple(value(rows, m, 0) for m in SIZES))
        at_op = NONE
        if split is not None:
            r = audit[(f"{arm} seed0", split)]
            low, high = r["op_lesion_mask_effect_ci_low"], r["op_lesion_mask_effect_ci_high"]
            at_op = f"{float(r['op_lesion_mask_effect']):.3f} [{float(low):.3f}, {float(high):.3f}]"
        peak = read(folder / "efficiency.csv").get("peak_memory_bytes", {}).get("value")
        main.append(
            [
                arm,
                value(rows, "overall_accuracy"),
                value(rows, "macro_balanced_accuracy"),
                value(rows, "op_macro_balanced_accuracy"),
                value(rows, "op_sensitivity:polyp"),
                value(rows, "op_specificity:polyp"),
                interval(rows, "auroc:polyp"),
                strata(rows, "op_"),
                strata(rows, ""),
                value(rows, "yes_rate:polyp"),
                interval(rows, "lesion_mask_effect"),
                *([at_op] if split else []),
                value(rows, "ece"),
                f"{float(peak) / 2**30:.2f}" if peak else NONE,
            ]
        )
        if split is not None:
            findings.append(
                [
                    arm,
                    *(
                        cell
                        for f in ("ulcerative_colitis", "oesophagitis")
                        for cell in (
                            value(rows, f"sensitivity:{f}"),
                            value(rows, f"op_sensitivity:{f}"),
                            interval(rows, f"auroc:{f}"),
                        )
                    ),
                ]
            )
    if len(sizes) != 1:
        raise ValueError(f"{name}: the arms were not scored on the same probes: {sizes}")
    n = dict(zip(SIZES, sizes.pop(), strict=True))
    lines = [
        f"## {title}",
        "",
        f"{len(main)} arms. {n['n_probes_scored']} probes; polyp: "
        f"{n['n_positives:polyp']} positives, "
        f"{n['n_negatives:polyp']} negatives; polyps per size stratum, smallest first: "
        + " / ".join(n[f"n_stratum:{i}"] for i in range(4))
        + f"; lesion-mask effect on {n['n_probes']} probes. Source: `{name}` of each seed-0 run.",
        "",
    ]
    if split is None:
        lines += [
            "**The lesion-mask effect at the operating point does not exist for PolypGen:** "
            "`mask_audit_operating.csv` covers the validation and the two internal tests only. "
            "It is not computed here.",
            "",
        ]
    lines += table(
        [
            "Arm",
            "Accuracy",
            "Bal. acc., plain",
            "Bal. acc., op.",
            "Polyp sens., op.",
            "Polyp spec., op.",
            "Polyp AUROC",
            "Recall per stratum, op.",
            "Recall per stratum, plain",
            'Polyp "yes" rate, plain',
            "Lesion-mask effect, plain",
            *(["Lesion-mask effect, op."] if split else []),
            "ECE",
            "T4 peak (GiB)",
        ],
        main,
    )
    if split is not None:
        rows = read(arms(results, name)[0][1] / name)
        counts = "; ".join(
            f"{label}: {value(rows, f'n_positives:{f}', 0)} positives, "
            f"{value(rows, f'n_negatives:{f}', 0)} negatives"
            for label, f in (
                ("Ulcerative colitis", "ulcerative_colitis"),
                ("oesophagitis", "oesophagitis"),
            )
        )
        lines += [
            f"**Ulcerative colitis (UC) and oesophagitis.** {counts}. AUROC with its committed "
            "interval; no interval of a sensitivity is committed.",
            "",
        ]
        lines += table(
            [
                "Arm",
                "UC sens., plain",
                "UC sens., op.",
                "UC AUROC",
                "Oesoph. sens., plain",
                "Oesoph. sens., op.",
                "Oesoph. AUROC",
            ],
            findings,
        )
    return lines


def document(results: Path) -> str:
    lines = [
        "# The committed seed-0 values of every arm",
        "",
        "Written by `scripts/seed0_values.py` from committed rows; nothing is computed.",
        "",
        '- **plain:** the answer is "yes" when its score is at least the "no" score. '
        "**op.:** at the "
        "operating point, the threshold chosen on the validation split.",
        "- **Square brackets:** the committed 95 % interval (10,000 draws; "
        "PolypGen: drawn by sequence). "
        "**-:** not committed.",
        "- **Everything here is exploratory:** seed 0, after the futility stop.",
        "- **T4 peak:** the development benchmark on a Kaggle T4. E0 and E1 were never "
        "benchmarked; E9 was measured over two T4s. Never compare it with RC-T1's L4 numbers.",
        "- **Arms:** 41 on the internal tests; 22 of them were scored on PolypGen.",
        "",
    ]
    for name, split, title in TESTS:
        lines += section(results, name, split, title)
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    OUT.write_text(document(REPO / "results"), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(REPO).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
