"""The FBR follow-up's analysis, from its committed rows (card RC-FU1; CPU, no model).

The recipe carried forward (sampling-only) is a second factor, the recovery data: each follow-up
model is set beside the registered recovery of the same pruned model and beside the E2 reference
(E2 + recipe), within the pruning family only (FBR decision file, section 15.4). Everything is
read from committed rows files; the comparisons are point differences, each side shown with the
95 % interval its own row carries. No interval of a difference is made: that needs per-probe
outcomes of both models on the same images, which the rows do not hold (card RC-FU1, section 5).

Nothing here prints a value: :func:`run` returns paths and counts, and the outputs (test values)
are committed with a SHA-256 check and row counts.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medcompress.compression.fbr_followup import REFERENCE, ROWS_FILES, SUBDIR
from medcompress.config import RunContext

FOLLOWUP_DIR = Path("exploratory") / SUBDIR
"""The follow-up's committed rows, under the results root: ``<label>/followup_metrics*.csv``."""
OUT_DIR = Path("exploratory") / "fbr_followup_analysis"
COMPARISONS_FILE = "followup_comparisons.csv"
"""Not ``comparison.csv`` or ``metrics*.csv``: the aggregator reads neither name here."""
NOTES_FILE = "NOTES.md"
SPLITS: tuple[str, ...] = ("test", "test_unfiltered", "val")
REGISTERED_FILES: Mapping[str, str] = {
    "val": "metrics.csv",
    "test": "metrics_test.csv",
    "test_unfiltered": "metrics_test_unfiltered.csv",
}
RARE: tuple[str, ...] = ("oesophagitis", "ulcerative_colitis")
"""The rare findings of the pilot's R (decision file, section 7)."""
R = "R"
"""The mean of the two rare operating-point sensitivities (computed here; no interval)."""

METRICS: tuple[tuple[str, str], ...] = (
    (R, "primary"),
    *((f"op_sensitivity:{f}", "primary") for f in RARE),
    *((f"op_specificity:{f}", "primary") for f in RARE),
    *((f"n_positives:{f}", "denominator") for f in RARE),
    *((f"n_negatives:{f}", "denominator") for f in RARE),
    ("op_sensitivity:polyp", "secondary"),
    ("op_specificity:polyp", "secondary"),
    ("op_small_finding_recall", "secondary"),
    ("op_macro_balanced_accuracy", "secondary"),
    ("ece", "secondary"),
    ("lesion_mask_effect", "secondary"),
    ("macro_balanced_accuracy", "format result (plain answer, the margin's sign)"),
)
"""Card RC-FU1, section 4: the metric and its kind."""


@dataclass(frozen=True)
class Side:
    """One model's rows: the follow-up's (``recipe``) or a registered run's."""

    name: str
    path_of: Mapping[str, Path]


@dataclass(frozen=True)
class Arm:
    """A B2 pruning arm: its follow-up label and its registered run."""

    label: str
    run: RunContext


ARMS: tuple[Arm, ...] = (
    Arm("E5_magnitude", RunContext("E5", seed=0, budget="B2", variant="magnitude")),
    Arm("E5_activation", RunContext("E5", seed=0, budget="B2", variant="activation")),
    Arm("E5_taylor", RunContext("E5", seed=0, budget="B2", variant="taylor")),
    Arm("E5R", RunContext("E5R", seed=0, budget="B2")),
    Arm("E6", RunContext("E6", seed=0, budget="B2")),
    Arm("E7", RunContext("E7", seed=0, budget="B2")),
    Arm("E7U", RunContext("E7U", seed=0, budget="B2")),
)
"""The 7 B2 pruning arms (decision file, section 15.3); nothing from another family."""
REGISTERED_E2 = RunContext(REFERENCE, seed=0)

STATEMENTS: tuple[str, ...] = (
    "Second factor: the recipe changes the recovery data. Its effect is reported beside the "
    "registered recovery's, never in its place, and only within the pruning family and against "
    "E2 (FBR decision file, section 15.4).",
    "The probe-task confound: the recovery data contain the probe task (yes / no questions about "
    "the three findings). A recipe model beating the uncompressed parent shows that part of the "
    "gain is task supervision, not restored knowledge. C3 (E2 + recipe minus registered E2) "
    "measures it on the unpruned model.",
    "The format confound: the recipe trains a direct yes / no answer, so the plain and decoded "
    "readouts gain through the format alone. They are format results. The decoded readout and "
    "the native-format readout are not available for the follow-up: its models decoded "
    "validation answers only, not committed, and no test answers; the committed native readout "
    "(results/exploratory/native_readout_val/) covers the registered recoveries on validation "
    "only and is not read here.",
    "In-sample validation: each model's operating thresholds were fitted on all of its own "
    "validation images, so its validation op_ rows are not a test.",
    "Exploratory, seed 0 only: no verdict, no multiplicity correction. The follow-up models are "
    "not scored on PolypGen (amendment of 2026-12-13, item 3).",
    "Intervals: each side's 95 % interval is the one its committed row carries; the per-finding "
    "sensitivities and specificities, ece and R have none. Differences are point values, with "
    "no interval: a paired interval needs per-probe outcomes, which the rows do not hold.",
)
"""Card RC-FU1, section 6: written into ``NOTES.md`` every time."""
VALIDATION_NOTE = "in-sample: the thresholds were fitted on these images"
COLUMNS: tuple[str, ...] = (
    "comparison", "arm", "split", "metric", "kind", "side_a", "value_a", "ci_low_a", "ci_high_a",
    "side_b", "value_b", "ci_low_b", "ci_high_b", "difference", "status", "note",
)  # fmt: skip


def recipe(results_root: Path, label: str) -> Side:
    """The follow-up model ``label`` (``E2`` for the reference)."""
    folder = Path(results_root) / FOLLOWUP_DIR / label
    return Side(f"recipe {label}", {s: folder / ROWS_FILES[s] for s in SPLITS})


def registered(results_root: Path, run: RunContext) -> Side:
    """The registered recovery of ``run`` (seed 0)."""
    folder = run.run_dir(Path(results_root))
    tag = f"{run.experiment_tag}@{run.budget}" if run.budget else run.experiment_tag
    return Side(f"registered {tag}", {s: folder / REGISTERED_FILES[s] for s in SPLITS})


def comparisons(results_root: Path) -> list[tuple[str, str, Side, Side]]:
    """``(comparison, arm, side a, side b)``: the difference is a minus b (card, section 3)."""
    e2_recipe, e2_registered = (
        recipe(results_root, REFERENCE),
        registered(results_root, REGISTERED_E2),
    )
    out = []
    for arm in ARMS:
        ours, theirs = recipe(results_root, arm.label), registered(results_root, arm.run)
        out += [("C1", arm.label, ours, theirs), ("C2", arm.label, ours, e2_recipe),
                ("C2r", arm.label, theirs, e2_registered)]  # fmt: skip
    out.append(("C3", REFERENCE, e2_recipe, e2_registered))
    return sorted(out, key=lambda c: ("C1", "C2", "C2r", "C3").index(c[0]))


Value = tuple[float, float | None, float | None]


def _number(text: str | None) -> float | None:
    if text is None or text.strip() == "":
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def read_rows(path: Path) -> dict[str, Value] | None:
    """``metric -> (value, ci_low, ci_high)`` of a results file; None if the file is missing.
    A row without a finite value is left out (it is then "not available")."""
    if not path.is_file():
        return None
    out: dict[str, Value] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            value = _number(row.get("value"))
            if value is not None:
                out[row["metric"]] = (value, _number(row.get("ci_low")),
                                      _number(row.get("ci_high")))  # fmt: skip
    return out


def lookup(rows: Mapping[str, Value], metric: str) -> Value | None:
    """A metric's value and interval; ``R`` is the mean of the two rare sensitivities (no
    interval), and needs both."""
    if metric != R:
        return rows.get(metric)
    parts = [rows.get(f"op_sensitivity:{f}") for f in RARE]
    if any(p is None for p in parts):
        return None
    return (sum(p[0] for p in parts) / len(parts), None, None)  # type: ignore[index]


def _cell(x: float | None) -> str:
    return "" if x is None else f"{x:.6g}"


def compare_rows(
    which: str, arm: str, split: str, a: Side, b: Side,
    a_rows: Mapping[str, Value] | None, b_rows: Mapping[str, Value] | None,
) -> list[dict[str, str]]:  # fmt: skip
    """One row per metric: both sides, the difference a minus b, and why a value is missing."""
    out = []
    for metric, kind in METRICS:
        found = []
        missing = []
        for side, rows in ((a, a_rows), (b, b_rows)):
            path = side.path_of[split]
            if rows is None:
                missing.append(f"{path.as_posix()} missing")
                found.append(None)
                continue
            value = lookup(rows, metric)
            if value is None:
                missing.append(f"no {metric} in {path.as_posix()}")
            found.append(value)
        va, vb = found
        both = va is not None and vb is not None
        difference = "" if not both or kind == "denominator" else _cell(va[0] - vb[0])  # type: ignore[index]
        out.append({
            "comparison": which, "arm": arm, "split": split, "metric": metric, "kind": kind,
            "side_a": a.name, "value_a": _cell(va[0] if va else None),
            "ci_low_a": _cell(va[1] if va else None), "ci_high_a": _cell(va[2] if va else None),
            "side_b": b.name, "value_b": _cell(vb[0] if vb else None),
            "ci_low_b": _cell(vb[1] if vb else None), "ci_high_b": _cell(vb[2] if vb else None),
            "difference": difference,
            "status": "ok" if not missing else "not available: " + "; ".join(missing),
            "note": VALIDATION_NOTE if split == "val" else "",
        })  # fmt: skip
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def notes_text(rows: Sequence[Mapping[str, str]], inputs: Sequence[Path], root: Path) -> str:
    """``NOTES.md``: the statements of card RC-FU1 section 6, the inputs with their SHA-256 and
    every entry that is not available (no value)."""
    lines = ["# The FBR follow-up's analysis (card RC-FU1; exploratory)", ""]
    lines += [f"- {s}" for s in STATEMENTS]
    lines += ["", "## Inputs (SHA-256)", ""]
    for path in inputs:
        shown = path.relative_to(root).as_posix()
        lines.append(f"- `{shown}`: " + (_sha256(path) if path.is_file() else "missing"))
    missing = [r for r in rows if r["status"] != "ok"]
    lines += ["", f"## Not available ({len(missing)} of {len(rows)} rows)", ""]
    lines += [f"- {r['comparison']} {r['arm']} {r['split']} {r['metric']}: {r['status']}"
              for r in missing] or ["- none"]  # fmt: skip
    return "\n".join(lines) + "\n"


def run(results_root: Path | str, out: Path | str | None = None) -> dict[str, Any]:
    """Write ``followup_comparisons.csv`` and ``NOTES.md`` (default under
    ``<results_root>/exploratory/fbr_followup_analysis/``); return the paths and counts only."""
    root = Path(results_root)
    target = Path(out) if out is not None else root / OUT_DIR
    cache: dict[Path, dict[str, Value] | None] = {}

    def rows_of(side: Side, split: str) -> dict[str, Value] | None:
        path = side.path_of[split]
        if path not in cache:
            cache[path] = read_rows(path)
        return cache[path]

    written: list[dict[str, str]] = []
    for which, arm, a, b in comparisons(root):
        for split in SPLITS:
            written += compare_rows(which, arm, split, a, b, rows_of(a, split), rows_of(b, split))
    target.mkdir(parents=True, exist_ok=True)
    table = target / COMPARISONS_FILE
    with table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(written)
    inputs = sorted(cache, key=lambda p: p.as_posix())
    notes = target / NOTES_FILE
    notes.write_text(notes_text(written, inputs, root), encoding="utf-8", newline="\n")
    return {
        "files": [table, notes],
        "rows": len(written),
        "not_available": sum(r["status"] != "ok" for r in written),
        "inputs": len(inputs),
        "inputs_missing": sum(cache[p] is None for p in inputs),
    }
