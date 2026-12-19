"""The FBR follow-up's analysis (card RC-FU1) on synthetic rows; no committed test file is read.

Every comparison, metric and split is written; a difference is a minus b; each side keeps the
interval its row carries; a missing row or file is "not available", never a zero; the
confounds are stated; the script prints names and counts only; the aggregator reads nothing of
it.
"""

from __future__ import annotations

import csv
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from medcompress.evaluation import fbr_followup_analysis as fa

REPO = Path(__file__).resolve().parents[1]
CARD = REPO / "docs" / "runs" / "RC-FU1_fbr_followup_analysis.md"
ROW_METRICS = [m for m, _kind in fa.METRICS if m != fa.R]
WITH_INTERVAL = ("op_small_finding_recall", "op_macro_balanced_accuracy",
                 "macro_balanced_accuracy", "lesion_mask_effect")  # fmt: skip


def _sides(root: Path) -> list[fa.Side]:
    sides = [fa.recipe(root, arm.label) for arm in fa.ARMS]
    sides += [fa.registered(root, arm.run) for arm in fa.ARMS]
    return [*sides, fa.recipe(root, "E2"), fa.registered(root, fa.REGISTERED_E2)]


def _tree(root: Path) -> dict[tuple[str, str, str], tuple[float, float, float]]:
    """Synthetic rows for every side and split, as the evaluation writes them (with a few
    metrics no comparison uses); returns ``(side, split, metric) -> (value, low, high)``."""
    rng = np.random.default_rng(11)
    truth: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    for side in _sides(root):
        for split, path in side.path_of.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            for metric in [*ROW_METRICS, "brier", "n_probes"]:
                value = float(rng.integers(20, 200)) if metric.startswith("n_") else rng.uniform()
                low, high = (
                    (value - 0.05, value + 0.05) if metric in WITH_INTERVAL else (None, None)
                )
                truth[(side.name, split, metric)] = (value, low, high)
                rows.append({"experiment": side.name, "budget": "", "seed": 0, "metric": metric,
                             "value": repr(value), "ci_low": "" if low is None else repr(low),
                             "ci_high": "" if high is None else repr(high)})  # fmt: skip
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return truth


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_every_comparison_metric_and_split_is_written_within_the_pruning_family(
    tmp_path: Path,
) -> None:
    _tree(tmp_path)
    found = fa.run(tmp_path)
    rows = _read(tmp_path / fa.OUT_DIR / fa.COMPARISONS_FILE)
    pairs = 3 * len(fa.ARMS) + 1  # C1, C2, C2r per arm, and C3
    assert found["rows"] == len(rows) == pairs * len(fa.SPLITS) * len(fa.METRICS)
    assert (
        found["not_available"] == 0
        and found["inputs"] == 16 * len(fa.SPLITS)
        and found["inputs_missing"] == 0
    )
    assert {r["status"] for r in rows} == {"ok"}
    assert {r["comparison"] for r in rows} == {"C1", "C2", "C2r", "C3"}
    arms = {r["arm"] for r in rows}
    assert arms == {a.label for a in fa.ARMS} | {"E2"}
    named = " ".join(r["side_a"] + " " + r["side_b"] for r in rows)
    for other in ("E0", "E1", "E3", "E4", "E8", "E9", "E10", "A1"):  # no other family, no other arm
        assert not re.search(rf"\b{other}\b", named), other
    c3 = {(r["side_a"], r["side_b"]) for r in rows if r["comparison"] == "C3"}
    assert c3 == {("recipe E2", "registered E2")}


def test_a_difference_is_a_minus_b_and_each_side_keeps_its_own_interval(tmp_path: Path) -> None:
    truth = _tree(tmp_path)
    fa.run(tmp_path)
    rows = {(r["comparison"], r["arm"], r["split"], r["metric"]): r
            for r in _read(tmp_path / fa.OUT_DIR / fa.COMPARISONS_FILE)}  # fmt: skip
    row = rows[("C1", "E7", "test", "op_small_finding_recall")]
    a = truth[("recipe E7", "test", "op_small_finding_recall")]
    b = truth[("registered E7@B2", "test", "op_small_finding_recall")]
    assert float(row["difference"]) == pytest.approx(a[0] - b[0], abs=1e-5)
    assert float(row["ci_low_a"]) == pytest.approx(a[1], abs=1e-5)
    assert float(row["ci_high_b"]) == pytest.approx(b[2], abs=1e-5)
    r_row = rows[("C2", "E5_taylor", "test_unfiltered", fa.R)]
    sens = [truth[("recipe E5_taylor", "test_unfiltered", f"op_sensitivity:{f}")][0]
            for f in fa.RARE]  # fmt: skip
    assert float(r_row["value_a"]) == pytest.approx(sum(sens) / 2, abs=1e-5)
    assert r_row["ci_low_a"] == r_row["ci_high_a"] == ""  # R has no interval
    per_finding = rows[("C1", "E6", "test", "op_sensitivity:oesophagitis")]
    assert per_finding["ci_low_a"] == "" and per_finding["difference"] != ""
    denominator = rows[("C2r", "E7U", "test", "n_positives:oesophagitis")]
    assert denominator["kind"] == "denominator" and denominator["difference"] == ""
    assert rows[("C3", "E2", "val", fa.R)]["note"] == fa.VALIDATION_NOTE
    assert rows[("C3", "E2", "test", fa.R)]["note"] == ""


def test_a_missing_row_or_file_is_not_available_never_a_zero(tmp_path: Path) -> None:
    _tree(tmp_path)
    val = fa.recipe(tmp_path, "E5_magnitude").path_of["val"]
    kept = [r for r in _read(val) if r["metric"] != "op_sensitivity:ulcerative_colitis"]
    with val.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    gone = fa.registered(tmp_path, fa.ARMS[4].run).path_of["test_unfiltered"]  # E6
    gone.unlink()
    found = fa.run(tmp_path)
    rows = {(r["comparison"], r["arm"], r["split"], r["metric"]): r
            for r in _read(tmp_path / fa.OUT_DIR / fa.COMPARISONS_FILE)}  # fmt: skip
    for metric in ("op_sensitivity:ulcerative_colitis", fa.R):  # R needs both sensitivities
        row = rows[("C1", "E5_magnitude", "val", metric)]
        assert row["status"].startswith("not available: no ") and row["value_a"] == ""
        assert row["difference"] == ""
    assert rows[("C1", "E5_magnitude", "val", "op_sensitivity:oesophagitis")]["status"] == "ok"
    row = rows[("C1", "E6", "test_unfiltered", "op_small_finding_recall")]
    assert row["status"].endswith("metrics_test_unfiltered.csv missing")
    assert row["value_b"] == row["difference"] == "" and row["value_a"] != ""
    assert found["inputs_missing"] == 1
    notes = (tmp_path / fa.OUT_DIR / fa.NOTES_FILE).read_text(encoding="utf-8")
    assert f"Not available ({found['not_available']} of {found['rows']} rows)" in notes
    assert "C1 E5_magnitude val R: not available" in notes
    assert _script().main(["--results-root", str(tmp_path)]) == 5  # a missing file stops


def test_the_notes_state_the_confounds_every_time(tmp_path: Path) -> None:
    _tree(tmp_path)
    fa.run(tmp_path)
    notes = (tmp_path / fa.OUT_DIR / fa.NOTES_FILE).read_text(encoding="utf-8")
    for statement in fa.STATEMENTS:
        assert statement in notes
    for phrase in (
        "Second factor",
        "probe-task confound",
        "format confound",
        "In-sample",
        "not available for the follow-up",
        "no interval",
        "not scored on PolypGen",
    ):
        assert phrase in notes, phrase
    assert notes.count("## Inputs (SHA-256)") == 1 and "- none" in notes


def _script():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(
        "fbr_followup_analysis_script", REPO / "scripts" / "fbr_followup_analysis.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_prints_names_and_counts_only(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    truth = _tree(tmp_path)
    out = tmp_path / "analysis"
    assert _script().main(["--results-root", str(tmp_path), "--out", str(out)]) == 0
    printed = capsys.readouterr()
    text = printed.out + printed.err
    assert (out / fa.COMPARISONS_FILE).is_file() and (out / fa.NOTES_FILE).is_file()
    for value, _low, _high in truth.values():  # no value, in any rounding the file uses
        if value < 1:
            assert f"{value:.6g}"[:6] not in text
    counts = r"\d+ comparison rows; \d+ not available \(named in NOTES\.md\); \d+ input files"
    tail = r"difference intervals not computed in \d+ rows \(named in NOTES\.md\)"
    assert re.fullmatch(rf"(wrote .+\n){{2}}{counts} read, \d+ missing; {tail}\n", printed.out)


def test_the_aggregator_reads_nothing_the_analysis_writes(tmp_path: Path) -> None:
    from medcompress.evaluation.aggregate import classify_path

    for name in (fa.COMPARISONS_FILE, fa.NOTES_FILE):
        assert classify_path(tmp_path / fa.OUT_DIR / name, tmp_path) is None


def test_the_card_lists_the_same_arms_metrics_and_statements() -> None:
    card = CARD.read_text(encoding="utf-8")
    for metric, _kind in fa.METRICS:
        assert f"`{metric}`" in card, metric
    for arm in fa.ARMS:
        assert arm.run.run_dir(Path("results")).as_posix() in card, arm.label
        assert f"`{arm.label}`" in card
    for phrase in (
        "Second factor",
        "probe-task confound",
        "format confound",
        "In-sample validation",
        "no per-model interval",
        "not available",
        "paired bootstrap over images",
        "the same resampled images for both sides",
        "`evaluation.bootstrap_resamples` (10,000)",
        "`compare_stage.BOOTSTRAP_SEED` (0)",
        "`evaluation.ci_level` (95 %",
        "no multiplicity correction",
        "descriptive",
        "not estimable",
        "not computed",
    ):
        assert phrase in card, phrase
    assert "python scripts/fbr_followup_analysis.py" in card


def test_every_input_the_analysis_reads_is_committed() -> None:
    """File presence only: no committed rows file is opened here."""
    root = REPO / "results"
    for side in _sides(root):
        for path in side.path_of.values():
            assert path.is_file(), path
