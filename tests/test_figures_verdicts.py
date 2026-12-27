"""Figures render from a synthetic summary; verdict rules decide as documented."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from medcompress.evaluation.figures import FIGURE_WRITERS, family_of, write_figures
from medcompress.evaluation.verdicts import (
    INCONCLUSIVE,
    NOT_SUPPORTED,
    PENDING,
    SUPPORTED,
    all_verdicts,
    verdict_h3,
    verdicts_markdown,
)

NAN = math.nan


def _row(
    exp: str, budget: str, metric: str, mean: float, low: float = NAN, high: float = NAN
) -> dict:
    return {
        "experiment": exp,
        "budget": budget,
        "metric": metric,
        "n_seeds": 3,
        "mean": mean,
        "sd": 0.01,
        "min": mean,
        "max": mean,
        "ci_low": low,
        "ci_high": high,
    }


def synthetic_summary() -> pd.DataFrame:
    rows = [
        _row("E2", "", m, v)
        for m, v in [
            ("overall_accuracy", 0.80),
            ("op_small_finding_recall", 0.70),
            ("lesion_mask_effect", 0.40),
            ("peak_memory_bytes", 1e9),
            ("rare_recall:rare", 0.60),
            ("ece", 0.05),
            ("lesion_flip_rate", 0.5),
            ("random_flip_rate", 0.1),
        ]
    ]
    for arm, budget, acc, small in [
        ("E3:w8", "", 0.79, 0.69),
        ("E3:w4", "", 0.77, 0.60),
        ("E5:taylor", "B2", 0.76, 0.50),
        ("E6", "B2", 0.75, 0.52),
        ("E7", "B2", 0.76, 0.62),
    ]:
        rows += [
            _row(arm, budget, "overall_accuracy", acc),
            _row(arm, budget, "op_small_finding_recall", small),
            _row(arm, budget, "ece", 0.07),
            _row(arm, budget, "lesion_flip_rate", 0.4),
            _row(arm, budget, "random_flip_rate", 0.1),
        ]
    for budget, mem, small in [("B1", 0.75e9, 0.66), ("B2", 0.6e9, 0.62), ("B3", 0.5e9, 0.55)]:
        rows += [_row("E7", budget, "peak_memory_bytes", mem)]
        if budget != "B2":
            rows += [_row("E7", budget, "op_small_finding_recall", small)]
    rows += [_row("E3:w4", "", "peak_memory_bytes", 0.4e9)]
    return pd.DataFrame(rows)


def test_family_of() -> None:
    assert family_of("E3:w4") == "quantization"
    assert family_of("E5:taylor") == "generic pruning"
    assert family_of("A4:n64") == "clinical (ours)"
    assert family_of("E1") == "distillation only"


@pytest.mark.parametrize(
    "summary",
    [synthetic_summary(), pd.DataFrame(columns=["experiment", "budget", "metric", "mean"])],
)
def test_figures_are_written_as_pdfs(summary: pd.DataFrame, tmp_path: Path) -> None:
    paths = write_figures(summary, tmp_path)
    assert {p.name for p in paths} == set(FIGURE_WRITERS)
    assert all(p.read_bytes().startswith(b"%PDF") for p in paths)


def test_verdicts_pending_without_evidence() -> None:
    verdicts = all_verdicts(
        pd.DataFrame(columns=["experiment", "budget", "metric", "mean", "ci_low", "ci_high"])
    )
    assert [v.verdict for v in verdicts] == [PENDING] * 4
    assert "no evidence rows yet" in verdicts_markdown(verdicts)


@pytest.mark.parametrize(
    ("small", "mask", "p_small", "p_mask", "expected"),
    [
        ((0.05, 0.01, 0.09), (0.04, 0.01, 0.07), 0.01, 0.02, SUPPORTED),
        ((-0.05, -0.09, -0.01), (0.04, 0.01, 0.07), 0.01, 0.02, NOT_SUPPORTED),
        ((0.02, -0.01, 0.05), (0.04, 0.01, 0.07), 0.20, 0.02, INCONCLUSIVE),
    ],
)
def test_h3_rule(small: tuple, mask: tuple, p_small: float, p_mask: float, expected: str) -> None:
    rows = [
        _row("E7_vs_best", "B2", "diff:small_finding_recall", *small),
        _row("E7_vs_best", "B2", "diff:lesion_mask_effect", *mask),
        _row("E7_vs_best", "B2", "p_holm:small_finding_recall", p_small),
        _row("E7_vs_best", "B2", "p_holm:lesion_mask_effect", p_mask),
    ]
    assert verdict_h3(pd.DataFrame(rows)).verdict == expected


def test_h1_h2_h4_rules() -> None:
    from medcompress.evaluation.verdicts import EXPLORATORY

    rows = [
        _row("E7_vs_E2", "B2", "diff:drop_gap", 0.1, 0.05, 0.15),
        _row("E5:taylor_vs_E2", "B2", "diff:drop_gap", 0.2, 0.1, 0.3),
        _row("E3:w4_vs_E2_seed0", "", "diff:drop_gap", -0.2, -0.3, -0.1),  # not read by H1
        _row("best_pruning_vs_E3:w8", "", "diff:small_finding_recall", -0.1, -0.15, -0.05),
        _row("accuracy_vs_clinical", "", "tau:small_finding_recall", 0.4, 0.1, 0.7),
    ]
    h1, h2, _, h4 = all_verdicts(pd.DataFrame(rows))
    assert (h1.verdict, h2.verdict) == (SUPPORTED, SUPPORTED)
    assert h4.verdict == EXPLORATORY and h4.evidence  # H4 is exploratory since 2026-11-08
    seed0 = [_row("best_pruning_vs_E3:w8_seed0", "", "diff:small_finding_recall", -0.1, -0.2, 0)]
    assert all_verdicts(pd.DataFrame(seed0))[1].verdict == EXPLORATORY


def _written_metric_names() -> set[str]:
    """Every metric name the evaluation and benchmark stages write, on synthetic outcomes."""
    import numpy as np

    from medcompress.evaluation import probe_suites as ps
    from medcompress.evaluation.efficiency import REPORT_METRICS
    from medcompress.evaluation.image_reliance import MaskAuditResult
    from medcompress.evaluation.runner import metrics_from_summary

    truth = np.array([True, False, True, False, True, False])
    out = ps.ProbeOutcomes(
        sample_ids=("a", "a", "b", "b", "c", "c"),
        findings=("polyp", "bleeding") * 3,
        truth=truth,
        yes=np.array([True, False, False, True, True, False]),
        margin=np.array([1.0, -1.0, -0.5, 0.5, 2.0, -2.0]),
        area=np.array([0.004, np.nan, 0.02, np.nan, 0.01, np.nan]),
        has_mask=truth,
    )
    metrics = ps.clinical_metrics(out, ["polyp", "bleeding"], n_resamples=5)
    metrics += ps.small_finding_metrics(out, [0.006, 0.013, 0.018], ["polyp"], n_resamples=5)
    thresholds = ps.fit_thresholds(out, ["polyp", "bleeding"])
    metrics += ps.operating_point_metrics(
        out, ["polyp", "bleeding"], thresholds, size_thresholds=[0.006, 0.013, 0.018],
        mask_findings=["polyp"], n_resamples=5,
    )  # fmt: skip
    metrics += ps.rare_finding_metrics(out, {"common": ["polyp"], "rare": ["bleeding"]})
    metrics += ps.calibration_metrics(out, n_bins=5)
    flips = np.array([True, False, True])
    audit = MaskAuditResult(("a", "b", "c"), ("polyp",) * 3, flips, flips, ~flips,
                            np.ones(3), np.zeros(3), np.zeros(3))  # fmt: skip
    metrics += metrics_from_summary(audit.summary(n_resamples=5))
    return {m.name for m in metrics} | set(REPORT_METRICS) | {"low_precision_kernels_ok"}


def test_figures_and_tables_read_metrics_the_stages_write() -> None:
    from medcompress.evaluation import figures, report

    used = {
        report.ACCURACY, report.BALANCED_ACCURACY, report.SMALL_RECALL, report.MASK_EFFECT,
        *report.MAIN_METRICS, *(m for m, _ in report.EFFICIENCY_METRICS),
        figures.RARE_RECALL, figures.ECE, figures.PEAK_MEMORY, figures.FLIP_LESION,
        figures.FLIP_RANDOM,
    }  # fmt: skip
    assert used - _written_metric_names() == set()


def test_the_a4_curve_uses_e7_for_the_size_identical_to_e7(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medcompress.evaluation import figures

    rows = [_row("A4:n32", "B2", "op_small_finding_recall", 0.5),
            _row("A4:n64", "B2", "op_small_finding_recall", 0.55),
            _row("E7", "B2", "op_small_finding_recall", 0.62),
            _row("A4:n256", "B2", "op_small_finding_recall", 0.63)]  # fmt: skip
    path = figures.calibration_size_curve(pd.DataFrame(rows), tmp_path / "a4.pdf")
    assert path.read_bytes().startswith(b"%PDF")
    drawn: list[tuple] = []
    original = figures.new_figure

    def spying(*args: object, **kwargs: object) -> tuple:
        fig, axes = original(*args, **kwargs)
        for ax in axes:
            ax.errorbar = lambda xs, ys, **_: drawn.append((xs, ys))
        return fig, axes

    monkeypatch.setattr(figures, "new_figure", spying)
    figures.calibration_size_curve(pd.DataFrame(rows), tmp_path / "a4b.pdf")
    assert drawn[0] == ((32, 64, 128, 256), (0.5, 0.55, 0.62, 0.63))


# ------------------------------------- "not estimable" is not "pending" (research lead, 2026-12-20)


def _blocked(*entries: tuple[str, str, str], split: str = "") -> pd.DataFrame:
    from medcompress.evaluation.verdicts import BLOCKED_COLUMNS

    reason = "not estimable: the measure is undefined in 150 of 10000 bootstrap draws"
    return pd.DataFrame(
        [{"experiment": e, "budget": b, "split": split, "metric": m, "reason": reason}
         for e, b, m in entries],
        columns=list(BLOCKED_COLUMNS),
    )  # fmt: skip


def test_a_verdict_that_needs_a_not_estimable_p_value_says_so_and_is_never_pending() -> None:
    from medcompress.evaluation.verdicts import NOT_ESTIMABLE

    diffs = [
        _row("E7_vs_best", "B2", "diff:small_finding_recall", 0.05, 0.01, 0.09),
        _row("E7_vs_best", "B2", "diff:lesion_mask_effect", 0.04, 0.01, 0.07),
        _row("E7_vs_best", "B2", "p_holm:lesion_mask_effect", 0.02),
    ]  # p: and p_holm: of small-finding recall not estimable: no rows
    blocked = _blocked(
        ("E7_vs_best", "B2", "p:small_finding_recall"),
        ("E7_vs_best", "B2", "p_holm:small_finding_recall"),
    )
    h3 = verdict_h3(pd.DataFrame(diffs), blocked)
    assert h3.verdict.startswith(f"{NOT_ESTIMABLE}: p:small_finding_recall, the measure is ")
    assert "150 of 10000" in h3.verdict and h3.verdict != PENDING
    assert len(h3.evidence) == 3  # the rows it had are still listed
    # a row that is merely missing (no record) is still waiting for data: pending
    assert verdict_h3(pd.DataFrame(diffs)).verdict == PENDING
    # the estimable rows decide it by its rule: no need of the missing value
    against = [_row("E7_vs_best", "B2", "diff:small_finding_recall", -0.05, -0.09, -0.01),
               *diffs[1:]]  # fmt: skip
    assert verdict_h3(pd.DataFrame(against), blocked).verdict == NOT_SUPPORTED
    # nothing blocked and every row there: the rule as before
    full = [*diffs, _row("E7_vs_best", "B2", "p_holm:small_finding_recall", 0.01)]
    assert verdict_h3(pd.DataFrame(full), blocked.iloc[0:0]).verdict == SUPPORTED


def test_h1_and_h2_built_the_same_way_read_not_estimable_intervals() -> None:
    from medcompress.evaluation.verdicts import NOT_ESTIMABLE, verdict_h1, verdict_h2

    rows = [
        _row("E7_vs_E2", "B2", "diff:drop_gap", 0.1, 0.05, 0.15),
        _row("E5:taylor_vs_E2", "B2", "diff:drop_gap", 0.2),  # its interval not estimable
        _row("best_pruning_vs_E3:w8", "", "diff:small_finding_recall", -0.1),
    ]
    blocked = _blocked(
        ("E5:taylor_vs_E2", "B2", "diff:drop_gap"),
        ("best_pruning_vs_E3:w8", "", "diff:small_finding_recall"),
    )
    assert verdict_h1(pd.DataFrame(rows), blocked).verdict.startswith(f"{NOT_ESTIMABLE}: ")
    assert verdict_h2(pd.DataFrame(rows), blocked).verdict.startswith(f"{NOT_ESTIMABLE}: ")
    assert verdict_h1(pd.DataFrame(rows)).verdict == INCONCLUSIVE  # as before, without records
    below = [*rows, _row("E6_vs_E2", "B2", "diff:drop_gap", -0.2, -0.3, -0.1)]
    assert verdict_h1(pd.DataFrame(below), blocked).verdict == NOT_SUPPORTED  # decided anyway


def test_combining_the_tests_keeps_not_estimable_and_names_the_test() -> None:
    from medcompress.evaluation.verdicts import combine_tests

    label = "not estimable: p:small_finding_recall, the measure is undefined"
    assert combine_tests(NOT_SUPPORTED, label) == f"{label} (external test)"
    assert combine_tests(label, INCONCLUSIVE) == f"{label} (internal test)"
    assert combine_tests(SUPPORTED, label) == "partly supported"
    assert combine_tests(PENDING, label) == PENDING  # data still to come


def test_the_label_is_read_from_the_records_beside_the_comparison_rows(tmp_path: Path) -> None:
    import numpy as np

    from medcompress.evaluation.compare_stage import _row as comparison_row
    from medcompress.evaluation.compare_stage import write_comparisons
    from medcompress.evaluation.comparisons import add_holm_rows
    from medcompress.evaluation.statistics import p_value_fields, p_value_from_draws
    from medcompress.evaluation.verdicts import load_not_estimable, write_verdicts

    draws = np.full(10_000, 0.02)
    undefined = draws.copy()
    undefined[:150] = np.nan  # 1.5% undefined: not estimable
    rows = [comparison_row("E7_vs_best", "B2", f"diff:{m}", 0.03, (0.01, 0.05))
            for m in ("small_finding_recall", "lesion_mask_effect")]  # fmt: skip
    for metric, values in (("small_finding_recall", undefined), ("lesion_mask_effect", draws)):
        rows.append({**comparison_row("E7_vs_best", "B2", f"p:{metric}", math.nan),
                     **p_value_fields(p_value_from_draws(values))})  # fmt: skip
    rows = add_holm_rows(rows, ["small_finding_recall", "lesion_mask_effect"])
    results = tmp_path / "results"
    (written,) = write_comparisons(rows, results)
    metrics = set(pd.read_csv(written)["metric"])
    assert "p:small_finding_recall" not in metrics and "p_holm:small_finding_recall" not in metrics
    blocked = load_not_estimable(results)
    assert set(blocked["metric"]) == {"p:small_finding_recall", "p_holm:small_finding_recall"}
    assert set(blocked["split"]) == {""}
    summary = pd.DataFrame(
        [_row("E7_vs_best", "B2", f"diff:{m}", 0.03, 0.01, 0.05)
         for m in ("small_finding_recall", "lesion_mask_effect")]
        + [_row("E7_vs_best", "B2", "p_holm:lesion_mask_effect", 0.0)]
    )  # fmt: skip
    text = write_verdicts(summary, tmp_path / "VERDICTS.md", blocked=blocked).read_text()
    assert "| **not estimable: p:small_finding_recall, the measure is undefined in 150 of " in text
    assert "## H3: pending" not in text and "## H1: pending" in text  # H1 still waits for data
    assert load_not_estimable(tmp_path / "nothing").empty


# --------------------------------------- H1 after the futility stop (note of 2026-12-27)

H1_E7 = _row("E7_vs_E2_seed0", "B2", "diff:drop_gap", 0.1, 0.05, 0.15)
H1_COMPARATOR = _row("E5:magnitude_vs_E2_seed0", "B2", "diff:drop_gap", -0.2, -0.3, -0.1)


def test_h1_is_exploratory_after_the_futility_stop_and_lists_its_two_arms_only() -> None:
    from medcompress.evaluation.verdicts import EXPLORATORY, verdict_h1

    others = [
        _row("E5:taylor_vs_E2_seed0", "B2", "diff:drop_gap", 0.31, 0.3, 0.32),
        _row("E7_vs_E2_seed0", "B1", "diff:drop_gap", 0.41, 0.4, 0.42),
        _row("E3:w4_vs_E2_seed0", "", "diff:drop_gap", 0.51, 0.5, 0.52),
        _row("E7_vs_E2_seed0", "B2", "diff:small_finding_recall", 0.61, 0.6, 0.62),
        _row("E7_vs_E2_3seed", "B2", "diff:drop_gap", 0.71, 0.7, 0.72),
        _row("E5:magnitude_vs_E2_3seed", "B2", "diff:drop_gap", 0.81, 0.8, 0.82),
    ]
    h1 = verdict_h1(pd.DataFrame([H1_COMPARATOR, *others, H1_E7]))
    assert h1.verdict == EXPLORATORY
    assert h1.evidence == (
        "E7_vs_E2_seed0 @B2 diff:drop_gap = 0.100 [0.050, 0.150]",
        "E5:magnitude_vs_E2_seed0 @B2 diff:drop_gap = -0.200 [-0.300, -0.100]",
    )
    assert "not read" not in h1.rule and "exploratory after a futility stop" in h1.rule
    # whatever the intervals say, it is never a confirmatory word
    for low, high in ((0.1, 0.2), (-0.2, -0.1), (-0.1, 0.1)):
        rows = [{**r, "ci_low": low, "ci_high": high} for r in (H1_E7, H1_COMPARATOR)]
        assert verdict_h1(pd.DataFrame(rows)).verdict == EXPLORATORY


def test_h1_stays_pending_while_one_of_its_two_seed0_rows_is_absent() -> None:
    from medcompress.evaluation.verdicts import verdict_h1

    three_seed = [_row(f"{arm}_vs_E2_3seed", "B2", "diff:drop_gap", 0.1, 0.05, 0.15)
                  for arm in ("E7", "E5:magnitude")]  # fmt: skip
    for present in (H1_E7, H1_COMPARATOR):
        h1 = verdict_h1(pd.DataFrame([present, *three_seed]))
        assert h1.verdict == PENDING and len(h1.evidence) == 1
    assert verdict_h1(pd.DataFrame(three_seed)).verdict == PENDING  # never read
    # an absent row is not hidden by the other one's record either
    blocked = _blocked(("E7_vs_E2_seed0", "B2", "diff:drop_gap"))
    assert verdict_h1(pd.DataFrame([H1_E7]), blocked).verdict == PENDING


def test_h1_after_the_futility_stop_names_an_interval_that_is_not_estimable() -> None:
    from medcompress.evaluation.verdicts import EXPLORATORY, NOT_ESTIMABLE, verdict_h1

    rows = [H1_E7, _row("E5:magnitude_vs_E2_seed0", "B2", "diff:drop_gap", -0.2)]
    blocked = _blocked(("E5:magnitude_vs_E2_seed0", "B2", "diff:drop_gap"))
    h1 = verdict_h1(pd.DataFrame(rows), blocked)
    assert h1.verdict.startswith(f"{NOT_ESTIMABLE}: E5:magnitude_vs_E2_seed0, the measure is ")
    assert len(h1.evidence) == 2  # the points stay
    other = _blocked(("E5:taylor_vs_E2_seed0", "B2", "diff:drop_gap"),
                     ("E7_vs_E2_3seed", "B2", "diff:drop_gap"))  # fmt: skip
    assert verdict_h1(pd.DataFrame([H1_E7, H1_COMPARATOR]), other).verdict == EXPLORATORY


def test_confirmatory_h1_rows_come_before_the_seed0_ones() -> None:
    from medcompress.evaluation.verdicts import NOT_ESTIMABLE, verdict_h1

    confirmatory = [_row(f"{arm}_vs_E2", "B2", "diff:drop_gap", 0.1, 0.05, 0.15)
                    for arm in ("E7", "E5:magnitude")]  # fmt: skip
    h1 = verdict_h1(pd.DataFrame([H1_E7, H1_COMPARATOR, *confirmatory]))
    assert h1.verdict == SUPPORTED and not any("seed0" in e for e in h1.evidence)
    blocked = _blocked(("E7_vs_E2", "B2", "diff:drop_gap"))
    seed0 = pd.DataFrame([H1_E7, H1_COMPARATOR])
    assert verdict_h1(seed0, blocked).verdict.startswith(NOT_ESTIMABLE)


def test_h1_names_the_comparator_of_the_committed_choice() -> None:
    import json

    from medcompress.evaluation.verdicts import H1_SEED0_ROWS
    from medcompress.seed_plan import CHOICE_FILE

    results = Path(__file__).resolve().parents[1] / "results"
    choice = json.loads((results / CHOICE_FILE).read_text(encoding="utf-8"))
    assert choice["futility_stop"] is True
    assert H1_SEED0_ROWS == ("E7_vs_E2_seed0", f"{choice['comparator']}_vs_E2_seed0")
