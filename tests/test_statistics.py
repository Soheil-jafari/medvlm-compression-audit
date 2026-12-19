"""Statistics used for every reported comparison (synthetic inputs only)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from medcompress.evaluation.statistics import (
    bootstrap_ci,
    bootstrap_kendall_tau,
    holm_correction,
    kendall_tau,
    mcnemar_test,
    paired_bootstrap_ci,
    seed_mean_sd,
)


def _mean(x: np.ndarray) -> float:
    return float(np.mean(x))


def test_paired_bootstrap_identical_models() -> None:
    a = np.array([1, 0, 1, 1, 0, 1], dtype=float)
    assert paired_bootstrap_ci(_mean, a, a.copy(), n_resamples=200) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_constant_difference() -> None:
    diff, low, high = paired_bootstrap_ci(_mean, np.ones(50), np.zeros(50), n_resamples=200)
    assert (diff, low, high) == (1.0, 1.0, 1.0)


def test_paired_bootstrap_contains_observed_and_is_reproducible() -> None:
    rng = np.random.default_rng(1)
    a = rng.random(300) < 0.7
    b = rng.random(300) < 0.6
    first = paired_bootstrap_ci(_mean, a, b, n_resamples=500, seed=3)
    assert first == paired_bootstrap_ci(_mean, a, b, n_resamples=500, seed=3)
    diff, low, high = first
    assert low <= diff <= high
    assert math.isclose(diff, a.mean() - b.mean())


def test_paired_bootstrap_uses_the_same_images_for_both_models() -> None:
    # b equals a shifted by a constant on every image: the paired CI must be a point.
    a = np.linspace(0, 1, 40)
    diff, low, high = paired_bootstrap_ci(_mean, a + 0.1, a, n_resamples=300)
    assert math.isclose(diff, 0.1) and math.isclose(low, 0.1) and math.isclose(high, 0.1)


def _recall(x: np.ndarray) -> float:
    pos = x[:, 0] == 1
    return float(x[pos, 1].mean()) if pos.any() else math.nan


def test_paired_bootstrap_counts_undefined_draws_and_more_than_one_percent_is_not_estimable() -> (
    None
):
    """Amendment of 2026-12-18: columns label, prediction; the recall is undefined in a draw
    with no positive. One positive in 8 rows: about a third of the draws hold none, so the
    interval is "not estimable", with the count; the point value stays."""
    from medcompress.evaluation.statistics import paired_bootstrap_interval

    labels = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    a = np.stack([labels, np.array([1, 0, 0, 0, 0, 0, 0, 0])], axis=1)
    b = np.stack([labels, np.zeros(8, dtype=int)], axis=1)
    diff, low, high = paired_bootstrap_ci(_recall, a, b, n_resamples=300)
    assert diff == 1.0 and math.isnan(low) and math.isnan(high)
    diff, interval = paired_bootstrap_interval(_recall, a, b, n_resamples=300)
    assert diff == 1.0 and interval.draws == 300 and 60 < interval.undefined < 150
    assert not interval.estimable and interval.status.startswith("not estimable: ")
    assert f"{interval.undefined} of 300" in interval.status and "2026-12-18" in interval.status
    assert interval.record() == {"draws": 300, "undefined_draws": interval.undefined,
                                 "interval": interval.status}  # fmt: skip


def test_at_most_one_percent_undefined_is_reported_from_the_defined_draws() -> None:
    """Exactly 1% undefined is reported (reading (b)); one draw more is not estimable; no draw
    defined is not estimable; nothing is ever filled in."""
    from medcompress.evaluation.statistics import interval_from_draws, interval_status

    defined = np.linspace(0.0, 1.0, 9_900)
    interval = interval_from_draws(np.r_[defined, np.full(100, np.nan)], 0.05)
    assert interval.estimable and interval.undefined == 100 and interval.draws == 10_000
    expected = tuple(np.percentile(defined, [2.5, 97.5]))
    assert (interval.low, interval.high) == pytest.approx(expected)
    assert interval.status == "reported"
    over = interval_from_draws(np.r_[defined[:-1], np.full(101, np.nan)], 0.05)
    assert not over.estimable and over.undefined == 101 and math.isnan(over.low)
    assert interval_status(10_000, 101) == over.status
    none = interval_from_draws(np.full(50, np.nan), 0.05)
    assert none.undefined == 50 and not none.estimable
    assert not interval_from_draws(np.array([]), 0.05).estimable
    clean = interval_from_draws(np.array([0.1, 0.2, np.inf, 0.3]), 0.05)
    assert clean.undefined == 1 and not clean.estimable  # 1 of 4: more than 1%
    assert interval_from_draws(defined, 0.05).undefined == 0


def test_a_rare_undefined_draw_leaves_the_interval_as_it_was() -> None:
    """With at most 1% undefined the interval is the one the old code gave (the percentiles of
    the defined draws), so committed intervals with so few undefined draws are unchanged."""
    from medcompress.evaluation.statistics import bootstrap_interval

    labels = np.r_[np.ones(12, dtype=int), np.zeros(28, dtype=int)]
    data = np.stack([labels, (np.arange(40) % 3 > 0).astype(int)], axis=1)
    value, interval = bootstrap_interval(_recall, data, n_resamples=2_000, seed=3)
    _, low, high = bootstrap_ci(_recall, data, n_resamples=2_000, seed=3)
    assert interval.estimable and interval.undefined <= 20
    assert (interval.low, interval.high) == (low, high)
    finite = []
    from medcompress.evaluation.statistics import resample_indices

    for idx in resample_indices(40, 2_000, 3):
        finite.append(_recall(data[idx]))
    old = np.asarray(finite)
    old = old[np.isfinite(old)]
    assert (low, high) == tuple(float(v) for v in np.percentile(old, [2.5, 97.5]))


def test_paired_bootstrap_rejects_unpaired_input() -> None:
    with pytest.raises(ValueError, match="same number"):
        paired_bootstrap_ci(_mean, np.ones(3), np.ones(4))


def test_bootstrap_ci_single_model() -> None:
    value, low, high = bootstrap_ci(_mean, np.array([0.0, 1.0] * 50), n_resamples=500)
    assert value == 0.5 and low < 0.5 < high


@pytest.mark.parametrize(
    ("only_a", "only_b", "expected"),
    [(0, 10, (0.0, 2 * 0.5**10)), (3, 3, (3.0, 1.0)), (0, 0, (0.0, 1.0))],
)
def test_mcnemar_exact(only_a: int, only_b: int, expected: tuple[float, float]) -> None:
    both = 5
    a = [True] * both + [True] * only_a + [False] * only_b
    b = [True] * both + [False] * only_a + [True] * only_b
    statistic, p_value = mcnemar_test(a, b)
    assert statistic == expected[0]
    assert math.isclose(p_value, expected[1])


def test_mcnemar_chi_square_with_continuity_correction() -> None:
    a = [True] * 30 + [False] * 10
    b = [False] * 30 + [True] * 10
    statistic, p_value = mcnemar_test(a, b)
    assert math.isclose(statistic, (20 - 1) ** 2 / 40)
    assert math.isclose(p_value, stats.chi2.sf(statistic, 1))


def test_holm_correction_known_values() -> None:
    assert holm_correction([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_correction([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    assert holm_correction([]) == []
    with pytest.raises(ValueError):
        holm_correction([1.5])


def test_holm_is_monotone_in_sorted_order() -> None:
    p = np.random.default_rng(0).random(20)
    adjusted = np.asarray(holm_correction(p))
    order = np.argsort(p)
    assert np.all(np.diff(adjusted[order]) >= 0)
    assert np.all(adjusted >= p)


def test_seed_mean_sd() -> None:
    assert seed_mean_sd([1.0, 2.0, 3.0]) == (2.0, 1.0)
    mean, sd = seed_mean_sd([0.4])
    assert mean == 0.4 and math.isnan(sd)


def test_kendall_tau_extremes() -> None:
    assert kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_bootstrap_kendall_tau_agreeing_metrics() -> None:
    rng = np.random.default_rng(2)
    arms = {f"arm{k}": (rng.random(400) < 0.5 + 0.1 * k).astype(float) for k in range(4)}
    tau, low, high = bootstrap_kendall_tau(_mean, _mean, arms, n_resamples=100)
    assert tau == pytest.approx(1.0) and low == pytest.approx(1.0) and high == pytest.approx(1.0)


def test_cluster_bootstrap_resamples_whole_images() -> None:
    from medcompress.evaluation.statistics import resample_indices

    # three images with 1, 2 and 3 probes: every resample keeps whole images
    clusters = np.array(["a", "b", "b", "c", "c", "c"])
    for idx in resample_indices(6, 50, seed=1, clusters=clusters):
        for label in "abc":
            rows = np.flatnonzero(clusters == label)
            taken = np.isin(idx, rows)
            # an image is either absent or present with all its rows, the same number of times
            counts = [int(np.sum(idx == r)) for r in rows]
            assert taken.sum() == 0 or len(set(counts)) == 1
    with pytest.raises(ValueError, match="labels"):
        next(resample_indices(6, 1, seed=0, clusters=["a", "b"]))


def test_cluster_bootstrap_widens_the_interval_for_correlated_probes() -> None:
    # 40 images x 10 probes; within an image all probes share the outcome (fully correlated)
    rng = np.random.default_rng(0)
    per_image = rng.random(40) < 0.5
    outcomes = np.repeat(per_image, 10).astype(float)
    clusters = np.repeat(np.arange(40), 10)
    _, low, high = bootstrap_ci(np.mean, outcomes, n_resamples=2000, seed=0)
    _, c_low, c_high = bootstrap_ci(np.mean, outcomes, n_resamples=2000, seed=0, clusters=clusters)
    # resampling probes pretends there are 400 independent answers; images give the honest width
    assert (c_high - c_low) > 2.5 * (high - low)


def test_lazy_resampling_matches_the_old_batched_draws() -> None:
    from medcompress.evaluation.statistics import resample_indices

    batched = np.random.default_rng(7).integers(0, 13, size=(20, 13))
    lazy = np.stack(list(resample_indices(13, 20, seed=7)))
    assert np.array_equal(batched, lazy)


def test_result_files_are_ordered_the_same_on_every_platform(tmp_path: Path) -> None:
    """Sorted by path parts, case-sensitive (2026-12-03): ``data`` after the upper-case arm
    folders, as on Linux, also where paths compare case-insensitively (Windows)."""
    from medcompress.evaluation.aggregate import iter_result_files

    for folder in ("data", "E5/taylor/B1/seed0", "E5R/B2/seed0", "A4/n64/B2/seed0"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "data" / "summary.csv").write_text("metric,value\n")
    for folder in ("E5/taylor/B1/seed0", "E5R/B2/seed0", "A4/n64/B2/seed0"):
        (tmp_path / folder / "metrics.csv").write_text("experiment,budget,seed,metric,value\n")
    order = [f.relative for f in iter_result_files(tmp_path)]
    assert order == ["A4/n64/B2/seed0/metrics.csv", "E5/taylor/B1/seed0/metrics.csv",
                     "E5R/B2/seed0/metrics.csv", "data/summary.csv"]  # fmt: skip


def test_a_macro_measure_counts_its_reduced_draws_per_finding() -> None:
    """Reading (c), as confirmed 2026-12-19: a draw where a macro mean leaves a finding out has
    a value (it is not undefined); such draws are counted per finding beside the interval and do
    not change whether it is reported. A finding the point value leaves out is not listed, and
    an undefined draw is never counted as reduced."""
    from medcompress.evaluation.statistics import REDUCED, bootstrap_interval, reduced_counts

    # rows: finding (0 or 1), label; finding 1 has a single positive among 30 rows
    finding = np.r_[np.zeros(30, dtype=int), np.ones(30, dtype=int)]
    label = np.r_[np.arange(30) % 2, (np.arange(30) == 0).astype(int)]
    data = np.stack([finding, label], axis=1)

    def lacking(rows: np.ndarray) -> np.ndarray:
        pos = np.bincount(rows[:, 0], weights=rows[:, 1], minlength=2)
        neg = np.bincount(rows[:, 0], weights=1 - rows[:, 1], minlength=2)
        return (pos == 0) | (neg == 0)

    def macro_share(rows: np.ndarray) -> float:  # a stand-in macro mean over defined findings
        keep = ~lacking(rows)
        if not keep.any():
            return math.nan
        shares = [rows[rows[:, 0] == f, 1].mean() for f in np.flatnonzero(keep)]
        return float(np.mean(shares))

    value, interval = bootstrap_interval(macro_share, data, n_resamples=400, seed=1,
                                         left_out=lacking, names=["a", "b"])  # fmt: skip
    assert interval.estimable and interval.undefined == 0
    assert interval.reduced is not None and interval.reduced["a"] == 0
    assert 100 < interval.reduced["b"] < 200  # about (1 - 1/60) ** 60, a third of the draws
    assert interval.record()[REDUCED] == {"a": 0, "b": interval.reduced["b"]}
    plain = bootstrap_interval(macro_share, data, n_resamples=400, seed=1)[1]
    assert (plain.low, plain.high) == (interval.low, interval.high) and plain.reduced is None
    assert REDUCED not in plain.record()
    # a finding left out of the point value is not listed; an undefined draw is not reduced
    full = np.array([False, True])
    draws = [np.array([True, True]), np.array([False, True]), np.array([True, True])]
    assert reduced_counts(full, draws, ["a", "b"], [True, True, False]) == {"a": 1}


def test_a_bootstrap_p_value_follows_the_rule_for_undefined_draws() -> None:
    """Reading (f), as amended 2026-12-19: the same count, the same 1% threshold, "not
    estimable" above it (no value); at most 1% the p-value of the defined draws."""
    from medcompress.evaluation.statistics import bootstrap_p_value, p_value_from_draws

    defined = np.linspace(-0.2, 1.0, 9_900)
    p = p_value_from_draws(np.r_[defined, np.full(100, np.nan)])
    assert p.estimable and p.undefined == 100 and p.value == bootstrap_p_value(defined)
    assert p.record() == {"draws": 10_000, "undefined_draws": 100, "p_value": "reported"}
    over = p_value_from_draws(np.r_[defined[:-1], np.full(101, np.nan)])
    assert not over.estimable and math.isnan(over.value)
    assert over.status.startswith("not estimable: the measure is undefined in 101 of 10000")


def test_holm_keeps_the_family_size_when_a_p_value_is_not_estimable() -> None:
    from medcompress.evaluation.statistics import holm_correction, holm_with_not_estimable

    assert holm_with_not_estimable([0.01, 0.04]) == holm_correction([0.01, 0.04])
    adjusted = holm_with_not_estimable([0.01, math.nan])
    assert adjusted[0] == pytest.approx(0.02) and math.isnan(adjusted[1])  # m stays 2


def test_a_not_estimable_p_value_writes_no_row_and_names_its_reason() -> None:
    """compare_arms and add_holm_rows: a p-value with more than 1% undefined draws is not
    written as a row, nor its Holm value; both reasons go beside the rows."""
    from medcompress.evaluation.comparisons import add_holm_rows, compare_arms
    from medcompress.evaluation.statistics import split_interval_records

    labels = np.array([1, 0, 0, 0, 0, 0, 0, 0] * 1)
    a = np.stack([labels, np.array([1, 0, 0, 0, 0, 0, 0, 0])], axis=1)
    b = np.stack([labels, np.zeros(8, dtype=int)], axis=1)
    rng = np.random.default_rng(0)
    c, d = rng.random(8), rng.random(8)
    rows = compare_arms("x", "B2", a, b, {"recall": _recall}, n_resamples=300)
    rows += compare_arms("x", "B2", c, d, {"mean": np.mean}, n_resamples=300)
    rows = add_holm_rows(rows, ["recall", "mean"])
    plain, records = split_interval_records(rows)
    written = {r["metric"] for r in plain}
    assert "p:recall" not in written and "p_holm:recall" not in written
    assert {"diff:recall", "p:mean", "p_holm:mean"} <= written
    by_metric = {r["metric"]: r for r in records}
    assert by_metric["p:recall"]["p_value"].startswith("not estimable: the measure is undefined")
    assert by_metric["p_holm:recall"]["p_value"] == "not estimable: p:recall is not estimable"
    assert by_metric["p:mean"]["p_value"] == "reported"
    holm = next(r for r in plain if r["metric"] == "p_holm:mean")
    p_mean = next(r for r in plain if r["metric"] == "p:mean")
    assert holm["value"] == pytest.approx(min(1.0, 2 * p_mean["value"]))  # the family stays 2
