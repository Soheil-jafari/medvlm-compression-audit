"""Statistics: paired bootstrap CIs, McNemar per finding, Holm correction, seed aggregation.

Analysis plan (pre-registered in docs/preregistration.md):
* paired bootstrap 95% CIs over test images for every metric difference,
* McNemar's test per finding for paired correct/incorrect outcomes,
* Holm correction across findings (and across the two primary endpoints),
* mean and SD over 3 seeds for training arms,
* Kendall's tau between rankings of arms by different metrics (H4), with a
  bootstrap CI over images.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

EXACT_MCNEMAR_MAX_DISCORDANT = 25
"""Below this many discordant pairs McNemar uses the exact binomial test."""

UNDEFINED_DRAWS_MAX_PERCENT = 1
"""At most this percentage of bootstrap draws may be undefined for an interval to be reported
(pre-registration section 10, amendment of 2026-12-18; "at most" includes it, reading (b))."""
UNDEFINED_DRAWS_RULE = "pre-registration section 10, amendment of 2026-12-18"
REPORTED = "reported"
CI_DRAWS = "_ci_draws"
CI_UNDEFINED = "_ci_undefined_draws"
CI_SUFFIXES: tuple[str, ...] = ("_ci_low", "_ci_high", CI_DRAWS, CI_UNDEFINED)
"""Suffixes of a summary dict's interval entries (``<name><suffix>``); never rows of their own."""


@dataclass(frozen=True)
class DrawInterval:
    """A percentile interval from bootstrap draws, with the count of undefined draws.

    ``reason`` is empty when the interval is reported; otherwise it says why the interval is
    "not estimable" (more than :data:`UNDEFINED_DRAWS_MAX_PERCENT` % of the draws undefined), and
    ``low`` and ``high`` are NaN. The point value is not part of it and always stays.
    """

    low: float
    high: float
    draws: int
    undefined: int
    reason: str = ""
    reduced: Mapping[str, int] | None = None
    """For a macro measure: per finding, the draws that left it out (it lacked a class there)
    while the measure kept a value (reading (c) as confirmed 2026-12-19); None otherwise. It
    does not affect whether the interval is reported."""

    @property
    def estimable(self) -> bool:
        return not self.reason

    @property
    def status(self) -> str:
        """``reported`` or the "not estimable: ..." text."""
        return self.reason or REPORTED

    def record(self) -> dict[str, Any]:
        """What is written beside the interval: the draws, the undefined ones, the status, and
        for a macro measure the reduced draws per finding."""
        out: dict[str, Any] = {"draws": self.draws, "undefined_draws": self.undefined,
                               "interval": self.status}  # fmt: skip
        if self.reduced is not None:
            out[REDUCED] = dict(self.reduced)
        return out


REDUCED = "reduced_draws"
"""The record's key for the reduced draws of a macro measure (reading (c), 2026-12-19)."""


def reduced_counts(
    left_out_full: np.ndarray, left_out_draws: Iterable[np.ndarray], names: Sequence[str],
    defined: Iterable[bool] | None = None,
) -> dict[str, int]:  # fmt: skip
    """Per finding of the point value (not left out of it), the draws that left it out.

    ``left_out_full`` flags the findings the point value leaves out; each item of
    ``left_out_draws`` flags those a draw leaves out; ``defined`` says, per draw, whether the
    measure had a value there (an undefined draw is counted as undefined, never as reduced).
    """
    base = np.asarray(left_out_full, dtype=bool)
    counts = np.zeros(len(names), dtype=int)
    flags = iter(defined) if defined is not None else None
    for lacking in left_out_draws:
        if flags is not None and not next(flags):
            continue
        counts += np.asarray(lacking, dtype=bool) & ~base
    return {name: int(c) for name, c, b in zip(names, counts, base, strict=True) if not b}


def interval_from_draws(samples: np.ndarray, alpha: float) -> DrawInterval:
    """The ``(alpha/2, 1 - alpha/2)`` percentile interval of bootstrap draws, by the rule for
    undefined draws (pre-registration section 10, amendment of 2026-12-18).

    A draw is undefined when its value is not finite (NaN: the measure has no value in that
    draw, e.g. a recall with no positive drawn). The undefined draws are counted. At most
    :data:`UNDEFINED_DRAWS_MAX_PERCENT` % undefined: the interval comes from the defined draws.
    More: "not estimable", with the reason and the count; nothing is filled in.
    """
    values = np.asarray(samples, dtype=float).ravel()
    draws = int(values.size)
    finite = values[np.isfinite(values)]
    undefined = draws - int(finite.size)
    status = interval_status(draws, undefined)
    if status != REPORTED:
        return DrawInterval(math.nan, math.nan, draws, undefined, status)
    low, high = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return DrawInterval(float(low), float(high), draws, undefined)


def interval_status(draws: int, undefined: int) -> str:
    """``reported``, or why an interval from ``draws`` with ``undefined`` of them undefined is
    "not estimable" (the rule of :func:`interval_from_draws`)."""
    if draws == 0:
        return "not estimable: no bootstrap draws"
    if 100 * undefined > UNDEFINED_DRAWS_MAX_PERCENT * draws:
        return (
            f"not estimable: the measure is undefined in {undefined} of {draws} bootstrap draws, "
            f"more than {UNDEFINED_DRAWS_MAX_PERCENT}% ({UNDEFINED_DRAWS_RULE})"
        )
    return REPORTED


INTERVAL_KEY = "_interval"
"""A row's private entry: its interval's :meth:`DrawInterval.record`. The writer takes it out
of the row and puts it in the file of interval counts beside the rows (``utils.io``)."""


def interval_fields(value: float, ci: DrawInterval | tuple[float, float] | None) -> dict[str, Any]:
    """A row's ``ci_low`` and ``ci_high`` (widened to hold ``value``; left out when the
    interval is not estimable or undefined) and, for a :class:`DrawInterval`, its record under
    :data:`INTERVAL_KEY`."""
    out: dict[str, Any] = {}
    if ci is None:
        return out
    if isinstance(ci, DrawInterval):
        out[INTERVAL_KEY] = ci.record()
        low, high = ci.low, ci.high
    else:
        low, high = ci
    if not (math.isnan(low) or math.isnan(high)):
        out["ci_low"], out["ci_high"] = min(low, value), max(high, value)
    return out


def split_interval_records(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(rows without their private entries, interval records)``: each record names its row's
    experiment, budget, seed and metric beside the draws, undefined draws and status. A row
    flagged :data:`NO_ROW` (not estimable) is left out of the rows; its record stays."""
    plain, records = [], []
    for row in rows:
        row = dict(row)
        record = row.pop(INTERVAL_KEY, None)
        if not row.pop(NO_ROW, False):
            plain.append(row)
        if record is not None:
            records.append({key: row[key] for key in ("experiment", "budget", "seed", "metric")}
                           | record)  # fmt: skip
    return plain, records


def interval_entries(name: str, interval: DrawInterval) -> dict[str, float]:
    """``<name>_ci_low``, ``_ci_high``, ``_ci_draws`` and ``_ci_undefined_draws`` of a summary
    dict (:data:`CI_SUFFIXES`)."""
    return {
        f"{name}_ci_low": interval.low,
        f"{name}_ci_high": interval.high,
        f"{name}{CI_DRAWS}": float(interval.draws),
        f"{name}{CI_UNDEFINED}": float(interval.undefined),
    }


def _cluster_groups(clusters: Sequence[object] | np.ndarray, n: int) -> list[np.ndarray]:
    """Row indices of each cluster, clusters in order of first appearance."""
    labels = np.asarray(clusters)
    if labels.shape[0] != n:
        raise ValueError(f"clusters has {labels.shape[0]} labels for {n} rows")
    order: dict[object, list[int]] = {}
    for i, label in enumerate(labels.tolist()):
        order.setdefault(label, []).append(i)
    return [np.asarray(rows, dtype=int) for rows in order.values()]


def resample_indices(
    n: int,
    n_resamples: int,
    seed: int,
    clusters: Sequence[object] | np.ndarray | None = None,
) -> Iterator[np.ndarray]:
    """Yield ``n_resamples`` row-index arrays, one resample at a time.

    Without ``clusters`` each resample draws ``n`` rows with replacement. With ``clusters``
    (one label per row, e.g. the image a probe was asked about) whole clusters are drawn
    with replacement and all rows of a drawn cluster are kept, so rows of one image move
    together: the bootstrap then resamples images, as pre-registered, even when an image
    contributes several probes. Draws are generated lazily, so memory stays at one
    resample however large ``n_resamples * n`` is.
    """
    rng = np.random.default_rng(seed)
    if clusters is None:
        for _ in range(n_resamples):
            yield rng.integers(0, n, size=n)
        return
    groups = _cluster_groups(clusters, n)
    k = len(groups)
    for _ in range(n_resamples):
        yield np.concatenate([groups[g] for g in rng.integers(0, k, size=k)])


def percentile_ci(samples: np.ndarray, alpha: float) -> tuple[float, float]:
    """The interval of :func:`interval_from_draws` as ``(low, high)``: the percentiles of the
    defined draws, or NaN when it is not estimable (more than 1% of the draws undefined, or
    none defined). Callers that write the count use :func:`interval_from_draws`."""
    interval = interval_from_draws(samples, alpha)
    return interval.low, interval.high


def paired_bootstrap_ci(
    metric: Callable[[np.ndarray], float],
    outcomes_a: np.ndarray,
    outcomes_b: np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[object] | np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return (difference, ci_low, ci_high) of metric(a) - metric(b), resampling images jointly.

    ``outcomes_a`` and ``outcomes_b`` hold per-image outcomes of two models on the
    **same** images, aligned along the first axis (any trailing shape, e.g.
    ``(n_images,)`` correctness or ``(n_images, 2)`` label/prediction pairs). The
    same resampled image indices are used for both models, so the CI reflects the
    paired design. Percentile interval; resamples where the metric is undefined
    (NaN, e.g. a recall with no positives drawn) are dropped. When rows are probes and an
    image has several, pass the image of each row as ``clusters`` (see
    :func:`resample_indices`).

    Used by: all comparisons; primary endpoints E7 vs best of E5/E6 at B2.
    """
    observed, interval = paired_bootstrap_interval(
        metric, outcomes_a, outcomes_b, n_resamples=n_resamples, alpha=alpha, seed=seed,
        clusters=clusters,
    )  # fmt: skip
    return observed, interval.low, interval.high


def paired_bootstrap_interval(
    metric: Callable[[np.ndarray], float],
    outcomes_a: np.ndarray,
    outcomes_b: np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[object] | np.ndarray | None = None,
) -> tuple[float, DrawInterval]:
    """``(difference, interval)`` as :func:`paired_bootstrap_ci`, the interval with its count of
    undefined draws (:func:`interval_from_draws`)."""
    a = np.asarray(outcomes_a)
    b = np.asarray(outcomes_b)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"Paired outcomes need the same number of images: {a.shape} vs {b.shape}")
    if a.shape[0] == 0:
        raise ValueError("Need at least one image.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")
    observed = float(metric(a)) - float(metric(b))
    indices = resample_indices(a.shape[0], n_resamples, seed, clusters)
    diffs = np.fromiter(
        (float(metric(a[idx])) - float(metric(b[idx])) for idx in indices),
        dtype=float,
        count=n_resamples,
    )
    return observed, interval_from_draws(diffs, alpha)


def paired_bootstrap_test(
    metric: Callable[[np.ndarray], float],
    outcomes_a: np.ndarray,
    outcomes_b: np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[object] | np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Return (difference, ci_low, ci_high, p_value) for metric(a) - metric(b).

    Same resampling as :func:`paired_bootstrap_ci` (including ``clusters``). The two-sided
    p-value is ``min(1, 2 * min(P(d* <= 0), P(d* >= 0)))`` over the bootstrap differences
    ``d*`` (with the +1 correction so it is never exactly 0).
    """
    observed, interval, p_value = paired_bootstrap_test_interval(
        metric, outcomes_a, outcomes_b, n_resamples=n_resamples, alpha=alpha, seed=seed,
        clusters=clusters,
    )  # fmt: skip
    return observed, interval.low, interval.high, p_value.value


def paired_bootstrap_test_interval(
    metric: Callable[[np.ndarray], float],
    outcomes_a: np.ndarray,
    outcomes_b: np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[object] | np.ndarray | None = None,
) -> tuple[float, DrawInterval, DrawPValue]:
    """``(difference, interval, p-value)`` as :func:`paired_bootstrap_test`, the interval and
    the p-value each with the count of undefined draws, under the same rule (the amendment of
    2026-12-18; its reading (f) as amended by the research lead, 2026-12-19)."""
    a = np.asarray(outcomes_a)
    b = np.asarray(outcomes_b)
    if a.shape[0] != b.shape[0] or a.shape[0] == 0:
        raise ValueError("Paired outcomes need the same, non-zero number of images.")
    observed = float(metric(a)) - float(metric(b))
    indices = resample_indices(a.shape[0], n_resamples, seed, clusters)
    diffs = np.fromiter(
        (float(metric(a[idx])) - float(metric(b[idx])) for idx in indices), float, n_resamples
    )
    return observed, interval_from_draws(diffs, alpha), p_value_from_draws(diffs)


@dataclass(frozen=True)
class DrawPValue:
    """A bootstrap p-value with its count of undefined draws (reading (f) of the amendment of
    2026-12-18, as amended 2026-12-19). ``value`` is NaN when it is not estimable."""

    value: float
    draws: int
    undefined: int
    reason: str = ""

    @property
    def estimable(self) -> bool:
        return not self.reason

    @property
    def status(self) -> str:
        return self.reason or REPORTED

    def record(self) -> dict[str, Any]:
        """What is written beside the p-value: the draws, the undefined ones, the status."""
        return {"draws": self.draws, "undefined_draws": self.undefined, "p_value": self.status}


def p_value_from_draws(diffs: np.ndarray) -> DrawPValue:
    """:func:`bootstrap_p_value` under the rule for undefined draws: at most
    :data:`UNDEFINED_DRAWS_MAX_PERCENT` % undefined, the p-value from the defined draws; more,
    "not estimable" with the reason (and no value)."""
    values = np.asarray(diffs, dtype=float).ravel()
    draws = int(values.size)
    undefined = draws - int(np.isfinite(values).sum())
    status = interval_status(draws, undefined)
    if status != REPORTED:
        return DrawPValue(math.nan, draws, undefined, status)
    return DrawPValue(bootstrap_p_value(values), draws, undefined)


NO_ROW = "_no_row"
"""A row's private flag: its value is not estimable, so the row is not written; its record
(the reason and counts) still goes beside the rows (:func:`split_interval_records`)."""


def p_value_fields(p_value: DrawPValue) -> dict[str, Any]:
    """A ``p:`` row's ``value`` and private entries: its record, and :data:`NO_ROW` when it is
    not estimable."""
    out: dict[str, Any] = {"value": p_value.value, INTERVAL_KEY: p_value.record()}
    if not p_value.estimable:
        out[NO_ROW] = True
    return out


def holm_with_not_estimable(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values where a not-estimable p-value (NaN) keeps the family's size:
    it enters as 1 (its hypothesis is never rejected) and its own adjusted value stays NaN.
    With every p-value estimable this is :func:`holm_correction`."""
    p = np.asarray(p_values, dtype=float)
    missing = ~np.isfinite(p)
    adjusted = holm_correction(np.where(missing, 1.0, p).tolist())
    return [math.nan if m else a for a, m in zip(adjusted, missing.tolist(), strict=True)]


def bootstrap_p_value(diffs: np.ndarray) -> float:
    """Two-sided p-value of "no difference" from bootstrap differences ``d*``.

    ``min(1, 2 * min(P(d* <= 0), P(d* >= 0)))`` with the +1 correction, so it is never exactly
    0; undefined resamples (NaN) are dropped, and with none left the p-value is NaN.
    """
    finite = np.asarray(diffs, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return math.nan
    n = finite.size
    below = (np.sum(finite <= 0) + 1) / (n + 1)
    above = (np.sum(finite >= 0) + 1) / (n + 1)
    return float(min(1.0, 2 * min(below, above)))


def bootstrap_ci(
    metric: Callable[[np.ndarray], float],
    outcomes: np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[object] | np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return (value, ci_low, ci_high) of metric(outcomes) by resampling images.

    Rows are resampled one by one, or by cluster when ``clusters`` gives each row's image.
    """
    observed, interval = bootstrap_interval(
        metric, outcomes, n_resamples=n_resamples, alpha=alpha, seed=seed, clusters=clusters
    )
    return observed, interval.low, interval.high


def bootstrap_interval(
    metric: Callable[[np.ndarray], float],
    outcomes: np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[object] | np.ndarray | None = None,
    left_out: Callable[[np.ndarray], np.ndarray] | None = None,
    names: Sequence[str] = (),
) -> tuple[float, DrawInterval]:
    """``(value, interval)`` as :func:`bootstrap_ci`, the interval with its count of undefined
    draws (:func:`interval_from_draws`). For a macro measure, ``left_out(rows)`` flags the
    findings (``names``) it leaves out on those rows; the interval then carries the reduced
    draws per finding (:func:`reduced_counts`)."""
    data = np.asarray(outcomes)
    if data.shape[0] == 0:
        raise ValueError("Need at least one image.")
    observed = float(metric(data))
    values = np.empty(n_resamples)
    lacking = []
    for r, idx in enumerate(resample_indices(data.shape[0], n_resamples, seed, clusters)):
        sample = data[idx]
        values[r] = float(metric(sample))
        if left_out is not None:
            lacking.append(left_out(sample))
    interval = interval_from_draws(values, alpha)
    if left_out is not None:
        reduced = reduced_counts(left_out(data), lacking, names, np.isfinite(values))
        interval = replace(interval, reduced=reduced)
    return observed, interval


def mcnemar_test(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> tuple[float, float]:
    """Return (statistic, p-value) of McNemar's test (exact when discordant counts are small).

    ``b`` = pairs where only A is correct, ``c`` = pairs where only B is correct.
    With fewer than :data:`EXACT_MCNEMAR_MAX_DISCORDANT` discordant pairs the exact
    two-sided binomial test is used and the statistic is ``min(b, c)``; otherwise the
    chi-square test with continuity correction, ``(|b - c| - 1)^2 / (b + c)``.
    """
    from scipy import stats

    a = np.asarray(correct_a, dtype=bool)
    b_arr = np.asarray(correct_b, dtype=bool)
    if a.shape != b_arr.shape:
        raise ValueError("Paired outcomes must have the same shape.")
    only_a = int(np.sum(a & ~b_arr))
    only_b = int(np.sum(~a & b_arr))
    discordant = only_a + only_b
    if discordant == 0:
        return 0.0, 1.0
    if discordant < EXACT_MCNEMAR_MAX_DISCORDANT:
        k = min(only_a, only_b)
        p_value = min(1.0, 2.0 * float(stats.binom.cdf(k, discordant, 0.5)))
        return float(k), p_value
    statistic = (abs(only_a - only_b) - 1) ** 2 / discordant
    return float(statistic), float(stats.chi2.sf(statistic, df=1))


def holm_correction(p_values: Sequence[float]) -> list[float]:
    """Return Holm-adjusted p-values in the input order.

    Step-down: sort ascending, multiply the i-th smallest (0-based) by ``m - i``,
    enforce monotonicity with a running maximum, cap at 1.
    """
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return []
    if np.any((p < 0) | (p > 1) | ~np.isfinite(p)):
        raise ValueError("p-values must be finite and in [0, 1].")
    m = p.size
    order = np.argsort(p, kind="stable")
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def seed_mean_sd(values: Sequence[float]) -> tuple[float, float]:
    """Return mean and sample SD (ddof=1) over seeds; SD is NaN for a single seed."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("Need at least one value.")
    mean = float(np.mean(data))
    sd = float(np.std(data, ddof=1)) if data.size > 1 else math.nan
    return mean, sd


def kendall_tau(scores_x: Sequence[float], scores_y: Sequence[float]) -> float:
    """Return Kendall's tau-b between two score lists over the same arms (H4)."""
    from scipy import stats

    x = np.asarray(scores_x, dtype=float)
    y = np.asarray(scores_y, dtype=float)
    if x.shape != y.shape or x.size < 2:
        raise ValueError("Need two score lists of equal length >= 2.")
    return float(stats.kendalltau(x, y)[0])


def bootstrap_kendall_tau(
    metric_x: Callable[[np.ndarray], float],
    metric_y: Callable[[np.ndarray], float],
    outcomes_by_arm: Mapping[str, np.ndarray],
    *,
    n_resamples: int = 2_000,
    alpha: float = 0.05,
    seed: int = 0,
    clusters: Sequence[object] | np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return (tau, ci_low, ci_high) between arm rankings by two metrics (H4).

    ``outcomes_by_arm`` maps each arm to its per-image outcomes on the same images
    (aligned on the first axis). Images are resampled jointly for all arms, both
    metrics are recomputed per arm, and tau is taken between the two score lists.
    """
    arms = list(outcomes_by_arm)
    if len(arms) < 2:
        raise ValueError("Need at least two arms.")
    data = [np.asarray(outcomes_by_arm[arm]) for arm in arms]
    n = data[0].shape[0]
    if any(d.shape[0] != n for d in data):
        raise ValueError("All arms must be scored on the same images.")

    def tau_for(idx: np.ndarray | slice) -> float:
        xs = [metric_x(d[idx]) for d in data]
        ys = [metric_y(d[idx]) for d in data]
        return kendall_tau(xs, ys)

    observed = tau_for(slice(None))
    indices = resample_indices(n, n_resamples, seed, clusters)
    taus = np.fromiter((tau_for(idx) for idx in indices), float, n_resamples)
    low, high = percentile_ci(taus, alpha)
    return observed, low, high


def aggregate_results(
    results_root: Path,
    out_dir: Path,
    *,
    tables_dir: Path | None = None,
    figures_dir: Path | None = None,
    verdicts_path: Path | None = None,
    headline: str | None = None,
) -> list[Path]:
    """Stage entry point for ``scripts/08_aggregate_results.py``.

    Validates and collects every results CSV under ``results_root`` (runs,
    comparisons, selection, data summary), writes ``all_rows.csv`` and
    ``by_arm.csv`` (seed means and SDs, per split) to ``out_dir``; then, from the test-split
    rows and the rows not tied to a split only (never validation rows), the paper tables and
    ``numbers.tex`` to ``tables_dir`` (default ``paper/tables``), figures F1-F5 to
    ``figures_dir`` (default ``paper/figures``) and the H1-H4 verdicts to
    ``verdicts_path`` (default ``docs/results/VERDICTS.md``); defaults are relative
    to the repository. Paired CIs and Holm-corrected p-values come from the
    comparison rows (``evaluation/compare_stage``). ``headline`` is the pre-registered headline
    accuracy (F1, F4). Returns the paths written.

    Used by: all experiments (final step).
    """
    from medcompress.config import repo_root
    from medcompress.evaluation.aggregate import (
        external_rows,
        futility_stopped,
        load_results,
        paper_rows,
        primary_rows,
        seed0_rows,
        summarise_over_seeds,
        write_summary,
    )
    from medcompress.evaluation.figures import write_figures
    from medcompress.evaluation.report import write_tables
    from medcompress.evaluation.verdicts import load_not_estimable, write_verdicts

    if headline is None:  # the pre-registered value from configs/base.yaml
        from medcompress.config import load_config
        from medcompress.evaluation.compare_stage import headline_metric

        headline = headline_metric(load_config("base.yaml"))

    from medcompress.evaluation.appendix import write_appendix

    root = repo_root()
    everything = load_results(Path(results_root))
    written = write_summary(everything, Path(out_dir))
    rows = paper_rows(everything)  # the paper reports the test split, never validation rows
    if futility_stopped(Path(results_root)):  # every row at seed 0; 3 seeds: appendix_seeds.tex
        rows = seed0_rows(rows)
    summary = summarise_over_seeds(rows)
    tables = Path(tables_dir or root / "paper" / "tables")
    figures = Path(figures_dir or root / "paper" / "figures")
    from medcompress.evaluation.report import benchmark_excesses

    # the dagger marks the run it was measured on (2026-11-28): a row at seed 0 carries seed 0's
    # only (2026-12-17: round 2's seed 1 of E7 at B2 had marked seed 0's rows too)
    flagged_runs = {(e, b, seed) for e, b, seed, _x in benchmark_excesses(everything)}
    seed0_only = futility_stopped(Path(results_root))
    flagged = {(e, b) for e, b, seed in flagged_runs if seed == 0 or not seed0_only}
    any_seed = {(e, b) for e, b, _seed in flagged_runs}  # the 3-seed table (2026-12-18)
    written += write_tables(rows, summary, tables, flagged, any_seed)
    from medcompress.evaluation.external_tables import write_external_tables

    written += write_external_tables(
        rows, summary, Path(results_root), tables, flagged, flagged_runs
    )
    from medcompress.evaluation.report import write_budget_match

    written.append(write_budget_match(everything, tables))  # the search's rows (2026-11-16)
    from medcompress.evaluation.appendix import write_without_full_protection

    superseded = Path(results_root) / "superseded" / "inner_units_removable"
    written.append(write_without_full_protection(load_results(superseded), tables))
    primary = primary_rows(summary)  # without the sensitivity analyses (strict, unfiltered)
    written += write_figures(primary, figures, headline=headline)
    # compute used and the student checks are bookkeeping of every run, tied to no split
    written += write_appendix(everything, primary, tables, figures, flagged_runs)
    written.append(
        write_verdicts(
            primary,
            Path(verdicts_path or root / "docs" / "results" / "VERDICTS.md"),
            external=external_rows(summary),
            blocked=load_not_estimable(Path(results_root)),  # 2026-12-20
        )  # fmt: skip
    )
    return written
