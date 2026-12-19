"""Metric suites computed from scored yes/no probes (no model needed).

A probe is one (image, finding) question. The model's answer to a probe is its
yes/no score from one forward pass (``VLMWrapper.score_yes_no``); the functions here
turn the scored probes into rows of the results schema:

* clinical: overall accuracy, macro-F1 and per-finding sensitivity / specificity,
* small findings: recall of positive, mask-annotated probes by lesion-size stratum,
* rare findings: recall by prevalence group,
* calibration: ECE, Brier score and the area under the risk-coverage curve.

Probe answers are never unparseable (the score always picks yes or no), so the
unparseable-answer rule of ``clinical.py`` only matters for the free-text suites.
Definitions (what counts as the overall accuracy, which findings enter the small
finding recall, the pooling of the rare-finding recall) are proposals for the
pre-registration; ``docs/preregistration.md`` fixes them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from medcompress.data.masks import assign_size_stratum
from medcompress.evaluation import calibration, clinical, rare_findings, small_findings
from medcompress.evaluation.statistics import DrawInterval, bootstrap_interval


@dataclass(frozen=True)
class Metric:
    """One result row without its run identity (experiment, budget and seed come later)."""

    name: str
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    draws: int | None = None
    """Bootstrap draws behind the interval (None: no interval was computed)."""
    undefined_draws: int | None = None
    """Draws where the measure was undefined (amendment of 2026-12-18)."""
    interval: str = ""
    """``reported`` or the "not estimable: ..." reason; empty without an interval."""
    reduced_draws: Mapping[str, int] | None = None
    """A macro measure's reduced draws per finding (reading (c), 2026-12-19); None otherwise."""

    @classmethod
    def with_interval(cls, name: str, value: float, interval: DrawInterval) -> Metric:
        """A metric with its bootstrap interval and the interval's count of undefined draws
        (and, for a macro measure, its reduced draws)."""
        return cls(name, value, interval.low, interval.high, interval.draws,
                   interval.undefined, interval.status, interval.reduced)  # fmt: skip


@dataclass(frozen=True)
class ProbeOutcomes:
    """Scored probes, one entry per (image, finding).

    ``margin`` is ``log P(yes) - log P(no)``; ``area`` is the lesion area fraction
    (NaN without a mask) and ``has_mask`` tells whether a lesion mask exists.
    ``yes_blank`` (optional) is the predicted answer on the blanked image.
    """

    sample_ids: tuple[str, ...]
    findings: tuple[str, ...]
    truth: np.ndarray
    yes: np.ndarray
    margin: np.ndarray
    area: np.ndarray
    has_mask: np.ndarray
    yes_blank: np.ndarray | None = None
    clusters: np.ndarray | None = None
    """The bootstrap cluster of each probe: PolypGen's video sequence (RC-X2 part B,
    2026-12-13); None: the image (``sample_ids``), as on the internal tests."""

    def __post_init__(self) -> None:
        n = len(self.sample_ids)
        sizes = {len(self.findings), len(self.truth), len(self.yes), len(self.margin)}
        sizes |= {len(self.area), len(self.has_mask)}
        for optional in (self.yes_blank, self.clusters):
            if optional is not None:
                sizes.add(len(optional))
        if sizes != {n}:
            raise ValueError("all probe arrays must have the same length")
        if n == 0:
            raise ValueError("no probes")

    @property
    def cluster_labels(self) -> np.ndarray:
        """What every interval resamples by: the clusters, or else the images."""
        return np.asarray(self.sample_ids) if self.clusters is None else np.asarray(self.clusters)

    @property
    def p_yes(self) -> np.ndarray:
        """Probability of "yes" renormalised over the two answers."""
        return 1.0 / (1.0 + np.exp(-np.clip(self.margin, -50.0, 50.0)))

    @property
    def correct(self) -> np.ndarray:
        """Whether the predicted answer equals the label."""
        return self.yes == self.truth

    def finding_index(self, order: Sequence[str]) -> np.ndarray:
        """Integer code of each probe's finding in ``order``."""
        lookup = {name: i for i, name in enumerate(order)}
        return np.array([lookup[f] for f in self.findings], dtype=int)


def _ci_kwargs(n_resamples: int, alpha: float, seed: int) -> dict[str, Any]:
    return {"n_resamples": n_resamples, "alpha": alpha, "seed": seed}


# ---------------------------------------------------------------------- clinical


def _macro_f1_from_codes(codes: np.ndarray, n_findings: int) -> float:
    """Macro-F1 from rows ``[finding_index, truth, predicted]`` (undefined F1 left out)."""
    finding, truth, pred = codes[:, 0], codes[:, 1].astype(bool), codes[:, 2].astype(bool)
    tp = np.bincount(finding, weights=(truth & pred), minlength=n_findings)
    fp = np.bincount(finding, weights=(~truth & pred), minlength=n_findings)
    fn = np.bincount(finding, weights=(truth & ~pred), minlength=n_findings)
    denominator = 2 * tp + fp + fn
    defined = denominator > 0
    if not defined.any():
        return math.nan
    return float(np.mean(2 * tp[defined] / denominator[defined]))


def _f1_left_out(codes: np.ndarray, n_findings: int) -> np.ndarray:
    """The findings macro-F1 leaves out on these rows (no true or predicted positive)."""
    finding, truth, pred = codes[:, 0], codes[:, 1].astype(bool), codes[:, 2].astype(bool)
    return np.bincount(finding, weights=(truth | pred), minlength=n_findings) == 0


def _balanced_left_out(codes: np.ndarray, n_findings: int) -> np.ndarray:
    """The findings the macro balanced accuracy leaves out on these rows (lacking a class)."""
    finding, truth = codes[:, 0], codes[:, 1].astype(bool)
    pos = np.bincount(finding, weights=truth, minlength=n_findings)
    neg = np.bincount(finding, weights=~truth, minlength=n_findings)
    return (pos == 0) | (neg == 0)


def _macro_balanced_accuracy_from_codes(codes: np.ndarray, n_findings: int) -> float:
    """Mean over findings of (sensitivity + specificity) / 2; findings lacking a class are left out.

    Rows are ``[finding_index, truth, predicted]``. Unlike the overall accuracy, every finding
    counts once and its positives weigh as much as its negatives, so a model that drifts
    towards "no" cannot hide a loss of recall behind the many absent findings.
    """
    finding, truth, pred = codes[:, 0], codes[:, 1].astype(bool), codes[:, 2].astype(bool)
    tp = np.bincount(finding, weights=(truth & pred), minlength=n_findings)
    pos = np.bincount(finding, weights=truth, minlength=n_findings)
    tn = np.bincount(finding, weights=(~truth & ~pred), minlength=n_findings)
    neg = np.bincount(finding, weights=~truth, minlength=n_findings)
    both = (pos > 0) & (neg > 0)
    if not both.any():
        return math.nan
    return float(np.mean((tp[both] / pos[both] + tn[both] / neg[both]) / 2))


def clinical_metrics(
    out: ProbeOutcomes,
    findings: Sequence[str],
    *,
    n_resamples: int,
    alpha: float = 0.05,
    seed: int = 0,
) -> list[Metric]:
    """Overall accuracy, macro-F1 and macro balanced accuracy (with bootstrap CIs), and per
    finding: sensitivity, specificity, AUROC (with a bootstrap CI), the "yes" rate and the
    numbers of positive and negative probes.

    The AUROC is computed from the saved scores (``margin`` = log P(yes) - log P(no)), so it
    does not depend on the yes/no threshold; the "yes" rate shows that threshold. Together they
    tell a method that only shifts the bias (same AUROC, other "yes" rate) from one that loses
    discrimination (lower AUROC). Pre-registered secondary metrics (2026-11-02).

    The overall accuracy is the fraction of probes answered correctly; most probes ask about
    absent findings, so it mostly measures specificity. The macro balanced accuracy weighs
    every finding and both classes equally. The CIs resample
    images: all probes of one image (one ``sample_id``) are drawn together. Used by: all.
    """
    kwargs = {**_ci_kwargs(n_resamples, alpha, seed), "clusters": out.cluster_labels}
    accuracy = bootstrap_interval(lambda a: float(np.mean(a)), out.correct.astype(float), **kwargs)
    codes = np.stack(
        [out.finding_index(findings), out.truth.astype(int), out.yes.astype(int)], axis=1
    )
    n = len(findings)
    f1 = bootstrap_interval(lambda a: _macro_f1_from_codes(a, n), codes, **kwargs,
                            left_out=lambda a: _f1_left_out(a, n), names=findings)  # fmt: skip
    balanced = bootstrap_interval(
        lambda a: _macro_balanced_accuracy_from_codes(a, n), codes, **kwargs,
        left_out=lambda a: _balanced_left_out(a, n), names=findings,
    )  # fmt: skip
    metrics = [
        Metric("n_probes_scored", float(len(out.sample_ids))),
        Metric.with_interval("overall_accuracy", *accuracy),
        Metric.with_interval("macro_f1", *f1),
        Metric.with_interval("macro_balanced_accuracy", *balanced),
    ]
    truth = {f: [] for f in findings}
    pred: dict[str, list[bool]] = {f: [] for f in findings}
    for finding, label, answer in zip(out.findings, out.truth, out.yes, strict=True):
        truth[finding].append(bool(label))
        pred[finding].append(bool(answer))
    per_finding = clinical.per_finding_sensitivity_specificity(truth, pred)
    codes_of = out.finding_index(findings)
    images = out.cluster_labels
    for code, finding in enumerate(findings):
        metrics.append(Metric(f"sensitivity:{finding}", per_finding[finding]["sensitivity"]))
        metrics.append(Metric(f"specificity:{finding}", per_finding[finding]["specificity"]))
        metrics += discrimination_metrics(
            out.truth[codes_of == code], out.yes[codes_of == code],
            out.margin[codes_of == code], images[codes_of == code], finding,
            n_resamples=n_resamples, alpha=alpha, seed=seed,
        )  # fmt: skip
    return metrics


def discrimination_metrics(
    truth: np.ndarray,
    yes: np.ndarray,
    margin: np.ndarray,
    images: np.ndarray,
    finding: str,
    *,
    n_resamples: int,
    alpha: float = 0.05,
    seed: int = 0,
) -> list[Metric]:
    """``auroc:<f>`` (image-bootstrap CI), ``yes_rate:<f>``, ``n_positives:<f>``,
    ``n_negatives:<f>`` of one finding's probes. The AUROC is left out without both classes."""
    truth = np.asarray(truth, dtype=bool)
    if truth.size == 0:
        return []
    metrics = [
        Metric(f"yes_rate:{finding}", float(np.mean(np.asarray(yes, dtype=bool)))),
        Metric(f"n_positives:{finding}", float(truth.sum())),
        Metric(f"n_negatives:{finding}", float((~truth).sum())),
    ]
    if truth.all() or not truth.any():
        return metrics
    data = np.stack([truth.astype(float), np.asarray(margin, dtype=float)], axis=1)
    value, interval = bootstrap_interval(
        lambda a: clinical.auroc(a[:, 0] > 0.5, a[:, 1]),
        data,
        clusters=np.asarray(images),
        **_ci_kwargs(n_resamples, alpha, seed),
    )
    return [Metric.with_interval(f"auroc:{finding}", value, interval), *metrics]


# ---------------------------------------------------------------- small findings


def small_positive_strata(
    out: ProbeOutcomes, thresholds: Sequence[float], mask_findings: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Rows that count for the small-finding recall and their lesion-size stratum.

    Returns ``(keep, strata)``: ``keep`` marks positive probes of the findings that the
    lesion masks delineate and that have a mask and an area; ``strata`` gives the stratum
    (0 = smallest) of the rows where ``keep`` is true, in order.
    """
    wanted = np.array([f in set(mask_findings) for f in out.findings])
    keep = out.truth & out.has_mask & wanted & np.isfinite(out.area)
    strata = np.array(
        [assign_size_stratum(float(a), thresholds) for a in out.area[keep]], dtype=int
    )
    return keep, strata


def small_finding_metrics(
    out: ProbeOutcomes,
    thresholds: Sequence[float],
    mask_findings: Sequence[str],
    *,
    n_resamples: int,
    alpha: float = 0.05,
    seed: int = 0,
) -> list[Metric]:
    """Recall of positive, mask-annotated probes by lesion-size stratum.

    Only findings in ``mask_findings`` (the ones the lesion masks delineate) count.
    Stratum 0 is the smallest; ``small_finding_recall`` is its recall with a bootstrap
    CI over the images of the positives. ``thresholds`` are the frozen area cut points.
    Used by: all (primary endpoint at B2).
    """
    n_strata = len(thresholds) + 1
    keep, strata = small_positive_strata(out, thresholds, mask_findings)
    if not keep.any():
        raise ValueError("no positive, mask-annotated probes for the small-finding recall")
    detected = out.yes[keep]
    per_stratum = small_findings.recall_by_size_stratum(detected, strata.tolist(), n_strata)

    def stratum0_recall(codes: np.ndarray) -> float:
        in_small = codes[:, 1] == 0
        return float(codes[in_small, 0].mean()) if in_small.any() else math.nan

    codes = np.stack([detected.astype(int), strata], axis=1)
    images = out.cluster_labels[keep]  # an image with two masked findings moves as one
    value, interval = bootstrap_interval(
        stratum0_recall, codes, clusters=images, **_ci_kwargs(n_resamples, alpha, seed)
    )
    metrics = [
        Metric("n_mask_positives", float(keep.sum())),
        Metric.with_interval("small_finding_recall", value, interval),
    ]
    metrics += [Metric(f"recall_stratum:{s}", per_stratum[s]) for s in range(n_strata)]
    metrics += [Metric(f"n_stratum:{s}", float((strata == s).sum())) for s in range(n_strata)]
    return metrics


def blank_image_metrics(out: ProbeOutcomes) -> list[Metric]:
    """Balanced accuracy on real and on blank images and the drop between them.

    The drop is the image-reliance component of selection round R1: a model that still
    answers as well on a blank image does not use the image. Needs ``yes_blank``.
    """
    from medcompress.evaluation.image_reliance import macro_balanced_accuracy

    if out.yes_blank is None:
        raise ValueError("the probes were not scored on blank images")
    names, truth = list(out.findings), out.truth.tolist()
    original = macro_balanced_accuracy(names, truth, out.yes.tolist())
    blank = macro_balanced_accuracy(names, truth, out.yes_blank.tolist())
    return [
        Metric("original_balanced_accuracy", original),
        Metric("blank_balanced_accuracy", blank),
        Metric("blank_accuracy_drop", original - blank),
        Metric("blank_yes_rate", float(out.yes_blank.mean())),
    ]


# --------------------------------------------------------------- rare findings


def group_of_finding(groups: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """Invert ``{group: [findings]}`` to ``{finding: group}`` (no finding may be in two groups)."""
    mapping: dict[str, str] = {}
    for group, members in groups.items():
        for finding in members:
            if finding in mapping:
                raise ValueError(f"finding {finding!r} is in two prevalence groups")
            mapping[finding] = group
    return mapping


def rare_finding_metrics(
    out: ProbeOutcomes, groups: Mapping[str, Sequence[str]], *, pooling: str = "pooled"
) -> list[Metric]:
    """Recall of positive probes by prevalence group (``rare_recall:<group>``)."""
    membership = group_of_finding(groups)
    detected: dict[str, list[bool]] = {f: [] for f in membership}
    for finding, label, answer in zip(out.findings, out.truth, out.yes, strict=True):
        if label and finding in detected:
            detected[finding].append(bool(answer))
    recall = rare_findings.recall_by_prevalence_group(detected, membership, pooling=pooling)
    return [Metric(f"rare_recall:{group}", value) for group, value in recall.items()]


# ------------------------------------------------------------------ calibration


def calibration_metrics(out: ProbeOutcomes, *, n_bins: int) -> list[Metric]:
    """ECE (on the confidence of the predicted answer), Brier score and AURC.

    The confidence of an answer is the larger of P(yes) and P(no); the Brier score
    compares P(yes) with the label. The points of the reliability diagram
    (``reliability_*:<bin>``, non-empty bins) and of the risk-coverage curve
    (``risk_at_coverage:<percent>``) are written too, for the appendix plots.
    """
    p_yes = out.p_yes
    confidence = np.maximum(p_yes, 1.0 - p_yes)
    coverage, risk = calibration.risk_coverage_curve(confidence, out.correct)
    metrics = [
        Metric(
            "ece", calibration.expected_calibration_error(confidence, out.correct, n_bins=n_bins)
        ),
        Metric("brier", calibration.brier_score(p_yes, out.truth)),
        Metric("aurc", calibration.area_under_risk_coverage(coverage, risk)),
        Metric("mean_confidence", float(confidence.mean())),
    ]
    for b, share, accuracy, mean in calibration.reliability_bins(
        confidence, out.correct, n_bins=n_bins
    ):
        metrics += [
            Metric(f"reliability_share:{b}", share),
            Metric(f"reliability_accuracy:{b}", accuracy),
            Metric(f"reliability_confidence:{b}", mean),
        ]
    for level, value in calibration.risk_at_coverage(confidence, out.correct).items():
        metrics.append(Metric(f"risk_at_coverage:{level}", value))
    return metrics


# ------------------------------------------------------------- operating point

HEADLINE_WITHOUT: tuple[str, ...] = ("ulcerative_colitis",)
"""Secondary (pre-registered 2026-11-08): the headline accuracy at the operating point without
this finding, whose scores barely separate the classes (E2 seed 0: op sensitivity 0.27)."""
OP_SPECIFICITY = 0.95
"""Pre-registered operating point (2026-11-06): per model and finding, the probe-score
threshold that gives specificity 0.95 on that finding's validation negatives."""
OP_PREFIX = "op_"
OP_THRESHOLD = "op_threshold"


def fit_thresholds(
    out: ProbeOutcomes, findings: Sequence[str], specificity: float = OP_SPECIFICITY
) -> dict[str, float]:
    """``{finding: threshold}`` on the score (``margin``) with specificity >= ``specificity``.

    The threshold is the k-th smallest margin of the finding's negatives, k =
    ceil(specificity x negatives), and a probe answers "yes" when its margin is above it: at
    most ``1 - specificity`` of the negatives lie above, so on the split it was fitted on the
    specificity is ``specificity`` or a little more (ties). NaN without negatives.
    """
    codes = out.finding_index(findings)
    thresholds = {}
    for code, finding in enumerate(findings):
        negatives = np.sort(out.margin[(codes == code) & ~out.truth])
        if negatives.size == 0:
            thresholds[finding] = math.nan
            continue
        k = max(1, math.ceil(specificity * negatives.size - 1e-9))
        thresholds[finding] = float(negatives[k - 1])
    return thresholds


def operating_point_answers(out: ProbeOutcomes, thresholds: Mapping[str, float]) -> np.ndarray:
    """The "yes" answers at the operating point: margin above the finding's threshold.

    A finding without a threshold (no validation negatives, so none could be fitted) keeps its
    plain yes/no answers.
    """
    limits = np.array([thresholds.get(f, math.nan) for f in out.findings], dtype=float)
    return np.where(np.isnan(limits), out.yes, out.margin > np.nan_to_num(limits))


def operating_point_metrics(
    out: ProbeOutcomes,
    findings: Sequence[str],
    thresholds: Mapping[str, float],
    *,
    size_thresholds: Sequence[float] | None,
    mask_findings: Sequence[str] | None,
    n_resamples: int,
    alpha: float = 0.05,
    seed: int = 0,
) -> list[Metric]:
    """The clinical metrics at the operating point, prefixed ``op_``.

    ``op_threshold:<f>``, ``op_sensitivity:<f>``, ``op_specificity:<f>``, ``op_yes_rate:<f>``,
    ``op_macro_balanced_accuracy`` (CI; the headline accuracy of H1 and H4), and with the
    lesion-size thresholds ``op_small_finding_recall`` (CI; the primary endpoint) and
    ``op_recall_stratum:<s>``. On validation the thresholds are fitted on the same probes, so
    the specificity there is 0.95 by construction; every test uses them unchanged.
    """
    from dataclasses import replace

    at = replace(out, yes=operating_point_answers(out, thresholds))
    metrics = [Metric("op_target_specificity", OP_SPECIFICITY)]
    metrics += [Metric(f"{OP_THRESHOLD}:{f}", float(thresholds[f])) for f in findings]
    codes = np.stack([at.finding_index(findings), at.truth.astype(int), at.yes.astype(int)], axis=1)
    kwargs = {**_ci_kwargs(n_resamples, alpha, seed), "clusters": at.cluster_labels}
    n = len(findings)
    balanced = bootstrap_interval(
        lambda a: _macro_balanced_accuracy_from_codes(a, n), codes, **kwargs,
        left_out=lambda a: _balanced_left_out(a, n), names=findings,
    )  # fmt: skip
    metrics.append(Metric.with_interval("op_macro_balanced_accuracy", *balanced))
    for left_out in HEADLINE_WITHOUT:  # secondary (2026-11-08): the headline without a finding
        if left_out in findings and len(findings) > 1:
            code = list(findings).index(left_out)
            kept = codes[codes[:, 0] != code]
            remap = np.array([i - (i > code) for i in range(len(findings))])
            kept = np.stack([remap[kept[:, 0]], kept[:, 1], kept[:, 2]], axis=1)
            others = [f for f in findings if f != left_out]
            value = bootstrap_interval(
                lambda a: _macro_balanced_accuracy_from_codes(a, n - 1), kept,
                **{**kwargs, "clusters": at.cluster_labels[codes[:, 0] != code]},
                left_out=lambda a: _balanced_left_out(a, n - 1), names=others,
            )  # fmt: skip
            metrics.append(
                Metric.with_interval(f"op_macro_balanced_accuracy_without:{left_out}", *value)
            )
    index = at.finding_index(findings)
    for code, finding in enumerate(findings):
        rows = index == code
        truth, yes = at.truth[rows], at.yes[rows]
        sens = float(yes[truth].mean()) if truth.any() else math.nan
        spec = float((~yes[~truth]).mean()) if (~truth).any() else math.nan
        metrics += [
            Metric(f"op_sensitivity:{finding}", sens),
            Metric(f"op_specificity:{finding}", spec),
            Metric(f"op_yes_rate:{finding}", float(yes.mean()) if rows.any() else math.nan),
        ]
    if size_thresholds is not None and mask_findings is not None:
        keep, _ = small_positive_strata(at, size_thresholds, mask_findings)
        if keep.any():
            small = small_finding_metrics(
                at, size_thresholds, mask_findings, n_resamples=n_resamples, alpha=alpha, seed=seed
            )
            wanted = ("small_finding_recall", "recall_stratum:")
            metrics += [
                replace(m, name=OP_PREFIX + m.name) for m in small if m.name.startswith(wanted)
            ]
            metrics += tie_break_metrics(at, thresholds, size_thresholds, mask_findings)
    return metrics


OP_MASK_RECALL = "op_mask_positive_recall"
OP_SMALL_MARGIN = "op_small_margin_mean"
"""The tie-breaks of the comparator choice (pre-registration section 11, amendment of
2026-11-08, item 4 (ii) and (iii)), from the saved margins and the model's own thresholds."""


def tie_break_metrics(
    at: ProbeOutcomes,
    thresholds: Mapping[str, float],
    size_thresholds: Sequence[float],
    mask_findings: Sequence[str],
) -> list[Metric]:
    """``op_mask_positive_recall``: the recall at the operating point over every positive,
    mask-annotated probe of the mask findings (all size strata; 86 on validation);
    ``op_small_margin_mean``: the mean over the small ones (stratum 0) of the probe margin
    minus the model's own ``op_threshold`` of that probe's finding (polyp).

    ``at`` holds the answers at the operating point. Rows without a fitted threshold are left
    out of the margin mean (NaN if none is left).
    """
    keep, strata = small_positive_strata(at, size_thresholds, mask_findings)
    if not keep.any():
        return []
    rows = np.flatnonzero(keep)
    small = rows[strata == 0]
    limits = np.array([thresholds.get(at.findings[i], math.nan) for i in small], dtype=float)
    gaps = at.margin[small] - limits
    gaps = gaps[np.isfinite(gaps)]
    return [
        Metric(OP_MASK_RECALL, float(at.yes[rows].mean())),
        Metric(OP_SMALL_MARGIN, float(gaps.mean()) if gaps.size else math.nan),
    ]
