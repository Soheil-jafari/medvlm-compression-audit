"""Paired intervals of the FBR follow-up's differences (card RC-FU1, section 5; Kaggle CPU).

Each difference a - b of the follow-up's analysis gets a 95 % interval from a paired bootstrap
over images: every draw resamples images with replacement, all probes (and lesion-mask audit
probes) of a drawn image come together, and both sides are scored on the same draws. The draws,
their seed and the percentile interval are RC-C1's (``compare_stage``): ``statistics.
resample_indices`` with ``compare_stage.BOOTSTRAP_SEED``, ``evaluation.bootstrap_resamples``
draws, ``evaluation.ci_level``. Draws where a side's metric has no value are counted and decided
by the rule of the amendment of 2026-12-18 (``statistics.interval_from_draws``).

Every metric is recomputed in every draw from the per-probe outcomes, as a sum weighted by how
often each image was drawn (the same as scoring the resampled rows, but fast): the
operating-point answers (``probe_yes_op``) for the ``op_`` metrics and R, the plain answers for
``macro_balanced_accuracy``, the plain answer's confidence for ``ece``, the plain flips of the
audit probes for ``lesion_mask_effect``. The point value of each side is checked against its
committed row (``OUTCOMES_TOLERANCE``) before any interval is made.

Nothing here prints a value.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from medcompress.compression.fbr_followup import OUTCOMES_FILES, SUBDIR

OUTCOMES_TOLERANCE = 1e-9
"""The largest difference allowed between a point value recomputed from the outcomes and the
committed row (as ``scripts/check_outcomes.py``)."""
BATCH = 500
"""Draws scored at once (memory: ``BATCH x probes`` weights)."""
PAIRED_METRICS: tuple[str, ...] = (
    "R",
    "op_sensitivity:oesophagitis",
    "op_sensitivity:ulcerative_colitis",
    "op_specificity:oesophagitis",
    "op_specificity:ulcerative_colitis",
    "op_sensitivity:polyp",
    "op_specificity:polyp",
    "op_small_finding_recall",
    "op_macro_balanced_accuracy",
    "ece",
    "lesion_mask_effect",
    "macro_balanced_accuracy",
)
"""Card RC-FU1, section 4, without the four denominators (no difference is taken of them)."""
RARE: tuple[str, ...] = ("oesophagitis", "ulcerative_colitis")


class OutcomesMismatch(ValueError):
    """Two sides' outcomes cannot be paired, or a side does not reproduce its committed rows:
    the step stops (exit 5)."""


class ProbesDiffer(OutcomesMismatch):
    """The sides of one split do not hold the same probes, labels or audit probes: that split is
    "not computed" and the others go on; the script exits 5 at the end (card RC-FU1, section 2b,
    2026-12-19). The message holds side names and counts, never a sample id."""

    def __init__(self, reference: str, side: str, detail: str) -> None:
        self.reason = f"probes differ between {reference} and {side} ({detail})"
        super().__init__(self.reason)


# ------------------------------------------------------------------- discovery


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_recipe(roots: Iterable[Path | str]) -> dict[tuple[str, str], Path]:
    """``(label, split) -> outcomes file`` of the follow-up models, found by their path inside
    the attached hand-offs: ``.../fbr_followup/<label>/val/outcomes.npz`` (in
    ``FBRF_<label>_seed0_model``) and ``.../fbr_followup/<label>/test/outcomes_test*.npz`` (in
    ``FBRF_<label>_seed0_tests``). Byte-identical copies are kept once; copies that differ stop."""
    wanted = {tuple(Path(rel).parts): split for split, rel in OUTCOMES_FILES.items()}
    found: dict[tuple[str, str], Path] = {}
    conflicts = []
    for root in roots:
        for path in sorted(Path(root).rglob("*.npz")):
            parts = path.parts
            if len(parts) < 4 or parts[-4] != SUBDIR:
                continue
            split = wanted.get(parts[-2:])
            if split is None:
                continue
            key = (parts[-3], split)
            if key in found and found[key] != path:
                if _sha256(found[key]) != _sha256(path):
                    conflicts.append(f"recipe {key[0]} {split}: {found[key]} and {path}")
                continue
            found[key] = path
    if conflicts:
        raise OutcomesMismatch("outcome files of one follow-up model that differ:\n  "
                               + "\n  ".join(conflicts))  # fmt: skip
    return found


def registered_label(experiment: str, variant: str | None, budget: str | None) -> str:
    """The run label of ``exploratory.discover`` (seed 0): ``E5:magnitude@B2 seed0``."""
    arm = experiment + (f":{variant}" if variant else "")
    return arm + (f"@{budget}" if budget else "") + " seed0"


def discover_registered(
    roots: Sequence[Path | str], experiments: Sequence[str]
) -> dict[tuple[str, str], Path]:
    """``(run label, split) -> outcomes file`` of the registered runs, by their run path
    (``exploratory.discover``: the passes' ``rescored/`` folders and the outcome hand-offs)."""
    from medcompress.evaluation import exploratory

    try:
        runs, _ = exploratory.discover(roots, experiments)
    except ValueError as exc:
        raise OutcomesMismatch(str(exc)) from exc
    return {
        (label, split): path for label, run in runs.items() for split, path in run.files.items()
    }


# ------------------------------------------------------------------ alignment


@dataclass(frozen=True)
class Table:
    """The probes every side of one split shares (from the first side found)."""

    keys: np.ndarray
    images: np.ndarray
    codes: np.ndarray
    truth: np.ndarray
    small: np.ndarray
    audit_keys: np.ndarray
    audit_images: np.ndarray
    """Each audit probe's image: the clusters of the audit's own bootstrap, as RC-C1's."""
    findings: tuple[str, ...]


@dataclass(frozen=True)
class SideArrays:
    """One side's outcomes on a split, in the table's order."""

    yes: np.ndarray
    yes_op: np.ndarray
    confidence: np.ndarray
    correct_plain: np.ndarray
    effect: np.ndarray


def build_table(arrays: Mapping[str, np.ndarray], settings: Any) -> Table:
    """The shared probe table, by ``compare_stage.build_table`` (the frozen size thresholds and
    findings)."""
    from medcompress.evaluation import compare_stage as cs

    base = cs.build_table(arrays, settings.findings, settings.thresholds,
                          settings.mask_findings, settings.groups)  # fmt: skip
    return Table(
        keys=base.keys, images=base.images, codes=base.codes, truth=base.truth,
        small=base.small, audit_keys=base.audit_keys, audit_images=base.audit_images,
        findings=tuple(settings.findings),
    )  # fmt: skip


def align(
    arrays: Mapping[str, np.ndarray], table: Table, what: str, reference: str = "the first side"
) -> SideArrays:
    """``what``'s outcomes in the table's order (the table is ``reference``'s); raises
    :class:`ProbesDiffer` unless the probes, their labels and the audit probes are the same
    (``compare_stage._order``)."""
    from medcompress.evaluation import compare_stage as cs

    probes = cs._keys(arrays["probe_sample_ids"], arrays["probe_findings"])
    audits = cs._keys(arrays["audit_sample_ids"], arrays["audit_findings"])
    try:
        order = cs._order(probes, table.keys, what)
    except ValueError:
        raise ProbesDiffer(reference, what, f"{len(table.keys)} and {len(probes)} probes, "
                           "not the same set") from None  # fmt: skip
    try:
        audit = cs._order(audits, table.audit_keys, what)
    except ValueError:
        raise ProbesDiffer(reference, what, f"{len(table.audit_keys)} and {len(audits)} audit "
                           "probes, not the same set") from None  # fmt: skip
    truth = arrays["probe_truth"].astype(bool)[order]
    if not np.array_equal(truth, table.truth):
        differ = int((truth != table.truth).sum())
        raise ProbesDiffer(reference, what, f"labels differ on {differ} probes")
    if cs.OP_ANSWERS not in arrays:
        raise OutcomesMismatch(f"{what}: no operating-point answers ({cs.OP_ANSWERS})")
    yes = arrays["probe_yes"].astype(bool)[order]
    margin = arrays["probe_margin"].astype(float)[order]
    p_yes = 1.0 / (1.0 + np.exp(-np.clip(margin, -50.0, 50.0)))  # ProbeOutcomes.p_yes
    lesion = arrays["audit_lesion_flip"].astype(float)[audit]
    return SideArrays(
        yes=yes,
        yes_op=arrays[cs.OP_ANSWERS].astype(bool)[order],
        confidence=np.maximum(p_yes, 1.0 - p_yes),
        correct_plain=(yes == truth).astype(float),
        effect=lesion - arrays["audit_random_flip"].astype(float)[audit],
    )


# -------------------------------------------------------------------- metrics


class Scorer:
    """Every paired metric of a side as a function of the draw weights (image multiplicities per
    probe row): ``scores(W) -> (draws, metrics)``. ``W`` = ones gives the point values."""

    def __init__(self, table: Table, n_bins: int) -> None:
        self.table = table
        self.n_bins = n_bins
        self.index = {name: i for i, name in enumerate(PAIRED_METRICS)}

    def columns(self, side: SideArrays) -> np.ndarray:
        """The per-probe columns whose weighted sums give every metric."""
        t = self.table
        cols = [np.ones(len(t.truth))]
        for code, _ in enumerate(t.findings):
            pos = (t.codes == code) & t.truth
            neg = (t.codes == code) & ~t.truth
            cols += [pos, neg, pos & side.yes_op, neg & ~side.yes_op, pos & side.yes,
                     neg & ~side.yes]  # fmt: skip
        cols += [t.small, t.small & side.yes_op]
        bins = np.minimum((side.confidence * self.n_bins).astype(int), self.n_bins - 1)
        gap = side.correct_plain - side.confidence
        cols += [np.where(bins == b, gap, 0.0) for b in range(self.n_bins)]
        return np.stack([np.asarray(c, dtype=float) for c in cols], axis=1)

    def scores(self, weights: np.ndarray, columns: np.ndarray, side: SideArrays) -> np.ndarray:
        t = self.table
        sums = weights @ columns
        out = np.full((weights.shape[0], len(PAIRED_METRICS)), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            k = 1
            sens_op, spec_op, balanced_op, balanced_plain = {}, {}, [], []
            for finding in t.findings:
                pos, neg, tp_op, tn_op, tp, tn = (sums[:, k + j] for j in range(6))
                k += 6
                sens_op[finding] = np.where(pos > 0, tp_op / pos, np.nan)
                spec_op[finding] = np.where(neg > 0, tn_op / neg, np.nan)
                both = (pos > 0) & (neg > 0)
                balanced_op.append(np.where(both, (tp_op / pos + tn_op / neg) / 2, np.nan))
                balanced_plain.append(np.where(both, (tp / pos + tn / neg) / 2, np.nan))
            small, small_hit = sums[:, k], sums[:, k + 1]
            k += 2
            ece = np.abs(sums[:, k : k + self.n_bins]).sum(axis=1) / sums[:, 0]
            for finding in t.findings:
                if f"op_sensitivity:{finding}" in self.index:
                    out[:, self.index[f"op_sensitivity:{finding}"]] = sens_op[finding]
                    out[:, self.index[f"op_specificity:{finding}"]] = spec_op[finding]
            if all(f in sens_op for f in RARE):
                out[:, self.index["R"]] = (sens_op[RARE[0]] + sens_op[RARE[1]]) / 2
            out[:, self.index["op_small_finding_recall"]] = np.where(
                small > 0, small_hit / small, np.nan
            )
            out[:, self.index["op_macro_balanced_accuracy"]] = _nanmean_rows(balanced_op)
            out[:, self.index["macro_balanced_accuracy"]] = _nanmean_rows(balanced_plain)
            out[:, self.index["ece"]] = ece
        # lesion_mask_effect: from the audit's own draws (:func:`score_split`), as RC-C1's
        return out

    def lacking(self, weights: np.ndarray) -> np.ndarray:
        """``(draws, findings)``: the findings the macro means leave out of each draw (no
        positive or no negative drawn); labels only, so every side shares them."""
        t = self.table
        pos = np.stack([(t.codes == c) & t.truth for c in range(len(t.findings))], axis=1)
        neg = np.stack([(t.codes == c) & ~t.truth for c in range(len(t.findings))], axis=1)
        return ((weights @ pos.astype(float)) == 0) | ((weights @ neg.astype(float)) == 0)


def _nanmean_rows(columns: Sequence[np.ndarray]) -> np.ndarray:
    """The mean over the findings defined in each draw (NaN if none), as the evaluation's macro
    balanced accuracy leaves out a finding lacking a class."""
    stacked = np.stack(columns, axis=1)
    defined = np.isfinite(stacked)
    count = defined.sum(axis=1)
    total = np.where(defined, stacked, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def draw_weights(n: int, clusters: np.ndarray, n_resamples: int, seed: int) -> Iterable[np.ndarray]:
    """Batches of draw weights: each row counts how often each of the ``n`` rows is in the draw
    of ``statistics.resample_indices`` (``clusters`` resampled whole), the draws of RC-C1."""
    from medcompress.evaluation.statistics import resample_indices

    batch: list[np.ndarray] = []
    for idx in resample_indices(n, n_resamples, seed, clusters):
        batch.append(np.bincount(idx, minlength=n).astype(float))
        if len(batch) == BATCH:
            yield np.stack(batch)
            batch = []
    if batch:
        yield np.stack(batch)


# ------------------------------------------------------------------ the step


@dataclass(frozen=True)
class SplitDraws:
    """One split's point values and draws, by side name: ``(metrics,)`` and ``(draws, metrics)``."""

    point: dict[str, np.ndarray]
    draws: dict[str, np.ndarray]
    lacking: np.ndarray
    """``(draws, findings)``: the findings each draw leaves out of the macro means."""
    lacking_point: np.ndarray
    """The findings the point values leave out."""
    findings: tuple[str, ...]


MACRO_METRICS: tuple[str, ...] = ("macro_balanced_accuracy", "op_macro_balanced_accuracy")
"""The macro means, whose intervals carry their reduced draws (reading (c), 2026-12-19)."""
LESION = "lesion_mask_effect"


def score_split(
    sides: Mapping[str, Mapping[str, np.ndarray]],
    settings: Any,
    *,
    n_resamples: int,
    seed: int,
) -> SplitDraws:
    """Point values and the draws of every side of one split. The probe metrics share the image
    draws; the lesion-mask effect has the audit's own draws (audit images as clusters), with
    the same count and seed, as RC-C1's comparisons (card section 5, 2026-12-19). Raises
    :class:`ProbesDiffer` when the sides do not hold the same probes."""
    names = list(sides)
    table = build_table(sides[names[0]], settings)
    aligned = {name: align(sides[name], table, name, names[0]) for name in names}
    scorer = Scorer(table, int(settings.n_bins))
    columns = {name: scorer.columns(a) for name, a in aligned.items()}
    ones = np.ones((1, len(table.keys)))
    point = {name: scorer.scores(ones, columns[name], aligned[name])[0] for name in names}
    parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
    lacking = []
    for weights in draw_weights(len(table.keys), table.images, n_resamples, seed):
        lacking.append(scorer.lacking(weights))
        for name in names:
            parts[name].append(scorer.scores(weights, columns[name], aligned[name]))
    draws = {name: np.concatenate(parts[name]) for name in names}
    column = PAIRED_METRICS.index(LESION)
    n_audit = len(table.audit_keys)
    for name in names:
        effect = aligned[name].effect
        point[name][column] = float(effect.mean()) if n_audit else math.nan
        if not n_audit:
            draws[name][:, column] = math.nan
            continue
        values = [
            (w @ effect) / w.sum(axis=1)  # the mean over each draw's audit probes
            for w in draw_weights(n_audit, table.audit_images, n_resamples, seed)
        ]
        draws[name][:, column] = np.concatenate(values)
    return SplitDraws(point, draws, np.concatenate(lacking), scorer.lacking(ones)[0],
                      table.findings)  # fmt: skip


def check_points(
    point: Mapping[str, float], committed: Mapping[str, float | None], what: str
) -> None:
    """Stop when a recomputed point value differs from the committed row by more than
    :data:`OUTCOMES_TOLERANCE`, or has no value where the row has one (names only, no value).
    A metric without a committed row is not checked; its difference is not available."""
    bad = [
        metric for metric, value in point.items()
        if committed.get(metric) is not None
        and (not math.isfinite(value)
             or abs(value - float(committed[metric])) > OUTCOMES_TOLERANCE)  # type: ignore[arg-type]
    ]  # fmt: skip
    if bad:
        raise OutcomesMismatch(
            f"{what}: the outcomes do not reproduce the committed rows for {', '.join(bad)}"
        )
