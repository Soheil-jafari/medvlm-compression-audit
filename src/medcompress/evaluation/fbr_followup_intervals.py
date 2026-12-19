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
    audit_probe_row: np.ndarray
    """For each audit probe, a probe row of the same image (its weight is the image's)."""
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
    first: dict[str, int] = {}
    for i, image in enumerate(base.images.tolist()):
        first.setdefault(image, i)
    missing = set(base.audit_images.tolist()) - set(first)
    if missing:  # a count, never an id: the printed lines are sent back
        raise OutcomesMismatch(f"audit probes of {len(missing)} images without probes")
    return Table(
        keys=base.keys, images=base.images, codes=base.codes, truth=base.truth,
        small=base.small, audit_keys=base.audit_keys,
        audit_probe_row=np.array([first[i] for i in base.audit_images.tolist()], dtype=int),
        findings=tuple(settings.findings),
    )  # fmt: skip


def align(arrays: Mapping[str, np.ndarray], table: Table, what: str) -> SideArrays:
    """``what``'s outcomes in the table's order; stops unless the probes, their labels and the
    audit probes are the same (``compare_stage._order``)."""
    from medcompress.evaluation import compare_stage as cs

    try:
        order = cs._order(cs._keys(arrays["probe_sample_ids"], arrays["probe_findings"]),
                          table.keys, what)  # fmt: skip
        audit = cs._order(cs._keys(arrays["audit_sample_ids"], arrays["audit_findings"]),
                          table.audit_keys, f"{what} (audit probes)")  # fmt: skip
    except ValueError as exc:
        raise OutcomesMismatch(str(exc)) from exc
    truth = arrays["probe_truth"].astype(bool)[order]
    if not np.array_equal(truth, table.truth):
        raise OutcomesMismatch(f"{what}: probe labels differ from the other side's")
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
            audit_w = weights[:, t.audit_probe_row]
            n_audit = audit_w.sum(axis=1)
            out[:, self.index["lesion_mask_effect"]] = np.where(
                n_audit > 0, (audit_w @ side.effect) / n_audit, np.nan
            )
        return out


def _nanmean_rows(columns: Sequence[np.ndarray]) -> np.ndarray:
    """The mean over the findings defined in each draw (NaN if none), as the evaluation's macro
    balanced accuracy leaves out a finding lacking a class."""
    stacked = np.stack(columns, axis=1)
    defined = np.isfinite(stacked)
    count = defined.sum(axis=1)
    total = np.where(defined, stacked, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def draw_weights(table: Table, n_resamples: int, seed: int) -> Iterable[np.ndarray]:
    """Batches of draw weights: each row counts how often each probe row is in the draw of
    ``statistics.resample_indices`` (images as clusters), the draws of RC-C1."""
    from medcompress.evaluation.statistics import resample_indices

    n = len(table.keys)
    batch: list[np.ndarray] = []
    for idx in resample_indices(n, n_resamples, seed, table.images):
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


def score_split(
    sides: Mapping[str, Mapping[str, np.ndarray]],
    settings: Any,
    *,
    n_resamples: int,
    seed: int,
) -> SplitDraws:
    """Point values and the draws of every side of one split, all on the same draws."""
    names = list(sides)
    table = build_table(sides[names[0]], settings)
    aligned = {name: align(sides[name], table, name) for name in names}
    scorer = Scorer(table, int(settings.n_bins))
    columns = {name: scorer.columns(a) for name, a in aligned.items()}
    ones = np.ones((1, len(table.keys)))
    point = {name: scorer.scores(ones, columns[name], aligned[name])[0] for name in names}
    parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for weights in draw_weights(table, n_resamples, seed):
        for name in names:
            parts[name].append(scorer.scores(weights, columns[name], aligned[name]))
    return SplitDraws(point, {name: np.concatenate(parts[name]) for name in names})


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
