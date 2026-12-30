"""Analysis D, "a threshold set on some of the new images" (pre-registration section 10, amendment
of 2026-12-30), made after the results of both tests and of analysis C were seen. Post hoc and
exploratory: medians and ranges over random splits only, never a confidence interval, a p-value
or a verdict.

1,000 random halves of PolypGen (seed 0), split by cluster and stratified by cluster type: one half
sets the threshold on n of its images, the other measures. Two rules: ``match`` (main), C(ii)'s
rule on the drawn images, and ``registered``, specificity 0.95 there. E2 goes through both like
every other model. ``seqN`` and ``seqN_neg`` stay in one half (:func:`units_of`, D only).

Before anything is written, every model's values must equal its committed rows, and with the full
set as both halves the match rule must give C(ii)'s committed recall. Writes ``results/exploratory/
post_hoc/refit.csv`` and ``paper/tables/post_hoc_refit.tex``; prints names and counts, no value, and
never a name or an id of PolypGen.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from medcompress.config import ConfigError
from medcompress.evaluation import post_hoc_analysis as pa
from medcompress.evaluation.probe_suites import OP_SPECIFICITY
from medcompress.evaluation.report import BALANCED_ACCURACY, SMALL_RECALL
from medcompress.evaluation.runner import EXTERNAL_SPLIT

PART = "refit"
SPLITS = 1000
SEED = 0
ALL = "all"
SIZES: tuple[int | str, ...] = (64, 128, 256, 512, ALL)
MATCH, REGISTERED = "match", "registered"
RULES = (MATCH, REGISTERED)
SHIPPED, SET, UPPER = "shipped", "set", "upper"
"""The kinds of threshold: as shipped, set on n images, set with the measuring half's labels."""
MEASURES: tuple[str, ...] = (SMALL_RECALL, pa.SPECIFICITY, BALANCED_ACCURACY)
NEAR, FAR, FAR_SHARE = 0.02, 0.05, 0.10
"""The readings: a median at most ``NEAR`` below; more than ``FAR`` below in at most ``FAR_SHARE``
of the draws."""
AVERAGE, RELIABLE = "enough_on_average", "reliable"
SHARE_RECALL, SHARE_SPECIFICITY = "share_recall_far_below_upper", "share_specificity_far_below_e2"
GROUPS: tuple[str, ...] = ("single_frames_without_negative", "single_frames_with_negative",
                           "sequences_without_negative", "sequences_with_negative")  # fmt: skip
"""Cluster types; the index is ``2 * sequence + negative``."""
COLUMNS: tuple[str, ...] = (
    "kind", "model", "reference", "rule", "threshold", "n", "metric", "value", "low", "high",
    "draws", "undefined_draws", "status",
)  # fmt: skip
"""``kind``: ``count``, ``images``, ``value`` (one model), ``difference`` (minus E2), ``share``,
``reading`` (1 or 0 per n), ``smallest_n`` and ``arms``. ``value`` is a median over the splits with
its 2.5 to 97.5 % range where ``low`` and ``high`` are given."""
TOLERANCE = 1e-9


def refit_sources() -> list[pa.Source]:
    """E2 first, then E3 ``w8`` and ``w4`` and the seven B2 pruning arms; seed 0, registered."""
    arms = [s.run for s in pa.recipe_sources() if s.post_hoc is None and s.run != pa.E2]
    wanted = {pa.E2, *arms} | {s.run for s in pa.cautious_sources()
                               if pa.arm_name(s.run) in ("E3:w8", "E3:w4")}  # fmt: skip
    return [s for s in pa.cautious_sources() if s.run in wanted]


def pruning_arms() -> list[str]:
    """The seven arms the paper's recommendation is read on."""
    return [s.name for s in refit_sources() if s.run.budget is not None]


# ------------------------------------------------------------------ the units that are split


def find_set(roots: Iterable[Path | str]) -> Path:
    """The folder of the frozen set (``external_test.csv``) below ``roots``."""
    from medcompress.data.polypgen import SET_FILE
    from medcompress.evaluation.fbr_followup_intervals import _sha256
    from medcompress.inputs import InputNotFound

    paths = [p for root in roots for p in sorted(Path(root).rglob(SET_FILE))]
    if not paths:
        raise InputNotFound(f"{PART}: the frozen set ({SET_FILE}) is not attached "
                            "(stamir/polypgen-external-set); nothing was computed")  # fmt: skip
    if len(paths) > 1 and len({_sha256(p) for p in paths}) > 1:
        raise ConfigError(f"copies of {SET_FILE} that differ: keep one dataset")
    return paths[0].parent


def sequence_numbers(folder: Path, results_root: Path) -> dict[str, str]:
    """``hashed cluster -> seqN`` ("" for a single frame) from the frozen set, whose digest must be
    the committed one. The number is the set's own ``sequence`` column: ``seqN`` and ``seqN_neg``
    have the same."""
    from medcompress.data.polypgen import FROZEN_RECORD, read_set, sample_id_of, set_digest

    record = json.loads((Path(results_root) / FROZEN_RECORD).read_text(encoding="utf-8"))
    rows = read_set(folder)
    if len(rows) != int(record["images"]) or set_digest(rows) != record["digest"]:
        raise ConfigError(f"{PART}: the attached set is not the frozen one")
    return {sample_id_of(str(r["cluster"])): str(r["sequence"]) for r in rows}


def units_of(clusters: np.ndarray, sequence: Mapping[str, str]) -> np.ndarray:
    """What is split, per image: its cluster, or ``seqN`` for both folders of one number."""
    if not set(clusters.tolist()) <= set(sequence):
        raise ConfigError(f"{PART}: the outcomes hold clusters that the frozen set does not")
    return np.array([sequence[c] or c for c in clusters.tolist()])


@dataclass(frozen=True)
class Data:
    """The images in the order of their hashed ids, so no file's row order matters."""

    names: tuple[str, ...]  # E2 first
    margin: np.ndarray  # (models, images)
    shipped: np.ndarray  # (models, images): "yes" at the registered threshold
    neg: np.ndarray
    small: np.ndarray
    unit: np.ndarray  # (images,): index of its unit
    group: np.ndarray  # (units,): index in GROUPS

    @property
    def pos(self) -> np.ndarray:
        return ~self.neg


def group_units(units: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(unit of each image, type of each unit)``; a sequence has more than one image."""
    names, unit = np.unique(units, return_inverse=True)
    images = np.bincount(unit, minlength=len(names))
    negatives = np.bincount(unit, weights=neg, minlength=len(names))
    return unit, 2 * (images > 1) + (negatives > 0)


def make_data(test: pa.Test, units: np.ndarray) -> Data:
    """The arrays of one test's models, one polyp probe per image."""
    keys = test.table.keys
    if len(set(keys.tolist())) != len(keys) or not (test.pos | test.neg).all():
        raise ConfigError(f"{PART}: one polyp probe per image is expected")
    order = np.argsort(keys, kind="stable")
    neg = test.neg[order]
    unit, group = group_units(units[order], neg)
    return Data(
        names=tuple(test.names),
        margin=np.stack([test.margins[n][order] for n in test.names]),
        shipped=np.stack([test.sides[n].yes_op[order] for n in test.names]),
        neg=neg, small=test.small[order], unit=unit, group=group,
    )  # fmt: skip


def splits(data: Data, n_splits: int, seed: int = SEED) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """``(images that set the threshold, in random order; the measuring half)`` per split. The
    first n of the order are the draw of size n, so the draws are nested."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(data.group == g) for g in range(len(GROUPS))]
    for _ in range(n_splits):
        first = np.zeros(len(data.group), dtype=bool)
        for units in members:
            size = len(units) // 2 + (int(rng.integers(2)) if len(units) % 2 else 0)
            first[rng.permutation(units)[:size]] = True
        inside = first[data.unit]
        yield rng.permutation(np.flatnonzero(inside)), np.flatnonzero(~inside)


# ------------------------------------------------------------------ thresholds and measures


def new_thresholds(data: Data, images: np.ndarray, rule: str) -> np.ndarray | None:
    """Every model's threshold on ``images``: the k-th smallest of its negative scores there
    (``fit_thresholds``); None without a negative. ``match``: k is the number of these negatives
    E2 answers "no" to at its registered threshold (``matched_recall``)."""
    negatives = images[data.neg[images]]
    if not len(negatives):
        return None
    if rule == MATCH:
        k = int((~data.shipped[0, negatives]).sum())
    else:
        k = math.ceil(OP_SPECIFICITY * len(negatives) - TOLERANCE)
    k = max(k, 1)
    return np.partition(data.margin[:, negatives], k - 1, axis=1)[:, k - 1]


def measure(data: Data, images: np.ndarray, yes: np.ndarray) -> np.ndarray:
    """``(models, MEASURES)`` of the answers ``yes`` (models, ``images``)."""
    neg, small = data.neg[images], data.small[images]
    specificity = 1.0 - yes[:, neg].mean(axis=1)
    balanced = (yes[:, ~neg].mean(axis=1) + specificity) / 2  # one finding
    return np.stack([yes[:, small].mean(axis=1), specificity, balanced], axis=1)


def usable(data: Data, half: np.ndarray) -> bool:
    """Whether a measuring half has a negative image and a small polyp."""
    return bool(data.neg[half].any() and data.small[half].any())


Key = tuple[str, str, Any]
"""Rule, kind of threshold, n (None without one)."""


def run_splits(data: Data, n_splits: int) -> tuple[dict[Key, np.ndarray], np.ndarray]:
    """``(rule, kind, n) -> (splits, models, MEASURES)``, NaN where undefined, and the number of
    images in each first half."""
    out: dict[Key, np.ndarray] = {}
    empty = np.full((n_splits, len(data.names), len(MEASURES)), math.nan)
    keys: list[Key] = [("", SHIPPED, None)]
    keys += [(r, kind, n) for r in RULES for kind, n in [*((SET, n) for n in SIZES), (UPPER, None)]]
    out = {key: empty.copy() for key in keys}
    images = np.zeros(n_splits)
    for i, (first, half) in enumerate(splits(data, n_splits)):
        images[i] = len(first)
        if len(first) < max(n for n in SIZES if isinstance(n, int)):
            raise ConfigError(f"{PART}: a first half holds fewer images than the largest n")
        if not usable(data, half):
            continue
        out["", SHIPPED, None][i] = measure(data, half, data.shipped[:, half])
        for rule, kind, n in keys[1:]:
            chosen = half if kind == UPPER else first if n == ALL else first[:n]
            limit = new_thresholds(data, chosen, rule)
            if limit is not None:
                yes = data.margin[:, half] > limit[:, None]
                out[rule, kind, n][i] = measure(data, half, yes)
    return out, images


# ------------------------------------------------------------------ the rows


def _row(kind: str, **cells: Any) -> dict[str, Any]:
    return {"kind": kind, **cells}


def _spread(values: np.ndarray) -> dict[str, Any]:
    """The median, the 2.5 to 97.5 % range over the splits, and how many are undefined."""
    there = values[np.isfinite(values)]
    out: dict[str, Any] = {"draws": len(there), "undefined_draws": len(values) - len(there)}
    if not len(there):
        return out | {"status": "undefined in every split"}
    low, middle, high = np.percentile(there, [2.5, 50.0, 97.5])
    return out | {"value": float(middle), "low": float(low), "high": float(high)}


def smallest_n(passes: Sequence[bool]) -> int | str | None:
    """The smallest n that passes together with every larger n (``passes`` in the order of
    :data:`SIZES`)."""
    found = None
    for n, ok in zip(reversed(SIZES), reversed(passes), strict=True):
        if not ok:
            break
        found = n
    return found


def reading_rows(values: Mapping[Key, np.ndarray], names: Sequence[str]) -> list[dict[str, Any]]:
    """The two fixed readings of the match rule: their shares, each n, the smallest n and the
    number of pruning arms that pass at n = all."""
    recall, specificity = MEASURES.index(SMALL_RECALL), MEASURES.index(pa.SPECIFICITY)
    rows, at_all = [], {AVERAGE: 0, RELIABLE: 0}
    for j, name in enumerate(names):
        if j == 0:
            continue  # E2 is the reference
        passes: dict[str, list[bool]] = {AVERAGE: [], RELIABLE: []}
        for n in SIZES:
            mine = values[MATCH, SET, n]
            ok = np.isfinite(mine[:, j, recall])  # the same splits for every threshold
            base = {"model": name, "rule": MATCH, "threshold": SET, "n": n, "draws": int(ok.sum()),
                    "undefined_draws": int((~ok).sum())}  # fmt: skip
            if not ok.any():
                passes[AVERAGE].append(False)
                passes[RELIABLE].append(False)
                continue
            hit, spec = mine[ok, j, recall], mine[ok, j, specificity]
            top, e2 = values[MATCH, UPPER, None][ok, j, recall], mine[ok, 0, specificity]
            shares = {SHARE_RECALL: float((hit < top - FAR - TOLERANCE).mean()),
                      SHARE_SPECIFICITY: float((spec < e2 - FAR - TOLERANCE).mean())}  # fmt: skip
            enough = bool(np.median(hit) >= np.median(top) - NEAR - TOLERANCE
                          and np.median(spec) >= np.median(e2) - NEAR - TOLERANCE)  # fmt: skip
            steady = enough and max(shares.values()) <= FAR_SHARE + TOLERANCE
            passes[AVERAGE].append(enough)
            passes[RELIABLE].append(steady)
            rows += [_row("share", metric=m, value=v, **base) for m, v in shares.items()]
            rows += [_row("reading", metric=m, value=int(v), **base)
                     for m, v in ((AVERAGE, enough), (RELIABLE, steady))]  # fmt: skip
        for reading, found in passes.items():
            n = smallest_n(found)
            rows.append(_row("smallest_n", model=name, rule=MATCH, threshold=SET, metric=reading,
                             n="none" if n is None else n))  # fmt: skip
            at_all[reading] += name in pruning_arms() and found[-1]
    return rows + [_row("arms", rule=MATCH, threshold=SET, n=ALL, metric=m, value=v)
                   for m, v in at_all.items()]  # fmt: skip


def refit_rows(
    data: Data, values: Mapping[Key, np.ndarray], images: np.ndarray, counts: Mapping[str, int]
) -> list[dict[str, Any]]:
    """Every line of ``refit.csv``: counts, values, differences from E2, then the readings."""
    rows = [_row("count", metric=m, value=v) for m, v in counts.items()]
    rows.append(_row("images", metric="images_in_the_first_half", n=ALL, **_spread(images)))
    for (rule, kind, n), found in values.items():
        where = {"rule": rule, "threshold": kind, "n": "" if n is None else n}
        for j, name in enumerate(data.names):
            for m, metric in enumerate(MEASURES):
                rows.append(_row("value", model=name, metric=metric, **where,
                                 **_spread(found[:, j, m])))  # fmt: skip
                if j:
                    rows.append(_row("difference", model=name, reference=data.names[0],
                                     metric=metric, **where,
                                     **_spread(found[:, j, m] - found[:, 0, m])))  # fmt: skip
    return rows + reading_rows(values, data.names)


# ------------------------------------------------------------------ the part


def check_against_c(data: Data, results_root: Path) -> int:
    """With the full set as both halves, the match rule must give C(ii)'s committed recall of every
    model (``cautious.csv``); names the models that differ, no value."""
    path = pa.values_path(results_root, "cautious")
    with path.open(encoding="utf-8", newline="") as handle:
        committed = {r["model"]: float(r["value"]) for r in csv.DictReader(handle)
                     if (r["test"], r["kind"], r["metric"])
                     == (EXTERNAL_SPLIT, "value", pa.MATCHED_RECALL)}  # fmt: skip
    every = np.arange(len(data.neg))
    limit = new_thresholds(data, every, MATCH)
    if limit is None:
        raise ConfigError(f"{PART}: the set has no negative image")
    found = measure(data, every, data.margin > limit[:, None])[:, MEASURES.index(SMALL_RECALL)]
    bad = [n for n, v in zip(data.names, found, strict=True)
           if n not in committed or abs(v - committed[n]) > TOLERANCE]  # fmt: skip
    if bad:
        raise ConfigError(f"{PART}: the match rule on the full set does not give C(ii)'s committed "
                          f"recall of {', '.join(bad)}")  # fmt: skip
    return len(data.names)


def run(config: Mapping[str, Any], *, outcomes: Sequence[Path], tables_dir: Path,
        n_splits: int | None = None) -> Path:  # fmt: skip
    """The part, from the outcomes to its two files."""
    from medcompress.evaluation.compare_stage import _settings
    from medcompress.evaluation.post_hoc_tables import write_table

    results_root = Path(config["paths"]["results_root"])
    sources = {s.name: s for s in refit_sources()}
    files = pa.find_outcomes(PART, outcomes)
    sequence = sequence_numbers(find_set(outcomes), results_root)
    test = pa.Test(EXTERNAL_SPLIT, {n: files[n, EXTERNAL_SPLIT] for n in sources},
                   _settings(config, external=True))  # fmt: skip
    point = test._measures(np.ones((1, len(test.table.keys))), MEASURES)
    test.point = {n: {m: float(v[0]) for m, v in row.items()} for n, row in point.items()}
    pa.check_committed(test, sources, results_root)
    print(f"{PART} {EXTERNAL_SPLIT}: {len(sources)} of {len(sources)} models equal their committed "
          "rows; 0 without committed rows yet", flush=True)  # fmt: skip

    units = units_of(test.table.images, sequence)
    data = make_data(test, units)
    print(f"{PART}: {check_against_c(data, results_root)} of {len(sources)} models give C(ii)'s "
          "committed recall with the full set as both halves", flush=True)  # fmt: skip
    clusters = {u: set(test.table.images[units == u].tolist()) for u in set(units.tolist())}
    counts = {"images": len(units), "negatives": int(data.neg.sum()),
              "small_polyps": int(data.small.sum()),
              "registered_clusters": len(set(test.table.images.tolist())),
              "joined_pairs": sum(len(c) > 1 for c in clusters.values()),
              **{g: int((data.group == i).sum()) for i, g in enumerate(GROUPS)}}  # fmt: skip
    for name, value in counts.items():
        print(f"{PART}: {name.replace('_', ' ')}: {value}", flush=True)

    values, images = run_splits(data, int(n_splits or SPLITS))
    lost = {"a measuring half": values["", SHIPPED, None]}
    lost |= {f"n = {n}": values[MATCH, SET, n] for n in SIZES}
    said = ", ".join(f"{k}: {int(np.isnan(v[:, 0, 0]).sum())}" for k, v in lost.items())
    print(f"{PART}: {len(images)} splits; undefined by {said}", flush=True)
    rows = refit_rows(data, values, images, counts)
    target = pa.values_path(results_root, PART)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{PART}: wrote {len(rows)} rows to {target}", flush=True)
    print(f"{PART}: wrote {write_table(results_root, tables_dir, PART)}", flush=True)
    return target
