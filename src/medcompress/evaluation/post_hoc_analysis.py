"""The CPU analyses of the amendment of 2026-12-27 (pre-registration section 10), made after the
results of both tests were seen. Post hoc and exploratory: values and intervals only, no p-value,
no correction, no verdict.

* **recipe** (part A): on PolypGen, the follow-up recipe minus the registered recovery of the same
  arm, the recipe arm minus the recipe E2, and the recipe E2 minus the registered E2.
* **seeds** (part B): seed values, mean and SD of E2, E7 and E5 magnitude at B2, E3 ``w8`` and
  ``w4`` on the three tests, and three seeds against three seeds, E5 magnitude and E7 at B2 minus
  E3 ``w8``. A side is the mean over its seeds, recomputed in every draw.
* **cautious** (part C): for the 22 models scored on PolypGen at seed 0, the AUROC of small polyps
  and of larger polyps against the negatives, and the small-polyp recall with the threshold moved
  until the specificity equals registered E2's; differences from E2; on PolypGen and on the
  filtered internal test. **The moved threshold uses the test's own labels: a diagnostic, never an
  operating point.**

* **refit** (analysis D, amendment of 2026-12-30): a threshold set on some PolypGen images and
  measured on the others, over random splits; in ``post_hoc_refit.py``.

The draws of A, B and C are the registered comparisons'
(``fbr_followup_intervals.draw_weights``: 10,000 resamples, seed 0): images on the internal
tests, PolypGen's clusters there; the lesion-mask effect has the draws of its own audit probes.
Every model is scored on the same draws. Before anything is written, each model's values must
equal its committed rows. Writes ``results/exploratory/post_hoc/<part>.csv`` and
``paper/tables/post_hoc_<part>.tex``; prints names and counts, no value.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from medcompress.config import ConfigError, RunContext
from medcompress.evaluation import fbr_followup_intervals as fi
from medcompress.evaluation.polypgen_centres import committed_values
from medcompress.evaluation.report import BALANCED_ACCURACY, MASK_EFFECT, SMALL_RECALL
from medcompress.evaluation.runner import EXTERNAL_SPLIT, RUN_FILES_BY_SPLIT
from medcompress.evaluation.statistics import interval_from_draws, reduced_counts
from medcompress.external_models import EXTERNAL_MODELS
from medcompress.post_hoc_models import QUANTIZED_SEEDS, RECIPE_MODELS, PostHocModel

BOOTSTRAP_SEED = 0
FILTERED, UNFILTERED = "test", "test_unfiltered"
POLYP = "polyp"
AUROC, YES_RATE = f"auroc:{POLYP}", f"yes_rate:{POLYP}"
SENSITIVITY, SPECIFICITY = f"op_sensitivity:{POLYP}", f"op_specificity:{POLYP}"
RECIPE_METRICS: tuple[str, ...] = (
    SMALL_RECALL, SENSITIVITY, SPECIFICITY, BALANCED_ACCURACY, AUROC, YES_RATE, MASK_EFFECT,
)  # fmt: skip
SEED_METRICS: tuple[str, ...] = (SMALL_RECALL, BALANCED_ACCURACY)
AUROC_SMALL, AUROC_LARGER = "auroc_small", "auroc_larger"
MATCHED_RECALL, MATCHED_SPECIFICITY = "small_recall_at_e2_specificity", "specificity_reached"
CAUTIOUS_METRICS: tuple[str, ...] = (AUROC_SMALL, AUROC_LARGER, MATCHED_RECALL)
PARTS: tuple[str, ...] = ("recipe", "seeds", "cautious", "refit")
COLUMNS: tuple[str, ...] = (
    "test", "kind", "model", "reference", "seed", "metric", "value", "ci_low", "ci_high",
    "draws", "undefined_draws", "reduced_draws", "status",
)  # fmt: skip
"""``kind``: ``value`` (one model), ``difference`` (model minus reference), ``seed``, ``mean``,
``sd`` (n - 1), ``count`` or ``peak_memory_bytes``."""
E2 = RunContext("E2", seed=0)
THREE_SEEDS: tuple[tuple[str, str | None, str | None], ...] = (
    ("E2", None, None), ("E7", None, "B2"), ("E5", "magnitude", "B2"), ("E3", "w8", None),
    ("E3", "w4", None),
)  # fmt: skip
"""Part B's arms: experiment, variant, budget."""
SEED_PAIRS: tuple[tuple[str, str], ...] = (("E5:magnitude@B2", "E3:w8"), ("E7@B2", "E3:w8"))


# ------------------------------------------------------------------ the models


@dataclass(frozen=True)
class Source:
    """One model: its name, its run and, for a post hoc one, its entry in the separate list."""

    name: str
    run: RunContext
    post_hoc: PostHocModel | None = None

    def relative(self, split: str) -> str:
        """The path its outcomes end with, inside whatever dataset holds them."""
        if self.post_hoc is None:
            return (self.run.run_dir("") / RUN_FILES_BY_SPLIT[split][1]).as_posix()
        from medcompress.evaluation.post_hoc import outcomes_file

        return outcomes_file("", self.post_hoc, split).as_posix()

    def rows(self, results_root: Path, split: str) -> Path:
        if self.post_hoc is None:
            return self.run.run_dir(results_root) / RUN_FILES_BY_SPLIT[split][0]
        from medcompress.evaluation.post_hoc import rows_file

        return rows_file(results_root, self.post_hoc, split)


def arm_name(run: RunContext) -> str:
    """``E5:magnitude@B2``."""
    return run.experiment_tag + (f"@{run.budget}" if run.budget else "")


def recipe_sources() -> list[Source]:
    """Part A: E2 first, then the 7 arms; each registered, then with the recipe."""
    out = []
    for model in RECIPE_MODELS:
        run = model.run.context
        out += [Source(arm_name(run), run), Source(f"{arm_name(run)} recipe", run, model)]
    return out


def seed_sources() -> list[Source]:
    """Part B: the five arms at seeds 0, 1 and 2."""
    added = {m.run.context: m for m in QUANTIZED_SEEDS}
    runs = [RunContext(e, seed=s, budget=b, variant=v)
            for e, v, b in THREE_SEEDS for s in (0, 1, 2)]  # fmt: skip
    return [Source(f"{arm_name(r)} seed{r.seed}", r, added.get(r)) for r in runs]


def cautious_sources() -> list[Source]:
    """Part C: the models scored on PolypGen at seed 0, E2 first."""
    runs = [m.run.context for m in EXTERNAL_MODELS if m.run.seed == 0]
    return [Source(arm_name(r), r) for r in sorted(runs, key=lambda r: r != E2)]


def _refit_sources() -> list[Source]:
    """Analysis D: registered E2, E3 ``w8`` and ``w4``, and the seven B2 pruning arms, seed 0."""
    from medcompress.evaluation.post_hoc_refit import refit_sources

    return refit_sources()


PART_INPUTS: Mapping[str, tuple[Callable[[], list[Source]], tuple[str, ...]]] = {
    "recipe": (recipe_sources, (EXTERNAL_SPLIT,)),
    "seeds": (seed_sources, (FILTERED, UNFILTERED, EXTERNAL_SPLIT)),
    "cautious": (cautious_sources, (EXTERNAL_SPLIT, FILTERED)),
    "refit": (_refit_sources, (EXTERNAL_SPLIT,)),
}


def find_outcomes(part: str, roots: Iterable[Path | str]) -> dict[tuple[str, str], Path]:
    """``(model, split) -> outcomes file`` of a part, by run path. Every missing one is named and
    nothing is computed; two copies that differ stop too."""
    from medcompress.inputs import InputNotFound

    make, splits = PART_INPUTS[part]
    wanted = {(s.name, split): Path(s.relative(split)).parts for s in make() for split in splits}
    by_tail: dict[tuple[str, ...], list[Path]] = {}
    lengths = {len(parts) for parts in wanted.values()}
    for root in roots:
        for path in sorted(Path(root).rglob("outcomes*.npz")):
            for n in lengths:
                by_tail.setdefault(path.parts[-n:], []).append(path)
    found, missing = {}, []
    for key, parts in wanted.items():
        paths = by_tail.get(parts, [])
        if not paths:
            missing.append("/".join(parts))
        elif len({fi._sha256(p) for p in paths} if len(paths) > 1 else {0}) > 1:
            raise ConfigError(f"copies of {'/'.join(parts)} that differ: keep one dataset")
        else:
            found[key] = paths[0]
    if missing:
        listed = "\n  ".join(missing)
        raise InputNotFound(f"{part}: {len(missing)} of {len(wanted)} outcomes files are not "
                            f"attached; nothing was computed:\n  {listed}")  # fmt: skip
    return found


# ------------------------------------------------------------------ measures per draw


def weighted_auroc(weights: np.ndarray, margin: np.ndarray, pos: np.ndarray,
                   neg: np.ndarray) -> np.ndarray:  # fmt: skip
    """The AUROC (ties one half, as ``clinical.auroc``) of ``pos`` against ``neg`` in every draw,
    ``weights`` being ``(draws, rows)`` multiplicities; NaN without both."""
    rows = np.flatnonzero(pos | neg)
    order = rows[np.argsort(margin[rows], kind="stable")]
    if not len(order):
        return np.full(len(weights), math.nan)
    score, w = margin[order], weights[:, order]
    start = np.flatnonzero(np.r_[True, score[1:] != score[:-1]])
    p = np.add.reduceat(w * pos[order], start, axis=1)
    n = np.add.reduceat(w * neg[order], start, axis=1)
    below = np.cumsum(n, axis=1) - n
    pairs = p.sum(axis=1) * n.sum(axis=1)
    wins = (p * (below + n / 2)).sum(axis=1)
    return np.divide(wins, pairs, out=np.full(len(w), math.nan), where=pairs > 0)


def matched_recall(
    weights: np.ndarray, margin: np.ndarray, neg: np.ndarray, small: np.ndarray,
    reference_right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """``(small recall, specificity)`` per draw with the threshold fitted in that draw: the k-th
    smallest margin of the drawn negatives (``probe_suites.fit_thresholds``), k the number of
    drawn negatives the reference answers "no" to at its registered operating point
    (``reference_right``), so the specificity is at least the reference's. NaN without a negative
    or without a small positive."""
    order = np.flatnonzero(neg)[np.argsort(margin[neg], kind="stable")]
    size = len(weights)
    if not len(order):
        return np.full(size, math.nan), np.full(size, math.nan)
    drawn = np.cumsum(weights[:, order], axis=1)
    total = drawn[:, -1]
    k = np.maximum(weights @ (reference_right & neg).astype(float), 1.0)
    limit = margin[order][(drawn >= k[:, None]).argmax(axis=1)]
    w = weights[:, small]
    n_small = w.sum(axis=1)
    hits = (w * (margin[small][None, :] > limit[:, None])).sum(axis=1)
    right = (weights[:, order] * (margin[order][None, :] <= limit[:, None])).sum(axis=1)
    ok = total > 0
    recall = np.divide(hits, n_small, out=np.full(size, math.nan), where=ok & (n_small > 0))
    return recall, np.divide(right, total, out=np.full(size, math.nan), where=ok)


class Test:
    """One test's shared probes and every model's outcomes on them, in one order."""

    __test__ = False  # not a test class

    def __init__(self, split: str, files: Mapping[str, Path], settings: Any) -> None:
        from medcompress.evaluation import compare_stage as cs

        self.split, self.settings, self.names = split, settings, list(files)
        arrays = {name: cs.read_outcomes(path) for name, path in files.items()}
        first = arrays[self.names[0]]
        table = fi.build_table(first, settings)
        if split == EXTERNAL_SPLIT:  # whole sequences are drawn, not images
            table = replace(table, images=first["probe_clusters"].astype(str),
                            audit_images=first["audit_clusters"].astype(str))  # fmt: skip
        self.table = table
        try:
            self.sides = {n: fi.align(a, table, n, self.names[0]) for n, a in arrays.items()}
        except fi.OutcomesMismatch as exc:
            raise ConfigError(str(exc)) from exc
        self.margins, areas = {}, {}
        for name, a in arrays.items():
            order = cs._order(cs._keys(a["probe_sample_ids"], a["probe_findings"]), table.keys,
                              name)  # fmt: skip
            self.margins[name] = a["probe_margin"].astype(float)[order]
            areas[name] = np.where(a["probe_has_mask"].astype(bool), a["probe_area"], np.nan)[order]
            if not np.array_equal(areas[name], areas[self.names[0]], equal_nan=True):
                raise ConfigError(f"{name}: lesion sizes differ from {self.names[0]}'s")
        polyp = table.codes == list(table.findings).index(POLYP)
        self.neg, self.pos = polyp & ~table.truth, polyp & table.truth
        self.small = self.pos & table.small
        self.larger = self.pos & np.isfinite(areas[self.names[0]]) & ~table.small
        self.scorer = fi.Scorer(table, int(settings.n_bins))
        self.columns = {name: self.scorer.columns(side) for name, side in self.sides.items()}

    def counts(self) -> dict[str, int]:
        return {"small_polyps": int(self.small.sum()), "larger_polyps": int(self.larger.sum()),
                "polyps_without_size": int((self.pos & ~self.small & ~self.larger).sum()),
                "negatives": int(self.neg.sum()),
                "clusters": len(set(self.table.images.tolist()))}  # fmt: skip

    def _measures(self, weights: np.ndarray, metrics: Sequence[str]) -> dict[str, dict]:
        out: dict[str, dict[str, np.ndarray]] = {}
        paired = [m for m in metrics if m in self.scorer.index and m != MASK_EFFECT]
        for name in self.names:
            side, margin = self.sides[name], self.margins[name]
            row: dict[str, np.ndarray] = {}
            if paired:
                scores = self.scorer.scores(weights, self.columns[name], side)
                row |= {m: scores[:, self.scorer.index[m]] for m in paired}
            for metric, pos in ((AUROC, self.pos), (AUROC_SMALL, self.small),
                                (AUROC_LARGER, self.larger)):  # fmt: skip
                if metric in metrics:
                    row[metric] = weighted_auroc(weights, margin, pos, self.neg)
            if YES_RATE in metrics:
                rows = (self.pos | self.neg).astype(float)
                asked = weights @ rows
                row[YES_RATE] = np.divide(weights @ (rows * side.yes), asked, where=asked > 0,
                                          out=np.full(len(weights), math.nan))  # fmt: skip
            if MATCHED_RECALL in metrics:
                right = ~self.sides[self.names[0]].yes_op
                row[MATCHED_RECALL], row[MATCHED_SPECIFICITY] = matched_recall(
                    weights, margin, self.neg, self.small, right
                )
            out[name] = row
        return out

    def score(self, metrics: Sequence[str], n_resamples: int) -> None:
        """Point values and draws of every model (``self.point``, ``self.draws``)."""
        n = len(self.table.keys)
        ones = np.ones((1, n))
        point = self._measures(ones, metrics)
        self.point = {name: {m: float(v[0]) for m, v in row.items()} for name, row in point.items()}
        parts: dict[str, dict[str, list]] = {name: {m: [] for m in point[name]} for name in point}
        lacking = []
        for weights in fi.draw_weights(n, self.table.images, n_resamples, BOOTSTRAP_SEED):
            lacking.append(self.scorer.lacking(weights))
            for name, row in self._measures(weights, metrics).items():
                for metric, values in row.items():
                    parts[name][metric].append(values)
        self.draws = {name: {m: np.concatenate(v) for m, v in row.items()}
                      for name, row in parts.items()}  # fmt: skip
        flags = np.concatenate(lacking)
        self.reduced = reduced_counts(self.scorer.lacking(ones)[0], flags, self.table.findings,
                                      ~flags.all(axis=1))  # fmt: skip
        if MASK_EFFECT in metrics:
            self._score_audit(n_resamples)

    def _score_audit(self, n_resamples: int) -> None:
        n = len(self.table.audit_keys)
        for name in self.names:
            self.point[name][MASK_EFFECT] = float(self.sides[name].effect.mean())
            self.draws[name][MASK_EFFECT] = np.empty(0)
        parts: dict[str, list] = {name: [] for name in self.names}
        images = self.table.audit_images
        for w in fi.draw_weights(n, images, n_resamples, BOOTSTRAP_SEED):
            for name in self.names:
                parts[name].append((w @ self.sides[name].effect) / w.sum(axis=1))
        for name in self.names:
            self.draws[name][MASK_EFFECT] = np.concatenate(parts[name])

    def row(self, kind: str, model: str, reference: str, metric: str, value: float,
            draws: np.ndarray, seed: str = "") -> dict[str, Any]:  # fmt: skip
        """One line of the output, with the interval of ``draws`` and its counts."""
        out: dict[str, Any] = {"test": self.split, "kind": kind, "model": model,
                               "reference": reference, "seed": seed, "metric": metric}  # fmt: skip
        if not math.isfinite(value):
            return out | {"status": "not estimable: the test lacks a label it needs"}
        interval = interval_from_draws(draws, float(self.settings.alpha))
        out |= {"value": value, "draws": interval.draws, "undefined_draws": interval.undefined,
                "status": interval.status}  # fmt: skip
        if metric == BALANCED_ACCURACY:
            out["reduced_draws"] = json.dumps(self.reduced)
        if interval.estimable:
            out |= {"ci_low": min(interval.low, value), "ci_high": max(interval.high, value)}
        return out

    def value(self, name: str, metric: str) -> dict[str, Any]:
        return self.row("value", name, "", metric, self.point[name][metric],
                        self.draws[name][metric])  # fmt: skip

    def difference(self, a: str, b: str, metric: str) -> dict[str, Any]:
        return self.row("difference", a, b, metric, self.point[a][metric] - self.point[b][metric],
                        self.draws[a][metric] - self.draws[b][metric])  # fmt: skip


# ------------------------------------------------------------------ the parts


def _plain(test: str, kind: str, model: str, metric: str, value: float, seed: str = "") -> dict:
    return {"test": test, "kind": kind, "model": model, "reference": "", "seed": seed,
            "metric": metric, "value": value, "status": ""}  # fmt: skip


def recipe_rows(tests: Mapping[str, Test]) -> list[dict[str, Any]]:
    """Part A's values and its 15 differences on every measure."""
    test = tests[EXTERNAL_SPLIT]
    names = [s.name for s in recipe_sources()]
    pairs = [(r, r.removesuffix(" recipe")) for r in names[1::2]]  # the same arm; E2 included
    pairs += [(r, "E2 recipe") for r in names[3::2]]
    rows = [test.value(n, m) for n in names for m in RECIPE_METRICS]
    return rows + [test.difference(a, b, m) for a, b in pairs for m in RECIPE_METRICS]


def seed_rows(tests: Mapping[str, Test], results_root: Path) -> list[dict[str, Any]]:
    """Part B: seeds, mean, SD, three seeds against three seeds, and the peak memory (seed 0's)."""
    arms: dict[str, list[Source]] = {}
    for source in seed_sources():
        arms.setdefault(arm_name(source.run), []).append(source)
    rows = []
    for arm, sources in arms.items():
        path = sources[0].run.run_dir(results_root) / "efficiency.csv"
        peak = committed_values(path)["peak_memory_bytes"]
        rows.append(_plain("", "peak_memory_bytes", arm, "peak_memory_bytes", peak, "0"))
    for split, test in tests.items():
        for metric in SEED_METRICS:
            for arm, sources in arms.items():
                values = [test.point[s.name][metric] for s in sources]
                rows += [_plain(split, "seed", arm, metric, v, str(s.run.seed))
                         for s, v in zip(sources, values, strict=True)]  # fmt: skip
                rows.append(_plain(split, "mean", arm, metric, float(np.mean(values))))
                rows.append(_plain(split, "sd", arm, metric, float(np.std(values, ddof=1))))
            for a, b in SEED_PAIRS:
                point, draws = [], []
                for arm in (a, b):
                    names = [s.name for s in arms[arm]]
                    point.append(float(np.mean([test.point[n][metric] for n in names])))
                    draws.append(np.mean([test.draws[n][metric] for n in names], axis=0))
                rows.append(test.row("difference", a, b, metric, point[0] - point[1],
                                     draws[0] - draws[1], "0,1,2"))  # fmt: skip
    return rows


def cautious_rows(tests: Mapping[str, Test]) -> list[dict[str, Any]]:
    """Part C: the counts, then every model's measures, E2's registered recall and specificity
    beside them, and the differences from E2."""
    rows = []
    for split, test in tests.items():
        rows += [_plain(split, "count", "", name, float(n)) for name, n in test.counts().items()]
        for name in test.names:
            rows += [test.value(name, m) for m in CAUTIOUS_METRICS]
            rows += [_plain(split, "value", name, m, test.point[name][m])
                     for m in (MATCHED_SPECIFICITY, SMALL_RECALL, SPECIFICITY)]  # fmt: skip
        rows += [test.difference(name, test.names[0], m)
                 for name in test.names[1:] for m in CAUTIOUS_METRICS]  # fmt: skip
    return rows


CHECKED: tuple[str, ...] = RECIPE_METRICS
"""The measures with a committed row; each model's must be reproduced."""


def check_committed(test: Test, sources: Mapping[str, Source], results_root: Path) -> list[str]:
    """Compare every model's point values with its committed rows; returns the post hoc models
    whose rows are not committed yet (a registered model without rows stops)."""
    absent = []
    for name in test.names:
        path = sources[name].rows(results_root, test.split)
        if sources[name].post_hoc is not None and not path.is_file():
            absent.append(f"{name} {test.split}")
            continue
        committed = committed_values(path)
        point = {m: v for m, v in test.point[name].items() if m in CHECKED}
        lost = [m for m in point if m not in committed]
        if lost:
            raise ConfigError(f"{name} {test.split}: no committed row for {', '.join(lost)}")
        try:
            fi.check_points(point, committed, f"{name} {test.split}")
        except fi.OutcomesMismatch as exc:
            raise ConfigError(str(exc)) from exc
    return absent


def run_part(
    config: Mapping[str, Any], *, part: str, outcomes: Sequence[Path], tables_dir: Path,
    n_resamples: int | None = None,
) -> Path:  # fmt: skip
    """Stage entry point for ``scripts/post_hoc_analysis.py``. For ``refit``, ``n_resamples`` is
    the number of random splits (1,000)."""
    if part == "refit":
        from medcompress.evaluation import post_hoc_refit

        return post_hoc_refit.run(config, outcomes=outcomes, tables_dir=tables_dir,
                                  n_splits=n_resamples)  # fmt: skip
    from medcompress.evaluation.compare_stage import _settings
    from medcompress.evaluation.post_hoc_tables import write_table

    make, splits = PART_INPUTS[part]
    sources = {s.name: s for s in make()}
    files = find_outcomes(part, outcomes)
    results_root = Path(config["paths"]["results_root"])
    metrics = {"recipe": RECIPE_METRICS, "seeds": SEED_METRICS,
               "cautious": (*CAUTIOUS_METRICS, SMALL_RECALL, SPECIFICITY)}[part]  # fmt: skip
    tests: dict[str, Test] = {}
    for split in splits:
        settings = _settings(config, external=split == EXTERNAL_SPLIT)
        test = Test(split, {name: files[name, split] for name in sources}, settings)
        test.score(metrics, int(n_resamples or settings.n_resamples))
        absent = check_committed(test, sources, results_root)
        equal = len(test.names) - len(absent)
        print(f"{part} {split}: {equal} of {len(test.names)} models equal their committed rows; "
              f"{len(absent)} without committed rows yet", flush=True)  # fmt: skip
        tests[split] = test
    rows = {"recipe": lambda: recipe_rows(tests), "seeds": lambda: seed_rows(tests, results_root),
            "cautious": lambda: cautious_rows(tests)}[part]()  # fmt: skip
    target = values_path(results_root, part)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{part}: wrote {len(rows)} rows to {target}", flush=True)
    print(f"{part}: wrote {write_table(results_root, tables_dir, part)}", flush=True)
    return target


def values_path(results_root: Path | str, part: str) -> Path:
    """``results/exploratory/post_hoc/<part>.csv``."""
    from medcompress.post_hoc_models import SUBDIR

    return Path(results_root) / "exploratory" / SUBDIR / f"{part}.csv"
