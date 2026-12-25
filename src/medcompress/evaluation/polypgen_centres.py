"""PolypGen by centre: the four metrics of the main table per group, exploratory (2026-12-25).

Not pre-registered: the note of 2026-12-25 under the amendment of 2026-12-18 on the centres
(pre-registration, section 10) fixed it after the 28 models were scored and before any value per
centre was computed. Descriptive only: no test, no p-value, no verdict. Nothing else reads its
files (``results/exploratory/polypgen_centres/``) but the two appendix tables
(``external_tables.centres_table``).

Computed on CPU from the saved per-image outcomes (``outcomes_external.npz``), as the evaluation
computes the whole set's rows: ``overall_accuracy`` from the plain answers; the balanced accuracy
and the small-finding recall from the saved answers at the operating point (no threshold is
fitted or read here); the lesion-mask effect from the audit's flips. Three checks run before
anything is written, and print names and counts only:

* the 28 models hold the same probes, labels, clusters and centres;
* no group holds more images of a label than the frozen set's committed counts (the scored set
  is the frozen one without the images with non-finite vision features);
* the whole set has the images each model's committed rows were scored on, and its four values
  equal those rows.

Intervals: 10,000 draws of the group's clusters, seed 0, the draws of
:func:`~medcompress.evaluation.statistics.bootstrap_interval` (each measure resamples the clusters
of its own rows, as there), with the rule for undefined draws of 2026-12-18.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from medcompress.config import ConfigError
from medcompress.data.polypgen import SENSITIVITY_CENTRE, UNKNOWN_CENTRE, known_centre
from medcompress.evaluation.report import (
    ACCURACY,
    BALANCED_ACCURACY,
    MAIN_METRICS,
    MASK_EFFECT,
    SMALL_RECALL,
)
from medcompress.evaluation.statistics import (
    DrawInterval,
    interval_fields,
    interval_from_draws,
    resample_indices,
)

CENTRES_DIR = Path("exploratory") / "polypgen_centres"
VALUES_FILE = "values.csv"
GROUPS_FILE = "groups.csv"
WITHOUT_C4 = "without_C4"
CENTRE_GROUPS: tuple[str, ...] = (*(f"C{i}" for i in range(1, 7)), UNKNOWN_CENTRE, WITHOUT_C4)
"""The note's groups; ``without_C4`` (for reference) also leaves out the unknown centres."""
SCORED_IMAGES = "eval_images_after_drop"
"""The committed count of a model's scored images; the seven centre groups add up to it."""
RECALL = "op_sensitivity:polyp"
"""Reported in place of the balanced accuracy where a group lacks a label (reading (b))."""
VALUE_COLUMNS: tuple[str, ...] = (
    "experiment", "budget", "seed", "group", "metric", "value", "ci_low", "ci_high",
    "draws", "undefined_draws", "status",
)  # fmt: skip
GROUP_COLUMNS: tuple[str, ...] = (
    "group", "images", "positives", "negatives", "small_positives", "clusters",
    "audited_positives", "subset_images_frozen", "images_frozen",
)  # fmt: skip
"""``audited_positives``: the scored positives of the image-reliance subset, which the lesion-mask
effect is computed on. ``subset_images_frozen``: the subset's images before the non-finite ones
are dropped (the outcomes name the subset's masked positives only)."""


def in_group(centres: np.ndarray, group: str) -> np.ndarray:
    """Which rows belong to ``group``; without C4 by the rule of the sensitivity analysis."""
    if group == WITHOUT_C4:
        return np.array([known_centre(c) and c != SENSITIVITY_CENTRE for c in centres], dtype=bool)
    return centres == group


class ClusterDraws:
    """The bootstrap draws of one set of rows, as counts of each cluster per draw.

    The draws are those of ``resample_indices(..., clusters=clusters)``: clusters in order of
    first appearance, drawn with the same generator. A ratio of sums over the drawn rows is then a
    ratio of two products, the same for every model on these rows.
    """

    def __init__(self, clusters: np.ndarray, n_resamples: int, seed: int) -> None:
        order = {c: i for i, c in enumerate(dict.fromkeys(clusters.tolist()))}
        self.codes = np.array([order[c] for c in clusters.tolist()], dtype=int)
        k = len(order)
        self.n_clusters = k
        self.counts = np.empty((n_resamples, k))
        for r, idx in enumerate(resample_indices(k, n_resamples, seed)):
            self.counts[r] = np.bincount(idx, minlength=k)

    def total(self, rows: np.ndarray) -> np.ndarray:
        """The sum of ``rows`` over the drawn rows, per draw (whole numbers: exact)."""
        return self.counts @ np.bincount(
            self.codes, weights=rows.astype(float), minlength=self.n_clusters
        )


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    out = np.full(np.shape(denominator), math.nan)
    return np.divide(numerator, denominator, out=out, where=np.asarray(denominator) > 0)


class GroupScorer:
    """One group's rows and draws, shared by every model."""

    def __init__(self, base: Mapping[str, np.ndarray], group: str | None, q1: float,
                 n_resamples: int, seed: int) -> None:  # fmt: skip
        every = np.ones(len(base["probe_truth"]), dtype=bool)
        self.rows = every if group is None else in_group(base["probe_centres"], group)
        self.audit = (
            np.ones(len(base["audit_centres"]), dtype=bool)
            if group is None
            else in_group(base["audit_centres"], group)
        )
        self.truth = base["probe_truth"][self.rows]
        # the masked positives, whose clusters the small-finding recall resamples
        self.masked = (
            self.truth
            & base["probe_has_mask"][self.rows]
            & np.isfinite(base["probe_area"][self.rows])
        )
        self.small = base["probe_area"][self.rows][self.masked] < q1
        clusters = base["probe_clusters"][self.rows]
        self.clusters = len(set(clusters.tolist()))
        self._draws = {
            name: ClusterDraws(c, n_resamples, seed) if len(c) and n_resamples else None
            for name, c in (("all", clusters), ("masked", clusters[self.masked]),
                            ("audit", base["audit_clusters"][self.audit]))
        }  # fmt: skip

    def counts(self) -> dict[str, int]:
        """The group's scored images, by label, and its clusters."""
        return {"images": len(self.truth), "positives": int(self.truth.sum()),
                "negatives": int((~self.truth).sum()), "small_positives": int(self.small.sum()),
                "clusters": self.clusters, "audited_positives": int(self.audit.sum())}  # fmt: skip

    def _measure(self, name: str, *parts: tuple[np.ndarray, np.ndarray]) -> list[Any]:
        """``[value, interval]`` of the sum of ``sign x hits / rows`` ratios given as parts."""
        draws = self._draws[name]
        value = [float(_ratio(np.array(float(h.sum())), np.array(float(n.sum()))))
                 for h, n in parts]  # fmt: skip
        if draws is None:
            return [value, None]
        return [value, [_ratio(draws.total(h), draws.total(n)) for h, n in parts]]

    def score(self, arrays: Mapping[str, np.ndarray], alpha: float) -> list[dict[str, Any]]:
        """The rows of one model on this group; a measure without its labels has no value."""
        yes = arrays["probe_yes"].astype(bool)[self.rows]
        at = arrays["probe_yes_op"].astype(bool)[self.rows]
        truth, every = self.truth, np.ones(len(self.truth), dtype=bool)
        lacking = [
            n for n, k in (("positives", truth.sum()), ("negatives", (~truth).sum())) if not k
        ]
        out = []

        def add(metric: str, value: float, draws: np.ndarray | None) -> None:
            interval = None if draws is None else interval_from_draws(draws, alpha)
            out.append(_row(metric, value, interval))

        (accuracy,), draws = self._measure("all", (yes == truth, every))
        add(ACCURACY, accuracy, draws and draws[0])
        (sensitivity, specificity), draws = self._measure(
            "all", (at & truth, truth), (~at & ~truth, ~truth)
        )
        if lacking:
            out.append(_absent(BALANCED_ACCURACY, f"no {' and no '.join(lacking)}"))
            if truth.any():
                add(RECALL, sensitivity, draws and draws[0])
        else:
            add(BALANCED_ACCURACY, (sensitivity + specificity) / 2,
                draws and (draws[0] + draws[1]) / 2)  # fmt: skip
        if self.small.any():
            (recall,), draws = self._measure("masked", (at[self.masked] & self.small, self.small))
            add(SMALL_RECALL, recall, draws and draws[0])
        else:
            out.append(_absent(SMALL_RECALL, "no small positives"))
        if self.audit.any():
            lesion, control = (arrays[f"audit_{k}_flip"].astype(bool)[self.audit]
                               for k in ("lesion", "random"))  # fmt: skip
            n = np.ones(len(lesion), dtype=bool)
            (a, b), draws = self._measure("audit", (lesion, n), (control, n))
            add(MASK_EFFECT, a - b, draws and draws[0] - draws[1])
        else:
            out.append(_absent(MASK_EFFECT, "no positives in the image-reliance subset"))
        return out


def _row(metric: str, value: float, interval: DrawInterval | None) -> dict[str, Any]:
    fields = interval_fields(value, interval)
    return {"metric": metric, "value": value, "ci_low": fields.get("ci_low"),
            "ci_high": fields.get("ci_high"),
            "draws": None if interval is None else interval.draws,
            "undefined_draws": None if interval is None else interval.undefined,
            "status": "" if interval is None else interval.status}  # fmt: skip


def _absent(metric: str, why: str) -> dict[str, Any]:
    return {"metric": metric, "value": None, "status": f"not estimable: {why}"}


SHARED = ("probe_truth", "probe_area", "probe_has_mask", "probe_clusters", "probe_centres",
          "audit_clusters", "audit_centres")  # fmt: skip
"""What every model's file must hold alike, besides the probes themselves."""


def aligned(arrays: Mapping[str, np.ndarray], base: Mapping[str, np.ndarray] | None,
            what: str) -> dict[str, np.ndarray]:  # fmt: skip
    """``arrays`` in the order of ``base`` (the first model's); a model with other probes,
    labels, clusters or centres stops the step."""
    from medcompress.evaluation.compare_stage import _keys, _order

    out = {}
    for prefix in ("probe", "audit"):
        names = [k for k in arrays if k.startswith(f"{prefix}_")]
        missing = [k for k in (f"{prefix}_sample_ids", f"{prefix}_centres", f"{prefix}_clusters")
                   if k not in names]  # fmt: skip
        if missing:
            raise ConfigError(f"{what}: the external outcomes lack {', '.join(missing)}")
        keys = _keys(arrays[f"{prefix}_sample_ids"], arrays[f"{prefix}_findings"])
        try:
            order = _order(keys, keys if base is None else base[f"{prefix}_keys"], what)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        out |= {k: arrays[k][order] for k in names}
        out[f"{prefix}_keys"] = keys[order]
    out["probe_truth"] = out["probe_truth"].astype(bool)
    out["probe_has_mask"] = out["probe_has_mask"].astype(bool)
    for name in SHARED if base is not None else ():
        same = (np.array_equal(out[name], base[name], equal_nan=True) if name == "probe_area"
                else np.array_equal(out[name], base[name]))  # fmt: skip
        if not same:
            raise ConfigError(f"{what}: {name} differs from the first model's")
    return out


def frozen_counts(results_root: Path) -> dict[str, float]:
    """The frozen set's committed counts (``results/data/polypgen_external.csv``)."""
    path = Path(results_root) / "data" / "polypgen_external.csv"
    if not path.is_file():
        raise ConfigError(f"no committed counts of the frozen set at {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return {r["metric"]: float(r["value"]) for r in csv.DictReader(handle)}


def group_row(group: str, scored: Mapping[str, int], frozen: Mapping[str, float]) -> dict[str, Any]:
    """One line of ``groups.csv``; more images than the frozen set has stops the step."""

    def committed(name: str) -> int:
        key = f"polypgen_external:{name}:{group}"
        if key not in frozen:
            raise ConfigError(f"the committed counts have no {key}")
        return int(frozen[key])

    names = {"audited_positives": "reliance_subset_positives"}
    for name, count in scored.items():
        if count > committed(names.get(name, name)):
            raise ConfigError(f"group {group}: more {name} scored than in the frozen set")
    return {"group": group, **scored, "subset_images_frozen": committed("reliance_subset_images"),
            "images_frozen": committed("images")}  # fmt: skip


def committed_values(path: Path) -> dict[str, float]:
    """``metric -> value`` of one committed rows file."""
    if not path.is_file():
        raise ConfigError(f"no committed results at {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return {r["metric"]: float(r["value"]) for r in csv.DictReader(handle) if r["value"]}


def run_centres(
    config: Mapping[str, Any],
    *,
    n_resamples: int | None = None,
    models: Sequence[Any] | None = None,
) -> list[Path]:
    """Stage entry point for ``scripts/polypgen_centres.py``: write ``values.csv`` and
    ``groups.csv`` under ``<results_root>/exploratory/polypgen_centres/``."""
    from medcompress.evaluation.compare_stage import (
        EXTERNAL_OUTCOMES_FILE,
        _settings,
        read_outcomes,
        require_external_arms,
    )
    from medcompress.evaluation.runner import OUTCOMES_TOLERANCE
    from medcompress.external_models import EXTERNAL_MODELS

    output_root, results_root = (Path(config["paths"][k]) for k in ("output_root", "results_root"))
    settings = _settings(config, external=True)
    draws = int(n_resamples or settings.n_resamples)
    q1 = float(settings.thresholds[0])
    if models is None:
        require_external_arms(output_root)
        models = EXTERNAL_MODELS
    runs = [m.run.context for m in models]
    paths = [r.run_dir(output_root) / EXTERNAL_OUTCOMES_FILE for r in runs]
    absent = [r.run_dir("").as_posix() for r, p in zip(runs, paths, strict=True) if not p.is_file()]
    if absent:  # E0 and E9 among them: the comparisons do not need every scored model
        from medcompress.inputs import InputNotFound

        raise InputNotFound(f"no external outcomes of {', '.join(absent)}; nothing was computed")
    frozen = frozen_counts(results_root)
    loaded: list[dict[str, np.ndarray]] = []
    for run, path in zip(runs, paths, strict=True):
        what = run.run_dir("").as_posix()
        loaded.append(aligned(read_outcomes(path), loaded[0] if loaded else None, what))
    base = loaded[0]
    strangers = sorted(set(base["probe_centres"].tolist()) - set(CENTRE_GROUPS))
    if strangers:
        raise ConfigError(f"centres outside C1 to C6 and {UNKNOWN_CENTRE}: {strangers}")

    whole = GroupScorer(base, None, q1, 0, 0)  # the whole set against each model's committed rows
    gaps = []
    for run, arrays in zip(runs, loaded, strict=True):
        committed = committed_values(run.run_dir(results_root) / "metrics_external.csv")
        if committed.get(SCORED_IMAGES) != len(arrays["probe_truth"]):
            raise ConfigError(
                f"{run.run_dir('').as_posix()}: not the images its committed rows were scored on"
            )
        for row in whole.score(arrays, settings.alpha):
            if row["metric"] in MAIN_METRICS:
                if row["value"] is None or row["metric"] not in committed:
                    raise ConfigError(
                        f"{run.run_dir('').as_posix()}: no {row['metric']} to compare"
                    )
                gaps.append(abs(row["value"] - committed[row["metric"]]))
        if not max(gaps) <= OUTCOMES_TOLERANCE:
            raise ConfigError(f"{run.run_dir('').as_posix()}: the saved outcomes do not give the "
                              "committed rows of the whole set")  # fmt: skip
    print(f"whole set: {len(gaps)} values of {len(runs)} models compared with the committed rows, "
          f"largest difference {max(gaps):.3g}")  # fmt: skip

    values, groups = [], []
    for group in CENTRE_GROUPS:
        scorer = GroupScorer(base, group, q1, draws, 0)
        groups.append(group_row(group, scorer.counts(), frozen))
        for run, arrays in zip(runs, loaded, strict=True):
            identity = {"experiment": run.experiment_tag, "budget": run.budget or "",
                        "seed": run.seed, "group": group}  # fmt: skip
            values += [identity | row for row in scorer.score(arrays, settings.alpha)]
    target = results_root / CENTRES_DIR
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for name, columns, rows in ((VALUES_FILE, VALUE_COLUMNS, values),
                                (GROUPS_FILE, GROUP_COLUMNS, groups)):  # fmt: skip
        with (target / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        written.append(target / name)
        print(f"wrote {len(rows)} rows to {target / name}")
    return written
