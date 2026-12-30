"""The post hoc analyses A, B and C (amendment of 2026-12-27) on synthetic outcomes: the measures
are the evaluation's own, the draws the registered ones, and no frozen output can see the files."""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_fbr_followup_intervals import _arrays, _config, _labels

from medcompress.config import ConfigError, RunContext
from medcompress.evaluation import compare_stage as cs
from medcompress.evaluation import fbr_followup_intervals as fi
from medcompress.evaluation import post_hoc_analysis as pa
from medcompress.evaluation import post_hoc_refit as pr
from medcompress.evaluation import post_hoc_tables as pt
from medcompress.evaluation.aggregate import iter_result_files
from medcompress.evaluation.clinical import auroc
from medcompress.evaluation.exploratory import parse_run
from medcompress.evaluation.polypgen_centres import committed_values
from medcompress.evaluation.probe_suites import (
    ProbeOutcomes,
    clinical_metrics,
    fit_thresholds,
    operating_point_metrics,
)
from medcompress.evaluation.runner import EXTERNAL_SPLIT
from medcompress.evaluation.statistics import interval_from_draws
from medcompress.inputs import InputNotFound

REPO = Path(__file__).resolve().parents[1]
DRAWS = 120
THRESHOLDS = {"polyp": 0.2, "oesophagitis": -0.1, "ulcerative_colitis": 0.4}


def _external(labels: dict) -> dict:
    """The polyp probes alone, frames of one sequence in one cluster."""
    keep = labels["names"] == "polyp"
    return {k: v[keep] for k, v in labels.items()}


def _model(labels: dict, seed: int, split: str) -> dict:
    arrays = _arrays(labels, 0.62 + 0.03 * (seed % 9), seed)
    if split == EXTERNAL_SPLIT:
        cluster = {s: f"c{i // 4}" for i, s in enumerate(dict.fromkeys(labels["ids"]))}
        for part in ("probe", "audit"):
            arrays[f"{part}_clusters"] = np.array(
                [cluster[s] for s in arrays[f"{part}_sample_ids"]]
            )
    return arrays


def _committed(arrays: dict, settings) -> list[tuple[str, float]]:  # noqa: ANN001
    out = ProbeOutcomes(
        sample_ids=tuple(arrays["probe_sample_ids"]), findings=tuple(arrays["probe_findings"]),
        truth=arrays["probe_truth"], yes=arrays["probe_yes"], margin=arrays["probe_margin"],
        area=arrays["probe_area"], has_mask=arrays["probe_has_mask"],
    )  # fmt: skip
    findings = list(settings.findings)
    fitted = {f: THRESHOLDS[f] for f in findings}
    rows = [*operating_point_metrics(out, findings, fitted, size_thresholds=settings.thresholds,
                                     mask_findings=["polyp"], n_resamples=5),
            *clinical_metrics(out, findings, n_resamples=5)]  # fmt: skip
    effect = float(arrays["audit_lesion_flip"].mean() - arrays["audit_random_flip"].mean())
    return [*((m.name, m.value) for m in rows), ("lesion_mask_effect", effect)]


def _write_rows(path: Path, rows: list[tuple[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "budget", "seed", "metric", "value", "ci_low", "ci_high"])
        writer.writerows(["X", "", 0, m, repr(float(v)), "", ""] for m, v in rows
                         if np.isfinite(v))  # fmt: skip


def _tree(root: Path, part: str) -> tuple[dict, Path]:
    """Every model of ``part``: its outcomes in a dataset of its own, and its committed rows."""
    config = _config(root)
    results, inputs = root / "results", root / "inputs"
    config["paths"]["results_root"] = str(results)
    make, splits = pa.PART_INPUTS[part]
    for i, source in enumerate(make()):
        for split in splits:
            settings = cs._settings(config, external=split == EXTERNAL_SPLIT)
            labels = _external(_labels()) if split == EXTERNAL_SPLIT else _labels()
            arrays = _model(labels, i, split)
            path = inputs / f"d{i}" / "handoff" / "b" / "output_root" / source.relative(split)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **arrays)
            _write_rows(source.rows(results, split), _committed(arrays, settings))
        _write_rows(source.run.run_dir(results) / "efficiency.csv", [("peak_memory_bytes", 5e9)])
    return config, inputs


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ------------------------------------------------------------------ the measures


def _expanded(weights: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(weights)), weights.astype(int))


def test_the_weighted_measures_are_the_evaluations_on_the_drawn_rows() -> None:
    """Each draw equals the unweighted functions on the drawn rows, ties included."""
    rng = np.random.default_rng(0)
    n = 80
    margin = np.round(rng.normal(size=n), 1)  # ties
    truth = rng.random(n) < 0.5
    small = truth & (rng.random(n) < 0.4)
    right = ~truth & (rng.random(n) < 0.8)
    weights = rng.multinomial(n, [1 / n] * n, size=40).astype(float)
    found = pa.weighted_auroc(weights, margin, small, ~truth)
    recall, specificity = pa.matched_recall(weights, margin, ~truth, small, right)
    for w, area, hit, spec in zip(weights, found, recall, specificity, strict=True):
        rows = _expanded(w)
        keep = rows[small[rows] | ~truth[rows]]
        assert area == pytest.approx(auroc(small[keep], margin[keep]))
        negatives = np.sort(margin[rows[~truth[rows]]])
        target = right[rows[~truth[rows]]].mean()
        # the lowest of the model's own negative margins that reaches the target
        limit = next(m for m in negatives if (negatives <= m).mean() >= target - 1e-12)
        assert spec == pytest.approx((negatives <= limit).mean()) and spec >= target - 1e-12
        assert hit == pytest.approx((margin[rows[small[rows]]] > limit).mean())


def test_the_moved_threshold_follows_the_rule_of_the_validation_thresholds() -> None:
    """At a target of 95% it is ``fit_thresholds``' own threshold."""
    rng = np.random.default_rng(1)
    n = 200
    truth, margin = np.arange(n) >= 100, rng.normal(size=n)
    right = np.zeros(n, dtype=bool)
    right[:95] = True  # 95 of the 100 negatives
    out = ProbeOutcomes(tuple(map(str, range(n))), ("polyp",) * n, truth, margin > 0, margin,
                        np.full(n, np.nan), np.zeros(n, dtype=bool))  # fmt: skip
    limit = fit_thresholds(out, ["polyp"])
    limit = limit["polyp"] if isinstance(limit, dict) else limit[0]["polyp"]
    recall, _ = pa.matched_recall(np.ones((1, n)), margin, ~truth, truth, right)
    assert recall[0] == pytest.approx((margin[truth] > limit).mean())


def test_a_draw_without_a_label_is_undefined() -> None:
    margin, neg = np.array([0.0, 1.0]), np.array([True, False])
    weights = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert np.isnan(pa.weighted_auroc(weights, margin, ~neg, neg)).all()
    recall, spec = pa.matched_recall(weights, margin, neg, ~neg, neg)
    assert np.isnan(recall).all() and spec[0] == 1.0 and math.isnan(spec[1])


def test_the_draws_are_the_registered_comparisons(tmp_path: Path) -> None:
    """The follow-up's paired scorer, whose draws equal RC-C1's, on the same two models."""
    config = _config(tmp_path)
    settings = cs._settings(config)
    a, b = (_model(_labels(), s, "test") for s in (1, 2))
    files = {}
    for name, arrays in (("a", a), ("b", b)):
        files[name] = tmp_path / f"{name}.npz"
        np.savez_compressed(files[name], **arrays)
    test = pa.Test("test", files, settings)
    test.score(pa.RECIPE_METRICS, DRAWS)
    theirs = fi.score_split({"a": a, "b": b}, settings, n_resamples=DRAWS, seed=0)
    column = {m: i for i, m in enumerate(fi.PAIRED_METRICS)}
    for metric in (m for m in pa.RECIPE_METRICS if m in column):
        assert np.allclose(test.draws["a"][metric], theirs.draws["a"][:, column[metric]],
                           equal_nan=True), metric  # fmt: skip


# ------------------------------------------------------------------ the parts


def test_part_a_gives_its_fifteen_differences_and_the_table(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    config, inputs = _tree(tmp_path, "recipe")
    path = pa.run_part(config, part="recipe", outcomes=[inputs], tables_dir=tmp_path / "t",
                       n_resamples=DRAWS)  # fmt: skip
    rows = _read(path)
    pairs = {(r["model"], r["reference"]) for r in rows if r["kind"] == "difference"}
    assert len(pairs) == 15 and ("E2 recipe", "E2") in pairs
    assert ("E7@B2 recipe", "E7@B2") in pairs and ("E7@B2 recipe", "E2 recipe") in pairs
    assert {r["metric"] for r in rows} == set(pa.RECIPE_METRICS)
    values = {(r["model"], r["metric"]): float(r["value"]) for r in rows if r["kind"] == "value"}
    for r in rows:
        if r["kind"] == "difference":
            m = r["metric"]
            expected = values[r["model"], m] - values[r["reference"], m]
            assert float(r["value"]) == pytest.approx(expected)
            assert float(r["ci_low"]) <= float(r["value"]) <= float(r["ci_high"])
            assert int(r["draws"]) == DRAWS
    said = capsys.readouterr().out
    assert "16 of 16 models equal their committed rows" in said and "0." not in said
    text = (tmp_path / "t" / "post_hoc_recipe.tex").read_text(encoding="utf-8")
    assert "evaluation's own template" in text and "polyps only" in text
    assert text.count("E2, its values & ") == 1
    assert text.count(" recipe - ") == 15 and "Post hoc and exploratory" in text


def test_part_b_compares_the_means_of_three_seeds(tmp_path: Path) -> None:
    config, inputs = _tree(tmp_path, "seeds")
    rows = _read(pa.run_part(config, part="seeds", outcomes=[inputs], tables_dir=tmp_path / "t",
                             n_resamples=DRAWS))  # fmt: skip
    look = {(r["test"], r["kind"], r["model"], r["metric"], r["seed"]): r for r in rows}

    def value(kind: str, seed: str = "") -> float:
        return float(look["test", kind, "E3:w8", pa.SMALL_RECALL, seed]["value"])

    seeds = [value("seed", str(s)) for s in (0, 1, 2)]
    assert value("mean") == pytest.approx(np.mean(seeds))
    assert value("sd") == pytest.approx(np.std(seeds, ddof=1))
    differences = [r for r in rows if r["kind"] == "difference"]
    assert {(r["model"], r["reference"]) for r in differences} == set(pa.SEED_PAIRS)
    assert len(differences) == 2 * 2 * 3  # pairs, measures, tests
    for r in differences:
        mean = {arm: float(look[r["test"], "mean", arm, r["metric"], ""]["value"])
                for arm in (r["model"], r["reference"])}  # fmt: skip
        assert float(r["value"]) == pytest.approx(mean[r["model"]] - mean[r["reference"]])
    text = (tmp_path / "t" / "post_hoc_seeds.tex").read_text(encoding="utf-8")
    assert "memory differs" in text and "exception to a written rule" in text


def test_part_c_measures_every_seed0_model_and_states_the_counts(tmp_path: Path) -> None:
    config, inputs = _tree(tmp_path, "cautious")
    rows = _read(pa.run_part(config, part="cautious", outcomes=[inputs],
                             tables_dir=tmp_path / "t", n_resamples=DRAWS))  # fmt: skip
    differences = [r for r in rows if r["kind"] == "difference"]
    assert len(differences) == 21 * 3 * 2 and {r["reference"] for r in differences} == {"E2"}
    look = {(r["test"], r["model"], r["metric"]): r for r in rows if r["kind"] != "difference"}
    for test in ("test", EXTERNAL_SPLIT):
        target = float(look[test, "E2", pa.SPECIFICITY]["value"])
        for model in {r["model"] for r in differences}:
            assert float(look[test, model, pa.MATCHED_SPECIFICITY]["value"]) >= target - 1e-12
    text = (tmp_path / "t" / "post_hoc_cautious.tex").read_text(encoding="utf-8")
    small = int(float(look["test", "", "small_polyps"]["value"]))
    assert text.count("E2, its values & ") == 2  # one per test
    assert text.count(f"(registered: {float(look['test', 'E2', pa.SMALL_RECALL]['value']):.3f})")
    assert "never an operating point" in text and f"filtered: {small} small polyps" in text


def test_missing_differing_and_wrong_outcomes_stop_before_anything_is_written(
    tmp_path: Path,
) -> None:
    config, inputs = _tree(tmp_path, "recipe")
    kwargs = {"part": "recipe", "outcomes": [inputs], "tables_dir": tmp_path / "t",
              "n_resamples": 5}  # fmt: skip
    target = pa.values_path(tmp_path / "results", "recipe")
    source = pa.recipe_sources()[3]
    path = next(inputs.rglob(f"*/{source.relative(EXTERNAL_SPLIT)}"))
    good = path.read_bytes()
    copy = inputs / "copy" / source.relative(EXTERNAL_SPLIT)
    copy.parent.mkdir(parents=True)
    copy.write_bytes(good)
    assert len(pa.find_outcomes("recipe", [inputs])) == 16  # an identical copy is fine
    arrays = dict(np.load(path))
    np.savez_compressed(copy, **(arrays | {"probe_yes_op": ~arrays["probe_yes_op"]}))
    with pytest.raises(ConfigError, match="differ"):
        pa.run_part(config, **kwargs)
    path.write_bytes(copy.read_bytes())
    with pytest.raises(ConfigError):  # not the committed rows
        pa.run_part(config, **kwargs)
    path.unlink()
    copy.unlink()
    with pytest.raises(InputNotFound, match="1 of 16"):
        pa.run_part(config, **kwargs)
    assert not target.exists()


def test_a_registered_model_is_never_taken_from_the_post_hoc_folder(tmp_path: Path) -> None:
    """Every wanted path is distinct, and no path is the end of another."""
    for part, (make, splits) in pa.PART_INPUTS.items():
        paths = [Path(s.relative(t)).parts for s in make() for t in splits]
        assert len(set(paths)) == len(paths), part
        for a in paths:
            assert not [b for b in paths if a != b and b[-len(a) :] == a]


def test_every_registered_row_the_check_reads_is_committed() -> None:
    results = REPO / "results"
    for part, (make, splits) in pa.PART_INPUTS.items():
        metrics = {"recipe": pa.RECIPE_METRICS, "seeds": pa.SEED_METRICS,
                   "cautious": (pa.SMALL_RECALL, pa.SPECIFICITY),
                   "refit": pr.MEASURES}[part]  # fmt: skip
        for source in make():
            if source.post_hoc is None:
                for split in splits:
                    found = committed_values(source.rows(results, split))
                    assert not [m for m in metrics if m not in found], (part, source.name, split)
    for experiment, variant, budget in pa.THREE_SEEDS:
        run = RunContext(experiment, seed=0, budget=budget, variant=variant)
        assert "peak_memory_bytes" in committed_values(run.run_dir(results) / "efficiency.csv")


def test_a_value_without_enough_draws_has_no_interval() -> None:
    draws = np.r_[np.zeros(50), np.full(50, np.nan)]
    assert not interval_from_draws(draws, 0.05).estimable
    row = {"value": "0.1", "ci_low": "", "ci_high": ""}
    assert "not estimable" in pt._cell(row) and pt._cell(row | {"value": ""}) == "not estimable"


# ------------------------------------------------------------------ nothing frozen reads them


def test_no_frozen_output_changes_when_the_new_files_exist(tmp_path: Path) -> None:
    """Stage 08 (summaries, tables, macros, verdicts) on a copy of the committed results, with and
    without the post hoc files: every file it writes is the same, byte for byte."""
    from medcompress.evaluation.post_hoc import rows_file
    from medcompress.evaluation.statistics import aggregate_results
    from medcompress.post_hoc_models import POST_HOC_MODELS

    results = tmp_path / "results"
    shutil.copytree(REPO / "results", results, ignore=shutil.ignore_patterns("post_hoc"))
    before = [f.relative for f in iter_result_files(results)]

    def outputs(name: str) -> dict[str, bytes]:
        out = tmp_path / name
        aggregate_results(results, out / "summary", tables_dir=out / "tables",
                          figures_dir=out / "figures", verdicts_path=out / "VERDICTS.md",
                          headline="macro_balanced_accuracy")  # fmt: skip
        return {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*"))
                if p.is_file() and p.parent.name != "figures"}  # fmt: skip

    first = outputs("a")
    for model in POST_HOC_MODELS:
        for split in ("val", "test", "test_unfiltered", EXTERNAL_SPLIT):
            _write_rows(rows_file(results, model, split), [(pa.SMALL_RECALL, 0.999)])
        folder = rows_file(results, model, "val").parent
        _write_rows(folder / "quantization.csv", [("quantized_matrices", 1.0)])
        (folder / "post_hoc_val_intervals.json").write_text(json.dumps({"x": 1}))
    for part in pa.PARTS:
        pa.values_path(results, part).write_text("test,kind\ntest,value\n")
    assert [f.relative for f in iter_result_files(results)] == before
    second = outputs("b")
    assert first.keys() == second.keys() and "VERDICTS.md" in first and len(first) > 20
    assert [k for k in first if first[k] != second[k]] == []


def test_the_comparisons_do_not_see_the_new_outcomes(tmp_path: Path) -> None:
    """Stage 09 finds a run by its own folder: the outcomes of E3 seeds 1 and 2 under
    ``post_hoc/`` add no seed to E3."""
    outcomes = tmp_path / "outputs"
    frozen = RunContext("E3", seed=0, variant="w8")
    arrays = _model(_labels(), 1, "test")
    paths = [frozen.run_dir(outcomes) / "outcomes_test.npz"]
    paths += [outcomes / s.relative("test") for s in pa.seed_sources() if s.post_hoc is not None]
    assert len(paths) == 5
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
    # nor do the exploratory analyses, which look for runs by path
    assert [parse_run(p, ["E3"]) is None for p in paths] == [False, True, True, True, True]
    arm = cs.Arm("E3:w8")
    found, _ = cs.load_arms(outcomes, [arm], None, "outcomes_test.npz")
    assert found[arm].seeds == (0,)
    paths[0].unlink()
    assert not cs.load_arms(outcomes, [arm], None, "outcomes_test.npz")[0]
