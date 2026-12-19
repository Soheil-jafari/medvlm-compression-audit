"""The paired intervals of the FBR follow-up's analysis (card RC-FU1, section 5) on synthetic
per-probe outcomes; no committed test file is read.

Each side's committed rows are made by the evaluation's own metric functions, so the point check
passes only if the paired bootstrap recomputes every metric by the evaluation's definitions. The
draws equal RC-C1's on the same pair; a side without outcomes leaves its pairs "not computed";
sides that cannot be paired, or that do not reproduce their rows, stop the step; a difference
undefined in more than 1% of the draws is "not estimable"; the script prints no value.
"""

from __future__ import annotations

import csv
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from eval_fixtures import eval_config

from medcompress.config import RunContext
from medcompress.evaluation import compare_stage as cs
from medcompress.evaluation import fbr_followup_analysis as fa
from medcompress.evaluation import fbr_followup_intervals as fi
from medcompress.evaluation.comparisons import compare_arms
from medcompress.evaluation.probe_suites import (
    ProbeOutcomes,
    calibration_metrics,
    clinical_metrics,
    operating_point_answers,
    operating_point_metrics,
)
from medcompress.evaluation.statistics import interval_from_draws

REPO = Path(__file__).resolve().parents[1]
FINDINGS = ["polyp", "oesophagitis", "ulcerative_colitis"]
N_IMAGES = 120
DRAWS = 300
THRESHOLDS = {"polyp": 0.2, "oesophagitis": -0.1, "ulcerative_colitis": 0.4}


def _config(root: Path) -> dict:
    domain = {
        "findings": FINDINGS,
        "prevalence_groups": {"common": ["polyp"], "medium": [],
                              "rare": ["oesophagitis", "ulcerative_colitis"]},
    }  # fmt: skip
    config = eval_config(root, domain=domain, bootstrap_resamples=DRAWS, calibration_bins=5)
    (root / "weights.yaml").write_text(
        yaml.safe_dump({"preregistration": {"frozen_on": "2026-10-20"}})
    )
    return config


def _labels(uc_positives: int | None = None) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    ids = np.repeat([f"s{i:03d}" for i in range(N_IMAGES)], len(FINDINGS))
    names = np.tile(FINDINGS, N_IMAGES)
    rate = np.select([names == "polyp", names == "oesophagitis"], [0.5, 0.3], 0.3)
    truth = rng.random(len(ids)) < rate
    if uc_positives is not None:  # a rare finding with very few positive images
        uc = np.flatnonzero(names == "ulcerative_colitis")
        truth[uc] = False
        truth[uc[:uc_positives]] = True
    masked = truth & (names == "polyp")
    area = np.where(masked, rng.uniform(0.001, 0.03, len(ids)), np.nan)
    return {"ids": ids, "names": names, "truth": truth, "masked": masked, "area": area}


def _arrays(labels: dict[str, np.ndarray], quality: float, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    truth = labels["truth"]
    yes = np.where(rng.random(len(truth)) < quality, truth, ~truth)
    margin = np.where(yes, 1.0, -1.0) * rng.uniform(0.05, 3.0, len(truth))
    audited = np.flatnonzero(labels["masked"])
    out = _outcomes_of(labels, yes, margin)
    return {
        "probe_sample_ids": labels["ids"],
        "probe_findings": labels["names"],
        "probe_truth": truth,
        "probe_yes": yes,
        "probe_yes_op": operating_point_answers(out, THRESHOLDS),
        "probe_margin": margin,
        "probe_area": labels["area"],
        "probe_has_mask": labels["masked"],
        "audit_sample_ids": labels["ids"][audited],
        "audit_findings": labels["names"][audited],
        "audit_original_yes": yes[audited],
        "audit_lesion_flip": rng.random(len(audited)) < 0.4,
        "audit_random_flip": rng.random(len(audited)) < 0.1,
    }


def _outcomes_of(labels: dict[str, np.ndarray], yes: np.ndarray, margin: np.ndarray):
    return ProbeOutcomes(
        sample_ids=tuple(labels["ids"]), findings=tuple(labels["names"]),
        truth=labels["truth"], yes=yes, margin=margin, area=labels["area"],
        has_mask=labels["masked"],
    )  # fmt: skip


def _rows(arrays: dict[str, np.ndarray], settings) -> list[tuple[str, float]]:  # noqa: ANN001
    """The rows the evaluation would write, by its own metric functions."""
    out = ProbeOutcomes(
        sample_ids=tuple(arrays["probe_sample_ids"]), findings=tuple(arrays["probe_findings"]),
        truth=arrays["probe_truth"], yes=arrays["probe_yes"], margin=arrays["probe_margin"],
        area=arrays["probe_area"], has_mask=arrays["probe_has_mask"],
    )  # fmt: skip
    metrics = [
        *operating_point_metrics(out, FINDINGS, THRESHOLDS, size_thresholds=settings.thresholds,
                                 mask_findings=["polyp"], n_resamples=10),
        *clinical_metrics(out, FINDINGS, n_resamples=10),
        *calibration_metrics(out, n_bins=5),
    ]  # fmt: skip
    rows = [(m.name, m.value) for m in metrics]
    effect = float(arrays["audit_lesion_flip"].mean() - arrays["audit_random_flip"].mean())
    return [*rows, ("lesion_mask_effect", effect)]


def _sides(results: Path) -> list[fa.Side]:
    sides = [fa.recipe(results, arm.label) for arm in fa.ARMS]
    sides += [fa.registered(results, arm.run) for arm in fa.ARMS]
    return [*sides, fa.recipe(results, "E2"), fa.registered(results, fa.REGISTERED_E2)]


def _run_of(side: fa.Side) -> RunContext:
    if side.key == "E2 seed0":
        return fa.REGISTERED_E2
    return next(arm.run for arm in fa.ARMS
                if fi.registered_label(arm.run.experiment_id, arm.run.variant,
                                       arm.run.budget) == side.key)  # fmt: skip


def _outcome_path(inputs: Path, side: fa.Side, split: str) -> Path:
    if side.kind == "recipe":
        bundle = "model" if split == "val" else "tests"
        folder = f"FBRF_{side.key}_seed0_{bundle}"
        return (inputs / f"fbrf-{side.key.lower()}" / "handoff" / folder / "output_root"
                / fi.SUBDIR / side.key / fi.OUTCOMES_FILES[split])  # fmt: skip
    name = {"val": "outcomes.npz", "test": "outcomes_test.npz",
            "test_unfiltered": "outcomes_test_unfiltered.npz"}[split]  # fmt: skip
    prefix = Path("rescored") if split == "val" else Path("handoff")
    return inputs / "registered" / prefix / _run_of(side).run_dir(Path(".")) / name


def _tree(root: Path, uc_positives: int | None = None) -> tuple[dict, Path, Path]:
    """Committed rows (``results/``) and the attached outcomes (``inputs/``) of every side."""
    config = _config(root)
    settings = cs._settings(config)
    labels = _labels(uc_positives)
    results, inputs = root / "results", root / "inputs"
    for k, side in enumerate(_sides(results)):
        for s, split in enumerate(fa.SPLITS):
            arrays = _arrays(labels, 0.6 + 0.02 * k, seed=100 * k + s)
            path = _outcome_path(inputs, side, split)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **arrays)
            rows_file = side.path_of[split]
            rows_file.parent.mkdir(parents=True, exist_ok=True)
            with rows_file.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["experiment", "budget", "seed", "metric", "value", "ci_low",
                                 "ci_high"])  # fmt: skip
                for name, value in _rows(arrays, settings):
                    if np.isfinite(value):
                        writer.writerow([side.name, "", 0, name, repr(float(value)), "", ""])
    return config, results, inputs


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_every_difference_gets_a_paired_interval_with_its_draws(tmp_path: Path) -> None:
    config, results, inputs = _tree(tmp_path)
    found = fa.run(results, tmp_path / "out", outcomes=[inputs], config=config)
    assert found["not_computed"] == 0 and found["inputs_missing"] == 0
    assert found["not_available"] == 0  # every metric of every side was point-checked
    rows = _read(tmp_path / "out" / fa.COMPARISONS_FILE)
    assert list(rows[0]) == list(fa.COLUMNS)
    paired = [r for r in rows if r["kind"] != "denominator"]
    assert len(paired) == 22 * 3 * len(fi.PAIRED_METRICS)
    for row in paired:
        assert row["draws"] == str(DRAWS) and 0 <= int(row["undefined_draws"]) <= DRAWS
        if row["diff_interval"] == "reported":
            assert float(row["diff_ci_low"]) <= float(row["diff_ci_high"])
            assert 100 * int(row["undefined_draws"]) <= DRAWS
        else:
            assert row["diff_interval"].startswith("not estimable: ")
            assert row["diff_ci_low"] == row["diff_ci_high"] == ""
        assert row["note"] == (fa.VALIDATION_NOTE if row["split"] == "val" else "")
    reported = {r["metric"] for r in paired if r["diff_interval"] == "reported"}
    assert reported == set(fi.PAIRED_METRICS)  # enough images: every metric has its interval
    for row in paired:  # reduced draws: the two macro means only (reading (c), 2026-12-19)
        if row["metric"] in fi.MACRO_METRICS:
            counts = dict(part.split("=") for part in row["reduced_draws"].split(";"))
            assert set(counts) == set(FINDINGS)
            assert all(0 <= int(v) <= DRAWS for v in counts.values())
        else:
            assert row["reduced_draws"] == ""
    for row in rows:
        if row["kind"] == "denominator":
            assert row["diff_interval"] == "" and row["draws"] == "" and row["difference"] == ""
    notes = (tmp_path / "out" / fa.NOTES_FILE).read_text(encoding="utf-8")
    assert f"draws: {DRAWS} (evaluation.bootstrap_resamples)" in notes
    assert "seed: 0 (compare_stage.BOOTSTRAP_SEED)" in notes
    assert "## Intervals not computed (0 of" in notes
    assert "No multiplicity correction" in notes and "descriptive" in notes


@pytest.mark.parametrize("uc_positives", [None, 1])
def test_the_draws_are_rc_c1s_on_the_same_pair(tmp_path: Path, uc_positives: int | None) -> None:
    """The same images drawn, the same seed and count: the per-draw differences of the
    headline at the operating point, the small-finding recall and the ECE equal those of
    ``compare_stage``'s paired comparison of the same two arms, also when a rare finding has a
    single positive image (draws where the macro mean leaves a finding out, reading (c))."""
    config = _config(tmp_path)
    settings = cs._settings(config)
    labels = _labels(uc_positives)
    a, b = _arrays(labels, 0.85, seed=1), _arrays(labels, 0.65, seed=2)
    ours = fi.score_split({"a": a, "b": b}, settings, n_resamples=DRAWS, seed=cs.BOOTSTRAP_SEED)
    table = cs.build_table(a, settings.findings, settings.thresholds, settings.mask_findings,
                           settings.groups)  # fmt: skip
    arms = [cs.arm_outcomes(cs.Arm(n), [0], [x], table) for n, x in (("E7", a), ("E6", b))]
    scorer = cs.Scorer(table, "macro_balanced_accuracy", int(settings.n_bins))
    observed, draws = cs.metric_table(scorer, arms, n_resamples=DRAWS)
    column = {m: i for i, m in enumerate(fi.PAIRED_METRICS)}
    pairs = (("op_macro_balanced_accuracy", cs.HEAD), ("op_small_finding_recall", cs.SMALL_COL),
             ("ece", cs.ECE_COL))  # fmt: skip
    for metric, col in pairs:
        mine = ours.draws["a"][:, column[metric]] - ours.draws["b"][:, column[metric]]
        theirs = draws[:, 0, col] - draws[:, 1, col]
        assert np.allclose(mine, theirs, equal_nan=True), metric
        assert ours.point["a"][column[metric]] == pytest.approx(observed[0, col])
    # the lesion-mask effect: the audit in a bootstrap of its own, as RC-C1's (card section 5,
    # 2026-12-19): the same difference and the same interval as compare_stage's audit comparison
    for name, arm in (("a", arms[0]), ("b", arms[1])):
        point = ours.point[name][column["lesion_mask_effect"]]
        assert point == pytest.approx(float(np.mean(arm.audit_effect)))
    rc_c1 = {r["metric"]: r for r in compare_arms(
        "x", "B2", arms[0].audit_effect, arms[1].audit_effect, {"lesion_mask_effect": np.mean},
        n_resamples=DRAWS, alpha=0.05, seed=cs.BOOTSTRAP_SEED, clusters=table.audit_images,
    )}["diff:lesion_mask_effect"]  # fmt: skip
    m = column["lesion_mask_effect"]
    mine = interval_from_draws(ours.draws["a"][:, m] - ours.draws["b"][:, m], 0.05)
    assert (mine.low, mine.high) == pytest.approx((rc_c1["ci_low"], rc_c1["ci_high"]))
    assert ours.point["a"][m] - ours.point["b"][m] == pytest.approx(rc_c1["value"])


def test_a_side_without_outcomes_is_not_computed_and_named(tmp_path: Path) -> None:
    config, results, inputs = _tree(tmp_path)
    side = fa.registered(results, RunContext("E6", seed=0, budget="B2"))
    _outcome_path(inputs, side, "test").unlink()
    found = fa.run(results, tmp_path / "out", outcomes=[inputs], config=config)
    rows = [r for r in _read(tmp_path / "out" / fa.COMPARISONS_FILE) if r["kind"] != "denominator"]
    lacking = [r for r in rows if r["diff_interval"].startswith("not computed")]
    assert lacking and found["not_computed"] == len(lacking)
    for row in lacking:
        assert row["split"] == "test" and side.name in (row["side_a"], row["side_b"])
        assert row["diff_interval"] == (
            f"not computed: no per-probe outcomes for {side.name} on test"
        )
        assert row["difference"] != ""  # the point value from the committed rows stays
    assert all(r["draws"] == str(DRAWS) for r in rows if r not in lacking)


def _script():
    spec = importlib.util.spec_from_file_location(
        "fua", REPO / "scripts" / "fbr_followup_analysis.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_different_probes_stop_that_split_only_and_the_script_exits_5(
    tmp_path: Path,
    capsys,
    monkeypatch,  # noqa: ANN001
) -> None:
    """Card section 2b (2026-12-19): the split whose sides hold different probes reads "not
    computed: probes differ between <side> and <side>" (counts, no sample id); the other
    splits are complete; the script still exits 5 at the end."""
    config, results, inputs = _tree(tmp_path)
    side = fa.recipe(results, "E7")
    path = _outcome_path(inputs, side, "test_unfiltered")
    arrays = dict(np.load(path))
    keep = np.arange(len(arrays["probe_truth"])) != 0  # one probe fewer
    np.savez_compressed(path, **{k: (v[keep] if k.startswith("probe_") else v)
                                 for k, v in arrays.items()})  # fmt: skip
    found = fa.run(results, tmp_path / "out", outcomes=[inputs], config=config)
    assert found["splits_stopped"] == ["test_unfiltered"]
    rows = [r for r in _read(tmp_path / "out" / fa.COMPARISONS_FILE) if r["kind"] != "denominator"]
    for row in rows:
        if row["split"] == "test_unfiltered":
            assert row["diff_interval"].startswith("not computed: probes differ between ")
            assert side.name in row["diff_interval"] and row["draws"] == ""
            assert "probes, not the same set" in row["diff_interval"]
            assert not re.search(r"s\d{3}", row["diff_interval"])  # never a sample id
            assert row["difference"] != ""  # the point difference stays
        else:
            assert row["draws"] == str(DRAWS) and not row["diff_interval"].startswith("not comp")
    notes = (tmp_path / "out" / fa.NOTES_FILE).read_text(encoding="utf-8")
    assert "splits stopped (probes differ): test_unfiltered: probes differ between" in notes
    real_run = fa.run
    monkeypatch.setattr(fa, "run", lambda *a, **k: real_run(*a, **k, config=config))
    code = _script().main(["--results-root", str(results), "--out", str(tmp_path / "again"),
                           "--outcomes", str(inputs)])  # fmt: skip
    printed = capsys.readouterr()
    assert code == 5 and (tmp_path / "again" / fa.COMPARISONS_FILE).is_file()
    assert "STOP: probes differ on test_unfiltered" in printed.err
    assert not re.search(r"s\d{3}", printed.out + printed.err)


def test_labels_that_differ_stop_that_split_with_a_count() -> None:
    labels = _labels()
    a, b = _arrays(labels, 0.8, seed=1), _arrays(labels, 0.7, seed=2)
    b["probe_truth"] = b["probe_truth"].copy()
    b["probe_truth"][:3] = ~b["probe_truth"][:3]
    settings = cs._settings(_config(Path(__import__("tempfile").mkdtemp())))
    with pytest.raises(fi.ProbesDiffer) as stop:
        fi.score_split({"a": a, "b": b}, settings, n_resamples=10, seed=0)
    assert stop.value.reason == "probes differ between a and b (labels differ on 3 probes)"


def test_a_recomputed_value_missing_where_the_row_has_one_stops() -> None:
    fi.check_points({"ece": 0.1, "R": 0.5}, {"ece": 0.1, "R": None}, "x")  # R: no row, unchecked
    with pytest.raises(fi.OutcomesMismatch, match="for ece"):
        fi.check_points({"ece": float("nan")}, {"ece": 0.1}, "x")
    with pytest.raises(fi.OutcomesMismatch, match="for ece"):
        fi.check_points({"ece": 0.1 + 1e-8}, {"ece": 0.1}, "x")


def test_a_side_that_does_not_reproduce_its_rows_stops(tmp_path: Path) -> None:
    config, results, inputs = _tree(tmp_path)
    rows_file = fa.registered(results, fa.REGISTERED_E2).path_of["val"]
    text = rows_file.read_text(encoding="utf-8").splitlines()
    edited = []
    for line in text:
        if ",op_sensitivity:polyp," in line:
            parts = line.split(",")
            parts[4] = repr(float(parts[4]) + 0.01)
            line = ",".join(parts)
        edited.append(line)
    rows_file.write_text("\n".join(edited) + "\n", encoding="utf-8")
    with pytest.raises(fi.OutcomesMismatch) as stop:
        fa.run(results, tmp_path / "out", outcomes=[inputs], config=config)
    assert "op_sensitivity:polyp" in str(stop.value) and "registered E2 on val" in str(stop.value)
    assert not re.search(r"\d\.\d{3}", str(stop.value))  # names, never a value


def test_a_difference_undefined_in_more_than_one_percent_of_draws_is_not_estimable(
    tmp_path: Path,
) -> None:
    """One ulcerative-colitis image in 120: about a third of the draws hold none, so its
    sensitivity, and R, are undefined there; their intervals are "not estimable", with the
    count, and their point differences stay."""
    config, results, inputs = _tree(tmp_path, uc_positives=1)
    fa.run(results, tmp_path / "out", outcomes=[inputs], config=config)
    rows = _read(tmp_path / "out" / fa.COMPARISONS_FILE)
    for metric in ("op_sensitivity:ulcerative_colitis", "R"):
        chosen = [r for r in rows if r["metric"] == metric]
        assert chosen
        for row in chosen:
            assert row["diff_interval"].startswith("not estimable: ")
            assert int(row["undefined_draws"]) > DRAWS // 100
            assert f"{row['undefined_draws']} of {DRAWS}" in row["diff_interval"]
            assert row["diff_ci_low"] == "" and row["difference"] != ""
    polyp = [r for r in rows if r["metric"] == "op_sensitivity:polyp"]
    assert all(r["diff_interval"] == "reported" for r in polyp)
    # the macro means keep a value where ulcerative colitis drops out: reported, with the count
    # of those reduced draws beside them, about a third of the draws (reading (c))
    for row in (r for r in rows if r["metric"] in fi.MACRO_METRICS):
        assert row["diff_interval"] == "reported" and row["undefined_draws"] == "0"
        counts = dict(part.split("=") for part in row["reduced_draws"].split(";"))
        assert DRAWS // 5 < int(counts["ulcerative_colitis"]) < DRAWS // 2
        assert int(counts["polyp"]) == 0


def test_the_script_prints_names_and_counts_only(tmp_path: Path, capsys, monkeypatch) -> None:  # noqa: ANN001
    config, results, inputs = _tree(tmp_path)
    real_run = fa.run
    monkeypatch.setattr(fa, "run", lambda *a, **k: real_run(*a, **k, config=config))
    out = tmp_path / "out"
    code = _script().main(["--results-root", str(results), "--out", str(out),
                           "--outcomes", str(inputs)])  # fmt: skip
    printed = capsys.readouterr()
    assert code == 0
    tail = r"difference intervals not computed in 0 rows \(named in NOTES\.md\)"
    assert re.fullmatch(rf"(wrote .+\n){{2}}\d+ comparison rows; 0 not available \(named in "
                        rf"NOTES\.md\); \d+ input files read, 0 missing; {tail}\n",
                        printed.out)  # fmt: skip
    for row in _read(out / fa.COMPARISONS_FILE):
        for key in ("difference", "diff_ci_low", "diff_ci_high", "value_a"):
            if "." in row[key]:  # a value, never printed in any rounding the file uses
                assert row[key].lstrip("-")[:5] not in printed.out + printed.err


def test_outcomes_without_operating_point_answers_are_not_computed(tmp_path: Path) -> None:
    """An older outcomes file (before 2026-11-06) is no input for the op_ metrics: its pairs
    read "not computed" with the reason, and the step does not stop."""
    config, results, inputs = _tree(tmp_path)
    side = fa.registered(results, fa.REGISTERED_E2)
    path = _outcome_path(inputs, side, "test")
    arrays = dict(np.load(path))
    del arrays["probe_yes_op"]
    np.savez_compressed(path, **arrays)
    found = fa.run(results, tmp_path / "out", outcomes=[inputs], config=config)
    rows = [r for r in _read(tmp_path / "out" / fa.COMPARISONS_FILE) if r["kind"] != "denominator"]
    lacking = [r for r in rows if r["diff_interval"].startswith("not computed")]
    assert lacking and found["not_computed"] == len(lacking)
    assert {(r["comparison"], r["split"]) for r in lacking} <= {("C2r", "test"), ("C3", "test")}
    assert all("have no probe_yes_op" in r["diff_interval"] for r in lacking)
