"""RC-C1's arms (2026-12-06): one list, a stop on a missing arm, and the saved-outcomes check.

Stage 09 left out an arm without seed-0 test outcomes without a word; it now stops before
computing anything and names each missing arm and its dataset. The list lives in
``medcompress/comparison_arms.py``; the card's needs text and the RC-C1 card are checked
against it. ``check_saved_outcomes`` recomputes a run's test rows from its saved outcomes
(the E10 re-pack: X1 recorded no hashes) and prints counts and the largest difference only.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_compare_stage import _arrays, _config, _write_tree

from medcompress.cards import build_plan
from medcompress.comparison_arms import COMPARED_ARMS, needs_text
from medcompress.config import ConfigError, RunContext
from medcompress.evaluation import compare_stage as cs
from medcompress.evaluation import runner
from medcompress.evaluation.probe_suites import OP_THRESHOLD, fit_thresholds
from medcompress.inputs import InputNotFound
from medcompress.registry import PRIMARY_BUDGET
from medcompress.utils.io import upsert_results

REPO = Path(__file__).resolve().parents[1]
CARD = REPO / "docs" / "runs" / "RC-C1_paired_comparisons.md"
START, END = "<!-- compared arms", "<!-- end of compared arms -->"


def _run(arm) -> RunContext:  # noqa: ANN001
    experiment, _, variant = arm.label.partition(":")
    return RunContext(experiment, seed=0, budget=arm.budget or None, variant=variant or None)


def _script(name: str):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), REPO / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the one list


def test_the_list_is_every_arm_stage_09_reads() -> None:
    """E2, every E3-E8 variant and budget, A1 at B2, E10, E10Q (the registry), and E0."""
    registered = [cs.Arm(cs.REFERENCE)]
    registered += [arm for e in cs.COMPRESSED for arm in cs.arms_of(e)]
    registered += [cs.Arm(cs.UNIFORM_WEIGHTS, PRIMARY_BUDGET), cs.Arm(cs.NATIVE),
                   cs.Arm(cs.NATIVE_4BIT)]  # fmt: skip
    assert cs.compared_arms() == registered  # the same arms, in the same order as before
    names = [a.name for a in COMPARED_ARMS]
    assert names == ["E0", *(a.name for a in registered)] and len(set(names)) == len(names) == 28
    assert all(a.where for a in COMPARED_ARMS)


def test_the_cards_needs_text_names_every_arm() -> None:
    (need,) = build_plan("RC-C1").needs
    assert need.kind == "outcomes" and need.text == needs_text()
    listed = need.text.split(": ", 1)[1].split(", ")
    assert listed == [a.name for a in COMPARED_ARMS]


def test_the_rc_c1_card_lists_the_same_arms_and_datasets() -> None:
    text = CARD.read_text(encoding="utf-8")
    block = text[text.index(START) : text.index(END)].splitlines()
    rows = [line for line in block if line.startswith("| ") and not line.startswith("| Arm ")]
    table = [tuple(c.strip() for c in row.strip("|").split(" | ")) for row in rows]
    assert table == [(f"`{a.name}`", a.where) for a in COMPARED_ARMS]
    assert needs_text() in " ".join(text.split())  # the needs line, as section 2b gives it


# ---------------------------------------------------------------- the stop


def _every_arm(out: Path, skip: str | None = None, unfiltered_only: str | None = None) -> None:
    for arm in COMPARED_ARMS:
        folder = _run(arm).run_dir(out)
        folder.mkdir(parents=True, exist_ok=True)
        if arm.name == skip:
            continue
        if arm.name != unfiltered_only:
            (folder / cs.OUTCOMES_FILE).write_bytes(b"x")
        (folder / cs.UNFILTERED_OUTCOMES_FILE).write_bytes(b"x")


@pytest.mark.parametrize("missing", ["E10", "E8@B1", "E0", "E5:taylor@B2"])
def test_a_missing_arm_stops_before_anything_is_computed(tmp_path: Path, missing: str) -> None:
    config = _config(tmp_path)
    _every_arm(Path(config["paths"]["output_root"]), skip=missing)
    where = next(a.where for a in COMPARED_ARMS if a.name == missing)
    with pytest.raises(InputNotFound, match="nothing was computed") as stop:
        cs.run_comparisons(config, n_resamples=20)
    assert f"{missing} (missing outcomes_test.npz, outcomes_test_unfiltered.npz)" in str(stop.value)
    assert where in str(stop.value) and "1 of 28" in str(stop.value)
    assert not (Path(config["paths"]["results_root"]) / "comparisons").exists()


def test_a_missing_unfiltered_file_stops_too(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _every_arm(Path(config["paths"]["output_root"]), unfiltered_only="E10Q")
    with pytest.raises(InputNotFound, match=r"E10Q \(missing outcomes_test\.npz\)"):
        cs.run_comparisons(config, n_resamples=20, unfiltered=True)


def test_every_missing_arm_is_named(tmp_path: Path) -> None:
    config = _config(tmp_path)
    with pytest.raises(InputNotFound) as stop:
        cs.run_comparisons(config, n_resamples=20)
    assert "28 of 28" in str(stop.value)
    assert all(f"\n  {a.name} (missing" in str(stop.value) for a in COMPARED_ARMS)


def test_the_script_exits_with_the_input_check_code(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    _every_arm(tmp_path / "outputs", skip="E10Q")
    code = _script("09_compare_arms.py").main(
        ["-o", f"paths.output_root={tmp_path / 'outputs'}",
         "-o", f"paths.results_root={tmp_path / 'results'}"]
    )  # fmt: skip
    printed = capsys.readouterr().out
    assert code == 5 and "input check failed" in printed and "E10Q (missing" in printed


def test_a_complete_set_runs(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _write_tree(tmp_path, config)  # the arms the comparisons test (seeds, validation rows)
    out = Path(config["paths"]["output_root"])
    for number, arm in enumerate(COMPARED_ARMS):
        folder = _run(arm).run_dir(out)
        folder.mkdir(parents=True, exist_ok=True)
        filtered = folder / cs.OUTCOMES_FILE
        if not filtered.is_file():
            np.savez_compressed(filtered, **_arrays(0.7, seed=500 + number))
        shutil.copyfile(filtered, folder / cs.UNFILTERED_OUTCOMES_FILE)
    cs.run_comparisons(config, n_resamples=20)
    import json

    choices = json.loads(
        (Path(config["paths"]["results_root"]) / "comparisons" / cs.CHOICES_FILE).read_text()
    )
    assert choices["arms"] == [a.name for a in cs.compared_arms()]
    assert isinstance(choices["secondary_e2_vs_e0"], str)  # E0 read, not skipped


# ---------------------------------------------------------------- the saved-outcomes check

E10 = RunContext("E10", seed=0)


def _committed_run(tmp_path: Path) -> dict:
    """E10's validation thresholds and both test files, written as the evaluation writes
    them, from synthetic outcomes saved under the output root."""
    config = _config(tmp_path)
    out, res = Path(config["paths"]["output_root"]), Path(config["paths"]["results_root"])
    arrays = _arrays(0.75, seed=7)
    settings = runner.resolve_settings(config)
    fitted = fit_thresholds(runner.probe_outcomes_from_arrays(arrays), settings.findings)
    upsert_results(
        [{"experiment": "E10", "budget": "", "seed": 0, "metric": f"{OP_THRESHOLD}:{f}",
          "value": v} for f, v in fitted.items()],
        E10.run_dir(res) / "metrics.csv",
    )  # fmt: skip
    for split, seed in (("test", 7), ("test_unfiltered", 8)):
        arrays = _arrays(0.75, seed=seed)
        metrics_name, outcomes_name = runner.RUN_FILES_BY_SPLIT[split]
        path = E10.run_dir(out) / outcomes_name
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        split_config = {**config, "evaluation": {**config["evaluation"], "split": split}}
        metrics, _ = runner.probe_metrics(
            runner.probe_outcomes_from_file(path), runner.resolve_settings(split_config), 0, fitted
        )
        rows = runner.to_rows(metrics, "E10", "", 0)
        rows.append({"experiment": "E10", "budget": "", "seed": 0, "metric": "test_seconds",
                     "value": 123.0})  # fmt: skip
        upsert_results(rows, E10.run_dir(res) / metrics_name)
    return config


def test_saved_outcomes_reproduce_the_committed_rows(tmp_path: Path) -> None:
    config = _committed_run(tmp_path)
    for split in ("test", "test_unfiltered"):
        found = runner.check_saved_outcomes(config, E10, split)
        assert found.compared > 20 and found.largest_difference == 0.0
        assert found.line() == f"{split}: {found.compared} rows compared, largest difference 0"


def test_a_difference_above_the_tolerance_stops_and_prints_no_value(tmp_path: Path) -> None:
    import csv

    config = _committed_run(tmp_path)
    path = E10.run_dir(Path(config["paths"]["results_root"])) / "metrics_test.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    target = next(r for r in rows if r["metric"] == "overall_accuracy")
    original = target["value"]
    target["value"] = repr(float(original) + 1e-6)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ConfigError, match="does not reproduce") as stop:
        runner.check_saved_outcomes(config, E10, "test")
    message = str(stop.value)
    assert "largest difference 1e-06" in message
    assert original not in message and target["value"] not in message
    assert "overall_accuracy" not in message  # no metric named either


def test_other_outcomes_are_refused(tmp_path: Path) -> None:
    config = _committed_run(tmp_path)
    path = E10.run_dir(Path(config["paths"]["output_root"])) / "outcomes_test.npz"
    np.savez_compressed(path, **_arrays(0.6, seed=99))  # another run's answers
    with pytest.raises(ConfigError, match="does not reproduce"):
        runner.check_saved_outcomes(config, E10, "test")
    path.unlink()
    with pytest.raises(ConfigError, match="no saved outcomes"):
        runner.check_saved_outcomes(config, E10, "test")


def test_the_check_script_prints_counts_only(tmp_path: Path, capsys, monkeypatch) -> None:  # noqa: ANN001
    config = _committed_run(tmp_path)
    module = _script("check_outcomes.py")
    monkeypatch.setattr(module, "resolve_config", lambda args: config)
    assert module.main(["--exp", "E10", "--seed", "0"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("E10 seed 0, test: ") and "rows compared" in printed[0]
    assert printed[1].startswith("E10 seed 0, test_unfiltered: ")
    assert printed[2] == "OK: the saved outcomes reproduce the committed test rows"
    (E10.run_dir(Path(config["paths"]["output_root"])) / "outcomes_test_unfiltered.npz").unlink()
    assert module.main(["--exp", "E10", "--seed", "0"]) == 5


def test_the_rc_c1_card_stops_at_step_1_and_writes_no_tables(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """``run_card.py --card RC-C1`` with an arm missing: the real stage 09 exits 5 in step 1,
    and "tables and figures" (step 3, which reads no outcomes) never runs."""
    import os

    from medcompress import card_runner

    module = _script("run_card.py")
    monkeypatch.setattr(module, "find_inputs", lambda args: None)  # no shared data here
    monkeypatch.setattr(module, "_environment", lambda session: [])  # CPU card, nothing to check
    commands: list[list[str]] = []

    def runner(command, env, log):  # noqa: ANN001, ANN202
        commands.append(list(command))
        return card_runner.default_runner(command, env, log)

    real = card_runner.run_steps
    monkeypatch.setattr(module, "run_steps", lambda *a, **k: real(*a, runner=runner, **k),
                        raising=False)  # fmt: skip
    saved, cwd = dict(os.environ), Path.cwd()
    try:
        code = module.main(["--card", "RC-C1", "--out", str(tmp_path / "work"), "--allow-blocked"])
    finally:
        os.environ.clear()
        os.environ.update(saved)
        os.chdir(cwd)
    assert code == 5
    assert len(commands) == 1 and commands[0][1].endswith("09_compare_arms.py")
    report = next((tmp_path / "work").glob("run_report_*.md")).read_text("utf-8")
    assert "comparisons: exit code 5; the card stopped here" in report
    log = next((tmp_path / "work" / "logs").glob("*.log")).read_text("utf-8")
    assert "input check failed: 28 of 28 compared arms" in log
    assert not list((tmp_path / "work").rglob("comparison.csv"))


def test_rows_written_by_the_evaluation_itself_are_reproduced(tmp_path: Path) -> None:
    """Not circular: stage 06 (every suite, a fake model) writes validation, test and
    unfiltered-test files with its reliance, audit and free-text rows; the check recomputes
    the probe-suite rows from the saved outcomes and finds no difference and no name clash."""
    import yaml
    from eval_fixtures import eval_config, write_dataset
    from test_evaluation_runner import Detector

    samples = write_dataset(tmp_path)
    run = RunContext("E10", seed=0)
    runner.run_evaluation(eval_config(tmp_path), run, model=Detector(min_pixels=20),
                          samples=samples)  # fmt: skip
    for split in ("test", "test_unfiltered"):
        config = eval_config(tmp_path, split=split)
        (tmp_path / "weights.yaml").write_text(
            yaml.safe_dump({"preregistration": {"frozen_on": "2026-11-01"}})
        )
        runner.run_evaluation(config, run, model=Detector(min_pixels=20), samples=samples)
        found = runner.check_saved_outcomes(config, run, split)
        assert found.compared > 20 and found.largest_difference == 0.0
        assert found.not_committed == 0


@pytest.mark.parametrize(("experiment", "budget"), [("E10", None), ("E5R", "B2"), ("E7U", "B2"),
                                                    ("E7", "B2"), ("E9", None)])  # fmt: skip
def test_the_check_script_runs_with_the_real_config(
    tmp_path: Path,
    capsys,  # noqa: ANN001
    experiment: str,
    budget: str | None,
) -> None:
    """The script unmocked: the arm's own config (its findings, suites and settings) with the
    path roots pointed at a synthetic tree, never at the committed test files. 2026-12-08: E5R
    and E7U at B2 too (a budgeted run dir; their test outcomes are re-packed from the RC-EX1
    section 3c output), and the outcomes hand-off the cell exports from them verifies."""
    import copy

    from medcompress.config import load_experiment

    out, res = tmp_path / "outputs", tmp_path / "results"
    overrides = [f"paths.output_root={out}", f"paths.results_root={res}",
                 "evaluation.bootstrap_resamples=50"]  # fmt: skip
    config, _ = load_experiment(experiment, overrides)
    run = RunContext(experiment, seed=0, budget=budget)
    tag = budget or ""
    rng = np.random.default_rng(3)
    findings = runner.resolve_settings(config).findings
    ids = np.repeat([f"s{i:03d}" for i in range(60)], len(findings))
    names = np.tile(findings, 60)
    truth = rng.random(len(ids)) < 0.4
    arrays = {"probe_sample_ids": ids, "probe_findings": names, "probe_truth": truth,
              "probe_yes": np.where(rng.random(len(ids)) < 0.8, truth, ~truth),
              "probe_margin": rng.normal(size=len(ids)),
              "probe_area": np.where(truth, rng.uniform(0.001, 0.05, len(ids)), np.nan),
              "probe_has_mask": truth}  # fmt: skip
    fitted = fit_thresholds(runner.probe_outcomes_from_arrays(arrays), findings)
    thresholds = [
        {"experiment": experiment, "budget": tag, "seed": 0, "metric": f"{OP_THRESHOLD}:{f}",
         "value": v}
        for f, v in fitted.items()
    ]  # fmt: skip
    upsert_results(thresholds, run.run_dir(res) / "metrics.csv")
    for split in ("test", "test_unfiltered"):
        metrics_name, outcomes_name = runner.RUN_FILES_BY_SPLIT[split]
        (run.run_dir(out)).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run.run_dir(out) / outcomes_name, **arrays)
        split_config = copy.deepcopy(config)
        split_config["evaluation"]["split"] = split
        settings = runner.resolve_settings(split_config)
        out_probes = runner.probe_outcomes_from_arrays(arrays)
        metrics, _ = runner.probe_metrics(out_probes, settings, 0, fitted)
        upsert_results(runner.to_rows(metrics, experiment, tag, 0), run.run_dir(res) / metrics_name)
    argv = ["--exp", experiment, "--seed", "0"] + (["--budget", budget] if budget else [])
    argv += [x for o in overrides for x in ("-o", o)]
    assert _script("check_outcomes.py").main(argv) == 0
    printed = capsys.readouterr().out
    assert f"{run.experiment_tag} seed 0, test: " in printed
    assert sum(line.endswith("largest difference 0") for line in printed.splitlines()) == 2
    bundle = tmp_path / "handoff" / f"{experiment}_seed0_{budget or 'nobudget'}_outcomes"
    handoff = _script("handoff.py")
    assert handoff.main(["export", "--kind", "outcomes", *argv, "--out", str(bundle)]) == 0
    assert handoff.main(["verify", str(bundle), "--kind", "outcomes"]) == 0
    saved = sorted(p.name for p in bundle.rglob("*.npz"))
    assert saved == ["outcomes_test.npz", "outcomes_test_unfiltered.npz"]
    if experiment != "E9":
        return
    # E9's validation outcomes are recovered too (2026-12-17): --splits checks them as well
    settings = runner.resolve_settings(config)  # the config's own split: validation
    metrics, _ = runner.probe_metrics(
        runner.probe_outcomes_from_arrays(arrays), settings, 0, fitted
    )
    upsert_results(runner.to_rows(metrics, experiment, tag, 0), run.run_dir(res) / "metrics.csv")
    np.savez_compressed(run.run_dir(out) / "outcomes.npz", **arrays)
    every = [*argv, "--splits", "val", "test", "test_unfiltered"]
    assert _script("check_outcomes.py").main(every) == 0
    assert capsys.readouterr().out.count("largest difference 0") == 3
    (run.run_dir(out) / "outcomes.npz").unlink()
    assert _script("check_outcomes.py").main(every) == 5


E9_ARRAYS = (
    "probe_sample_ids", "probe_findings", "probe_truth", "probe_yes", "probe_margin", "probe_area",
    "probe_has_mask", "probe_yes_op", "probe_op_threshold", "audit_sample_ids", "audit_findings",
    "audit_original_yes", "audit_lesion_flip", "audit_random_flip",
)  # fmt: skip
"""The 14 arrays of RC-E9's files (version of 2026-11-15, commit 74104b4; names listed by the
research lead 2026-12-18): no audit margins, which the evaluation writes from 2ecf302 on."""


def test_e9_files_without_the_audit_margins_are_checked_and_exported_unchanged(
    tmp_path: Path,
    capsys,  # noqa: ANN001
) -> None:
    """X3d's E9 branch on files in E9's older format (2026-12-18): the check recomputes the
    probe rows, which need the probe arrays only, on all three splits; the export copies the
    files byte for byte, the 14 arrays with them, and verifies."""
    import copy

    from medcompress.config import load_experiment

    out, res = tmp_path / "outputs", tmp_path / "results"
    overrides = [f"paths.output_root={out}", f"paths.results_root={res}",
                 "evaluation.bootstrap_resamples=50"]  # fmt: skip
    config, _ = load_experiment("E9", overrides)
    run = RunContext("E9", seed=0)
    rng = np.random.default_rng(5)
    findings = runner.resolve_settings(config).findings
    ids = np.repeat([f"s{i:03d}" for i in range(60)], len(findings))
    names = np.tile(findings, 60)
    truth = rng.random(len(ids)) < 0.4
    probes = {"probe_sample_ids": ids, "probe_findings": names, "probe_truth": truth,
              "probe_yes": np.where(rng.random(len(ids)) < 0.8, truth, ~truth),
              "probe_margin": rng.normal(size=len(ids)),
              "probe_area": np.where(truth, rng.uniform(0.001, 0.05, len(ids)), np.nan),
              "probe_has_mask": truth}  # fmt: skip
    fitted = fit_thresholds(runner.probe_outcomes_from_arrays(probes), findings)
    masked = np.flatnonzero(truth)[:20]
    arrays = {
        **probes,
        "probe_yes_op": rng.random(len(ids)) < 0.5,
        "probe_op_threshold": np.array([fitted[f] for f in names]),
        "audit_sample_ids": ids[masked], "audit_findings": names[masked],
        "audit_original_yes": np.ones(len(masked), bool),
        "audit_lesion_flip": rng.random(len(masked)) < 0.3,
        "audit_random_flip": rng.random(len(masked)) < 0.1,
    }  # fmt: skip
    assert tuple(arrays) == E9_ARRAYS and not any(k.endswith("_margin") and k.startswith("audit")
                                                  for k in arrays)  # fmt: skip
    upsert_results(
        [{"experiment": "E9", "budget": "", "seed": 0, "metric": f"{OP_THRESHOLD}:{f}",
          "value": v} for f, v in fitted.items()],
        run.run_dir(res) / "metrics.csv",
    )  # fmt: skip
    run.run_dir(out).mkdir(parents=True)
    for split in ("val", "test", "test_unfiltered"):
        metrics_name, outcomes_name = runner.RUN_FILES_BY_SPLIT[split]
        np.savez_compressed(run.run_dir(out) / outcomes_name, **arrays)
        split_config = copy.deepcopy(config)
        split_config["evaluation"]["split"] = split
        settings = runner.resolve_settings(split_config)
        outcomes = runner.probe_outcomes_from_arrays(arrays)
        metrics, _ = runner.probe_metrics(outcomes, settings, 0, fitted)
        upsert_results(runner.to_rows(metrics, "E9", "", 0), run.run_dir(res) / metrics_name)
    argv = ["--exp", "E9", "--seed", "0", *[x for o in overrides for x in ("-o", o)]]
    every = [*argv, "--splits", "val", "test", "test_unfiltered"]
    assert _script("check_outcomes.py").main(every) == 0
    printed = capsys.readouterr().out
    assert printed.count("largest difference 0") == 3 and "OK: the saved outcomes" in printed
    bundle = tmp_path / "recovered" / "E9_seed0_outcomes"
    handoff = _script("handoff.py")
    assert handoff.main(["export", "--kind", "outcomes", *argv, "--out", str(bundle)]) == 0
    assert handoff.main(["verify", str(bundle), "--kind", "outcomes"]) == 0
    saved = sorted(bundle.rglob("*.npz"))
    assert [p.name for p in saved] == ["outcomes.npz", "outcomes_test.npz",
                                       "outcomes_test_unfiltered.npz"]  # fmt: skip
    for path in saved:  # copied unchanged: the same bytes, the same 14 arrays
        assert path.read_bytes() == (run.run_dir(out) / path.name).read_bytes()
        with np.load(path, allow_pickle=False) as data:
            assert tuple(data.files) == E9_ARRAYS


# ------------------------------------------- the rerun of H2's arm (amendment of 2026-12-13)


def test_a_rerun_is_checked_against_another_root_and_reports_without_stopping(
    tmp_path: Path,
) -> None:
    import math
    import shutil

    config = _committed_run(tmp_path)
    results = Path(config["paths"]["results_root"])
    kept = tmp_path / "committed"
    shutil.copytree(results, kept / "results")
    path = E10.run_dir(Path(config["paths"]["output_root"])) / "outcomes_test.npz"
    np.savez_compressed(path, **_arrays(0.6, seed=99))  # the rerun's other answers
    found = runner.check_saved_outcomes(config, E10, "test", committed_root=kept / "results",
                                        tolerance=math.inf)  # fmt: skip
    assert found.compared > 20 and found.largest_difference > 0  # reported, not raised
    (E10.run_dir(results) / "metrics_test.csv").unlink()  # the rerun's own copy is gone ...
    again = runner.check_saved_outcomes(config, E10, "test", committed_root=kept / "results",
                                        tolerance=math.inf)  # fmt: skip
    assert again.largest_difference == found.largest_difference  # ... the kept one is read


def test_the_rerun_check_moves_the_rerun_files_and_restores_the_committed_ones(
    tmp_path: Path,
) -> None:
    import subprocess

    module = _script("h2_rerun_check.py")
    repo = tmp_path / "repo"
    run_dir = repo / "results" / "E5" / "activation" / "B3" / "seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.csv").write_text("committed\n", encoding="utf-8")
    (run_dir / "removal.json").write_text("{}\n", encoding="utf-8")

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c")
    (run_dir / "metrics.csv").write_text("rerun\n", encoding="utf-8")  # the rerun writes over
    (run_dir / "budget_search.csv").write_text("new\n", encoding="utf-8")  # and adds files
    snapshot = tmp_path / "snapshot"
    rel = Path("results/E5/activation/B3/seed0")
    names = module.committed_copy(repo, rel, snapshot)
    assert (snapshot / rel / "metrics.csv").read_text(encoding="utf-8") == "committed\n"
    assert sorted(names) == [f"{rel.as_posix()}/metrics.csv", f"{rel.as_posix()}/removal.json"]
    moved = module.move_rerun_files(repo, Path("results/E5"), "E5_activation_B3_seed0")
    assert sorted(moved) == [f"{rel.as_posix()}/budget_search.csv", f"{rel.as_posix()}/metrics.csv"]
    assert (run_dir / "metrics.csv").read_text(encoding="utf-8") == "committed\n"  # restored
    assert not (run_dir / "budget_search.csv").exists()
    kept = repo / module.RERUN_DIR / "E5_activation_B3_seed0" / "E5/activation/B3/seed0"
    assert (kept / "metrics.csv").read_text(encoding="utf-8") == "rerun\n"
    assert (kept / "budget_search.csv").is_file()


H2_ARM = RunContext("E5", seed=0, budget="B3", variant="activation")


def _rerun_repo(tmp_path: Path) -> tuple[dict, Path, dict]:
    """A git repository with H2's arm's validation rows committed (made from synthetic
    outcomes as the evaluation makes them), its removal set, and a config whose results root is
    the repository's ``results``."""
    import subprocess

    config = _config(tmp_path)
    repo = tmp_path / "repo"
    config["paths"]["results_root"] = str(repo / "results")
    arrays = _arrays(0.75, seed=7)
    val_config = {**config, "evaluation": {**config["evaluation"], "split": "val"}}
    metrics, _ = runner.probe_metrics(
        runner.probe_outcomes_from_arrays(arrays), runner.resolve_settings(val_config), 0, None
    )
    run_dir = H2_ARM.run_dir(repo / "results")
    upsert_results(runner.to_rows(metrics, "E5:activation", "B3", 0), run_dir / "metrics.csv")
    (run_dir / "removal.json").write_text('{"units": [1, 2]}\n', encoding="utf-8")
    for args in (("init", "-q"), ("add", "."), ("commit", "-q", "-m", "seed 0")):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                        *args], check=True, capture_output=True)  # fmt: skip
    return config, repo, arrays


def _rerun(tmp_path, monkeypatch, arrays_of_rerun) -> tuple[int, Path, dict]:  # noqa: ANN001
    """The rerun writes over the clone's copy (and adds a file), saves its outcomes; then the
    check script runs as the card runs it."""
    import json

    import medcompress.config as config_mod

    config, repo, arrays = _rerun_repo(tmp_path)
    run_dir = H2_ARM.run_dir(repo / "results")
    with (run_dir / "metrics.csv").open("a", encoding="utf-8") as handle:
        handle.write("E5:activation,B3,0,rerun_only_row,1.0\n")
    (run_dir / "budget_search.csv").write_text("rerun\n", encoding="utf-8")
    outcomes = H2_ARM.run_dir(Path(config["paths"]["output_root"])) / "outcomes.npz"
    outcomes.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outcomes, **(arrays_of_rerun or arrays))
    module = _script("h2_rerun_check.py")
    monkeypatch.setattr(module, "resolve_config", lambda args: config)
    monkeypatch.setattr(config_mod, "repo_root", lambda: repo)
    code = module.main(["--exp", "E5", "--variant", "activation", "--budget", "B3", "--seed", "0"])
    folder = repo / module.RERUN_DIR / "E5_activation_B3_seed0"
    record = json.loads((folder / "check.json").read_text(encoding="utf-8")) if code == 0 else {}
    return code, repo, record


def test_an_identical_rerun_is_recorded_and_the_committed_rows_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    code, repo, record = _rerun(tmp_path, monkeypatch, None)
    assert code == 0 and record["identical"] is True and record["rows_compared"] > 20
    assert record["largest_difference"] == 0.0 and record["split"] == "val"
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "results/E5"],
                            capture_output=True, text=True, check=True).stdout  # fmt: skip
    assert status == ""  # the committed files are back, the added one is gone
    moved = repo / "results/exploratory/rerun/E5_activation_B3_seed0/E5/activation/B3/seed0"
    assert "rerun_only_row" in (moved / "metrics.csv").read_text(encoding="utf-8")
    assert (moved / "budget_search.csv").is_file()


def test_a_different_rerun_is_reported_without_stopping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, repo, record = _rerun(tmp_path, monkeypatch, _arrays(0.6, seed=99))
    assert code == 0 and record["identical"] is False and record["largest_difference"] > 0
    assert "external test only" in record["rule"]
    run_dir = H2_ARM.run_dir(repo / "results")
    assert "rerun_only_row" not in (run_dir / "metrics.csv").read_text(encoding="utf-8")


def test_a_failed_check_still_restores_the_committed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import medcompress.config as config_mod

    config, repo, _ = _rerun_repo(tmp_path)
    run_dir = H2_ARM.run_dir(repo / "results")
    (run_dir / "removal.json").write_text("rerun\n", encoding="utf-8")
    module = _script("h2_rerun_check.py")
    monkeypatch.setattr(module, "resolve_config", lambda args: config)
    monkeypatch.setattr(config_mod, "repo_root", lambda: repo)
    code = module.main(["--exp", "E5", "--variant", "activation", "--budget", "B3", "--seed", "0"])
    assert code == module.INPUT_CHECK_EXIT_CODE  # no saved outcomes of the rerun
    assert (run_dir / "removal.json").read_text(encoding="utf-8") == '{"units": [1, 2]}\n'


def test_the_summaries_never_read_a_rerun_file(tmp_path: Path) -> None:
    from medcompress.evaluation.aggregate import classify_path

    root = tmp_path / "results"
    path = root / "exploratory/rerun/E5_activation_B3_seed0/E5/activation/B3/seed0/metrics.csv"
    assert classify_path(path, root) is None
