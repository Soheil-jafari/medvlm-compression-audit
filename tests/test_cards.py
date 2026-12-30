"""Unattended runs: card plans, the runner (fake steps), the environment check (CPU)."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from medcompress import card_runner as runner_mod
from medcompress import cards as cards_mod
from medcompress.cards import (
    RUNNABLE_CARDS,
    CardError,
    Run,
    build_plan,
    card_file,
    card_status,
    g2_runs,
)
from medcompress.config import experiment_config_path, load_config
from medcompress.registry import ALL_SCRIPTS, REGISTRY
from medcompress.utils import kaggle

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "docs" / "runs"
EXTRA = {
    "kvasir_seg": Path("/kaggle/input/kvasir-seg"),
    "data_root": Path("/kaggle/input/data"),
    "external_images": Path("/kaggle/input/endobench"),
    "embed_dir": Path("/kaggle/input/rc-d1-embed"),
    "labels": (Path("/kaggle/input/rc-d1-labels/labels_rater_1.csv"),),
}
SPLIT = {"RC-E1", "RC-E2", "RC-E3", "RC-E4", "RC-E5", "RC-E6", "RC-E7", "RC-E8"} | {
    f"RC-A{n}" for n in range(1, 7)
}
THREE_SEEDS = {"RC-E1", "RC-E2", "RC-E3", "RC-E5", "RC-E7", "RC-A1"}
"""With the comparator E5:taylor (the fixture below): the cards with seeds 1 and 2."""
CHOICE = {"comparator": "E5:taylor", "futility_stop": False}


@pytest.fixture(autouse=True)
def _seed_plan_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seed 0's committed comparator choice (scripts/choose_comparator.py), E7 not stopped."""
    monkeypatch.setattr(cards_mod, "seed_plan_choice", lambda: dict(CHOICE))


def _plans() -> list:
    plans = []
    for card in RUNNABLE_CARDS:
        seeds = (0, 1, 2) if card in THREE_SEEDS else (0,) if card in SPLIT else (None,)
        extra = EXTRA
        if card == "RC-X2S":  # one model per session (PolypGen part B, 2026-12-13)
            extra = {**EXTRA, "only": ["E2-s0"], "external_set": Path("/kaggle/input/frozen")}
        if card == "RC-PH1":  # one post hoc model per session (2026-12-27)
            extra = {
                **EXTRA,
                "only": ["E2-recipe-s0"],
                "external_set": Path("/kaggle/input/frozen"),
            }
        plans += [build_plan(card, s, **extra) for s in seeds]
    return plans


def test_every_runnable_card_has_a_plan_whose_scripts_exist_and_are_registered() -> None:
    for plan in _plans():
        assert card_status(card_file(plan.card, RUNS))  # the card file and its status line
        for step in plan.steps:
            if step.argv[0] == "-c":
                continue
            script = step.argv[0]
            assert (REPO / script).is_file(), (plan.tag, script)
            if "--exp" in step.argv and script in ALL_SCRIPTS:  # stages; checks are not
                exp = step.argv[step.argv.index("--exp") + 1]
                assert script in REGISTRY[exp].scripts, (plan.tag, script)
        for handoff in plan.handoffs:
            assert handoff.runs and handoff.name


def test_seeds_are_split_one_per_session() -> None:
    for card in SPLIT:
        with pytest.raises(CardError, match="give --seed"):
            build_plan(card)
        with pytest.raises(CardError, match="not 3"):
            build_plan(card, 3)
    for card in ("RC-E0a", "RC-G2", "RC-R1"):
        with pytest.raises(CardError, match="no seed"):
            build_plan(card, 1)
    for card in SPLIT - THREE_SEEDS - {"RC-E6"}:  # seed 0 only by the seed plan
        with pytest.raises(CardError, match="not 1"):
            build_plan(card, 1)
    with pytest.raises(CardError, match="rented GPU"):
        build_plan("RC-T1")
    with pytest.raises(CardError, match="no runnable commands"):
        build_plan("RC-L1")


def test_each_run_reads_the_e2_of_its_own_seed_and_the_hand_offs_it_needs() -> None:
    labels = {p.tag: [n.label for n in p.needs] for p in _plans()}
    assert labels["RC-E2_seed1"] == ["teacher cache"]
    assert labels["RC-E1_seed2"] == []
    assert labels["RC-E3_seed0"] == ["E2 seed0 adapter"]
    # E4 starts from the pretrained student; a paused session resumes (2026-11-24)
    assert labels["RC-E4_seed0"] == ["teacher cache", "E4 seed0 resume (optional)"]
    assert labels["RC-B0"] == ["E2 seed0 adapter"]
    # seeds 1 and 2: E7 and the comparator at B2 only (seed plan, 2026-11-08)
    assert labels["RC-E8_seed0"] == [
        "E2 seed0 adapter", "E7 B1 seed0 pruned", "E7 B2 seed0 pruned", "E7 B3 seed0 pruned",
    ]  # fmt: skip
    for s in (0, 1, 2):
        assert labels[f"RC-E7_seed{s}"][:2] == [f"E2 seed{s} adapter", "teacher cache"]
    seed0 = build_plan("RC-E5", 0)
    optional = [n.run for n in seed0.needs if n.optional]
    assert optional == [r for r in g2_runs() if r.exp == "E5"]  # RC-G2's runs are reused
    assert not [n for n in build_plan("RC-E5", 1).needs if n.optional]
    skipped = [s.skip_if_pruned for s in seed0.steps if s.skip_if_pruned]
    assert Run("E5", 0, "B2", "taylor") in skipped
    names = {h.name: h.kind for p in _plans() for h in p.handoffs}
    assert names["E0_teacher_cache"] == "teacher_cache"
    assert names["E2_seed2_adapter"] == "adapter" and names["E1_seed0_adapter"] == "adapter"
    assert names["E7_seed1_pruned"] == "pruned" and names["E8_seed0_outcomes"] == "outcomes"
    seed1 = build_plan("RC-E5", 1)
    assert [s.label for s in seed1.steps if s.label.startswith("run")] == ["run E5 taylor B2 seed1"]
    assert {s.label.split()[-2] for s in build_plan("RC-E7", 2).steps
            if s.label.startswith("run")} == {"B2"}  # fmt: skip
    a4 = build_plan("RC-A4", 0)
    assert [
        s.argv for s in a4.steps if "--variant" in s.argv and "run_experiment" in s.argv[0]
    ] == [
        (
            "scripts/run_experiment.py",
            "--exp",
            "A4",
            "--seed",
            "0",
            "--variant",
            v,
            "--budget",
            "B2",
        )
        for v in ("n32", "n64", "n256")
    ]  # n128 is E7 itself


def test_the_runner_refuses_a_card_that_is_not_ready() -> None:
    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(REPO / "scripts" / "run_card.py"), *args],
            capture_output=True, text=True, cwd=REPO, check=False, timeout=120,
        )  # fmt: skip

    status = card_status(card_file("RC-E2", RUNS))
    refused = run("--card", "RC-E2", "--seed", "0", "--dry-run")
    if status != "ready":
        assert refused.returncode == 2 and "not `ready`" in refused.stderr
    shown = run("--card", "RC-E2", "--seed", "0", "--dry-run", "--allow-blocked",
                "--data-root", "/kaggle/input/data", "--from", "/kaggle/input/cache")  # fmt: skip
    assert shown.returncode == 0, shown.stderr
    assert (
        "scripts/02_train_student.py --exp E2 --seed 0 --data-root /kaggle/input/data"
        in shown.stdout
    )
    assert "--from /kaggle/input/cache" in shown.stdout and "reads: teacher cache" in shown.stdout
    assert run("--card", "RC-E2", "--dry-run").returncode == 2  # no seed


def _config(root: Path) -> dict:
    config = load_config(experiment_config_path("E2"))
    config["paths"] = {
        "data_root": str(root / "data"), "cache_root": str(root / "cache"),
        "checkpoint_root": str(root / "checkpoints"), "output_root": str(root / "outputs"),
        "results_root": "results",
    }  # fmt: skip
    return config


def _git_repo(path: Path) -> Path:
    path.mkdir()
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def test_an_unattended_e2_run_trains_hands_off_and_reports(tmp_path: Path) -> None:
    repo = _git_repo(tmp_path / "repo")
    config = _config(tmp_path / "work")
    plan = build_plan("RC-E2", 1)
    session = runner_mod.Session(plan, tmp_path / "work", "2026-10-17 09:00", commit="abc")
    (Path(config["paths"]["cache_root"]) / "teacher").mkdir(parents=True)
    assert runner_mod.missing_needs(plan, config) == []
    seen: list[list[str]] = []

    def fake(command: Sequence[str], env: Mapping[str, str], log: Path) -> int:
        seen.append(list(command))
        if "02_train_student.py" in command[1]:
            adapter = Path(config["paths"]["checkpoint_root"]) / "E2" / "seed1" / "adapter"
            adapter.mkdir(parents=True)
            (adapter / "adapter_model.safetensors").write_bytes(b"w" * 64)
            metrics = repo / "results" / "E2" / "nobudget" / "seed1" / "metrics.csv"
            metrics.parent.mkdir(parents=True)
            metrics.write_text(
                "experiment,budget,seed,metric,value,ci_low,ci_high\n"
                "E2,,1,train_peak_gpu_bytes,11372899328.0,,\n"
            )
            return 0
        return 4 if "07_benchmark" in command[1] else 0  # the hardware setting is still open

    runner_mod.run_steps(
        session, config, {}, repo=repo, data_root=Path("/in/data"), handoffs=[Path("/in/cache")],
        runner=fake,
    )  # fmt: skip
    assert [s.status for s in session.steps] == ["ok", "ok", "waiting on a setting"]
    assert all(c[-4:] == ["--data-root", "/in/data", "--from", "/in/cache"] for c in seen)
    assert session.ok
    runner_mod.export_handoffs(session, config)
    manifest = json.loads(
        (tmp_path / "work" / "handoff" / "E2_seed1_adapter" / "bundle_manifest.json").read_text()
    )
    assert (manifest["kind"], manifest["experiment"], manifest["seed"]) == ("adapter", "E2", 1)
    assert manifest["card"] == "RC-E2" and manifest["runs"] == ["E2 seed1"]
    exported = tmp_path / "work" / "handoff" / "E2_seed1_adapter" / "checkpoint_root"
    assert (exported / "E2" / "seed1" / "adapter" / "adapter_model.safetensors").is_file()
    adapter = Path(config["paths"]["checkpoint_root"]) / "E2" / "seed1" / "adapter"
    assert not adapter.exists()  # the hand-off holds the files; the checkpoint-side name is gone
    runner_mod.collect_results(session, repo)
    copied = tmp_path / "work" / "results_to_commit" / "results" / "E2" / "nobudget" / "seed1"
    assert (copied / "metrics.csv").is_file()
    text = runner_mod.report_text(session)
    for part in (
        "### RC-E2 run report (seed 1)", "Commit actually used: abc", "train E2 seed1:",
        "train_peak_gpu_bytes = 11,372,899,328", "E2_seed1_adapter:", "make it a private dataset",
        "results/E2/nobudget/seed1/metrics.csv", "waits on an open setting", "all steps ok",
    ):  # fmt: skip
        assert part in text, part
    # 2026-11-29: --save-dataset after a run that ended ok, then the results zip
    calls: list[list[str]] = []

    def fake_save(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(list(command))
        assert kwargs["timeout"] == runner_mod.DATASET_TIMEOUT_S
        return subprocess.CompletedProcess(command, 0, "...\nDATASET OK soheil/e2-seed1 (2 files, "
                                           "names and sizes match the source)\n", "")  # fmt: skip

    session.label = runner_mod.run_label(plan.tag, None, None)
    runner_mod.save_handoff_dataset(session, "e2-seed1", repo, run=fake_save)
    assert calls[0][-4:] == ["--name", "e2-seed1", "--src", str(tmp_path / "work" / "handoff")]
    assert session.dataset.startswith("soheil/e2-seed1")
    assert "Saved as a dataset (--save-dataset): soheil/e2-seed1" in runner_mod.report_text(session)
    session.log_path = tmp_path / "work" / "card_log_RC-E2_seed1.txt"
    session.log_path.write_text("log\n")
    report = runner_mod.write_report(session)
    assert report.name == "run_report_RC-E2_seed1.md"
    import zipfile

    target = runner_mod.write_results_zip(session, report)
    assert target == tmp_path / "work" / "results_RC-E2_seed1.zip"
    names = zipfile.ZipFile(target).namelist()
    assert set(names) == {"RC-E2_seed1/results_to_commit/results/E2/nobudget/seed1/metrics.csv",
                          "RC-E2_seed1/run_report_RC-E2_seed1.md",
                          "RC-E2_seed1/card_log_RC-E2_seed1.txt"}  # fmt: skip
    assert not any(n.startswith("RC-E2_seed1/handoff") for n in names)


def test_the_dataset_is_skipped_after_a_failed_run_and_a_failed_save_is_reported(
    tmp_path: Path,
) -> None:
    plan = build_plan("RC-E2", 1)
    session = runner_mod.Session(plan, tmp_path, "2026-11-29 09:00")
    session.steps.append(runner_mod.StepOutcome("train E2 seed1", "failed", 1))
    runner_mod.save_handoff_dataset(session, "e2-seed1", REPO, run=None)  # never called
    assert session.dataset == "not saved (e2-seed1): the card did not end ok"
    session.steps[0] = runner_mod.StepOutcome("train E2 seed1", "ok", 0)
    runner_mod.save_handoff_dataset(session, "e2-seed1", REPO, run=None)
    assert session.dataset == "not saved (e2-seed1): this run wrote no hand-off"
    (tmp_path / "handoff" / "E2_seed1_adapter").mkdir(parents=True)
    (tmp_path / "handoff" / "E2_seed1_adapter" / "bundle_manifest.json").write_text("{}")

    def refused(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 1, "DATASET ERROR: soheil/e2-seed1 already "
                                           "exists\n", "")  # fmt: skip

    runner_mod.save_handoff_dataset(session, "e2-seed1", REPO, run=refused)
    assert session.dataset.startswith("FAILED (e2-seed1): DATASET ERROR")

    def saved_not_shared(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 0, "DATASET OK soheil/e2-seed1 (1 files)\n"
                                           "SHARE ERROR: RuntimeError: 403\n", "")  # fmt: skip

    def crashed(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 1, "saving 5 files\n", "Traceback (most "
                                           "recent call last):\n  ...\nrequests.exceptions."
                                           "HTTPError: 401 Client Error\n\n")  # fmt: skip

    runner_mod.save_handoff_dataset(session, "e2-seed1", REPO, run=crashed)  # no DATASET line
    assert session.dataset == (
        "FAILED (e2-seed1): exit code 1: requests.exceptions.HTTPError: "
        "401 Client Error; save handoff/ by hand (the fallback cell)"
    )
    runner_mod.save_handoff_dataset(session, "e2-seed1", REPO, run=saved_not_shared)
    assert session.dataset == (
        "soheil/e2-seed1 (1 files); saved, not shared: SHARE ERROR: RuntimeError: 403"
    )
    assert any("saved, not shared" in u for u in session.unusual)

    def ended_after_ok(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 1, "DATASET OK acc3/e7-b2-seed2 (7 files, "
                                           "names and sizes match the source)\nThe following "
                                           "collaborator usernames don't exist: \"Stamir\"\n",
                                           "")  # fmt: skip

    session.unusual.clear()
    runner_mod.save_handoff_dataset(session, "e7-b2-seed2", REPO, run=ended_after_ok)  # 2026-12-17
    assert session.dataset.startswith("acc3/e7-b2-seed2 (7 files") and "FAILED" not in (
        session.dataset
    )
    assert "saved, not shared: SHARE ERROR: exit code 1" in session.dataset
    assert "usernames don't exist" in session.dataset
    assert not any("not saved" in u for u in session.unusual)
    session.steps[0] = runner_mod.StepOutcome("train E4 seed0", "paused", 8)  # E4 on its limit
    session.unusual.clear()
    runner_mod.save_handoff_dataset(session, "e2-seed1", REPO, run=refused)  # still tried
    assert session.dataset.startswith("FAILED (e2-seed1): DATASET ERROR: soheil/e2-seed1 already")
    assert "dataset e2-seed1 not saved" in session.unusual
    assert runner_mod.run_label("RC-E5_seed0", ["magnitude"], ["B1"]) == "RC-E5_seed0_magnitude_B1"


def test_the_runner_writes_its_log_and_refuses_a_bad_dataset_name(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_card.py"), "--card", "RC-E2", "--seed", "0",
         "--save-dataset", "Bad_Name"],
        capture_output=True, text=True, cwd=REPO, check=False, timeout=120,
    )  # fmt: skip
    assert done.returncode == 2 and "6-50 characters" in done.stderr
    tee = runner_mod.Tee()
    try:
        print("before the path is known")
        tee.open(tmp_path / "card_log.txt")
        print("after")
    finally:
        tee.close()
    assert (tmp_path / "card_log.txt").read_text() == "before the path is known\nafter\n"


def test_a_failed_step_stops_the_card_and_missing_inputs_are_named(tmp_path: Path) -> None:
    config = _config(tmp_path / "work")
    plan = build_plan("RC-E2", 0)
    assert runner_mod.missing_needs(plan, config) == [
        f"teacher cache (expected at {tmp_path / 'work' / 'cache' / 'teacher'})"
    ]
    session = runner_mod.Session(plan, tmp_path / "work", "now")
    codes = iter([0, 1, 0])
    runner_mod.run_steps(
        session, config, {}, repo=tmp_path, data_root=None, handoffs=[],
        runner=lambda c, e, log: next(codes),
    )  # fmt: skip
    assert [s.status for s in session.steps] == ["ok", "failed"] and not session.ok
    assert "FAILED: validation E2 seed0: failed" in runner_mod.report_text(session)
    open_setting = runner_mod.Session(plan, tmp_path / "work", "now")
    runner_mod.run_steps(
        open_setting, config, {}, repo=tmp_path, data_root=None, handoffs=[],
        runner=lambda c, e, log: 4,
    )  # fmt: skip
    assert [s.status for s in open_setting.steps] == ["stopped: setting open"]
    assert not open_setting.ok


def test_a_grid_run_made_by_rc_g2_is_skipped_when_its_model_is_attached(tmp_path: Path) -> None:
    from medcompress.compression.recovery import pruned_dir

    config = _config(tmp_path / "work")
    run = Run("E7", 0, "B2")
    metrics = tmp_path / "results" / "E7" / "B2" / "seed0" / "metrics.csv"
    metrics.parent.mkdir(parents=True)
    metrics.write_text("experiment,budget,seed,metric,value\nE7,B2,0,budget_within_tolerance,1\n")
    assert not runner_mod.made_by_g2(run, config, tmp_path)  # no pruned model attached yet
    pruned_dir(config, run.context).mkdir(parents=True)
    assert not runner_mod.made_by_g2(run, config, tmp_path)  # stage 05 only (2026-11-18)
    with metrics.open("a") as handle:
        handle.write("E7,B2,0,op_small_finding_recall,0.5\n")
    assert not runner_mod.made_by_g2(run, config, tmp_path)  # no benchmark yet
    (metrics.parent / "efficiency.csv").write_text("experiment,metric,value\n")
    assert runner_mod.made_by_g2(run, config, tmp_path)
    # a model of another removal (an earlier design's hand-off) stops it (2026-11-17)
    (pruned_dir(config, run.context) / "pruning_manifest.json").write_text(
        json.dumps({"format_version": 1, "steps": [["lm.layer5.mlp_group0"]]})
    )
    (metrics.parent / "removal.json").write_text(json.dumps({"units": ["lm.layer5.mlp_group1"]}))
    with pytest.raises(ValueError, match="earlier design"):
        runner_mod.made_by_g2(run, config, tmp_path)
    (metrics.parent / "removal.json").write_text(json.dumps({"units": ["lm.layer5.mlp_group0"]}))
    assert runner_mod.made_by_g2(run, config, tmp_path)
    plan = build_plan("RC-E7", 0, budgets=["B2"])
    session = runner_mod.Session(plan, tmp_path / "work", "now")
    calls: list[str] = []
    runner_mod.run_steps(
        session, config, {}, repo=tmp_path, data_root=None, handoffs=[],
        runner=lambda c, e, log: calls.append(c[1]) or 0,
    )  # fmt: skip
    assert [s.status for s in session.steps] == ["skipped", "ok", "ok"]
    assert calls == ["scripts/06_evaluate.py"] * 2  # only its two test evaluations run


def test_the_second_rc_d1_pass_rebuilds_run_4b_split() -> None:
    plan = build_plan("RC-D1-counts", data_root=Path("/kaggle/input/medcompress-data"),
                      embed_dir=Path("/kaggle/working/rc_d1_embed"))  # fmt: skip
    argv = plan.steps[0].argv
    rule = argv[argv.index("--rule") + 1]
    assert (rule, argv[argv.index("--heldout-filter") + 1]) == ("full:0.92:or_crop:0.80", "0.86")
    assert "--embed-dir" in argv


def test_every_test_evaluation_also_scores_the_unfiltered_test() -> None:
    for card, seed in (("RC-E3", 0), ("RC-E4", 0), ("RC-E8", 0), ("RC-R1", None), ("RC-E7", 0)):
        plan = build_plan(card, seed)
        splits = [a.split("=", 1)[1] for s in plan.steps for a in s.argv
                  if a.startswith("evaluation.split=")]  # fmt: skip
        assert splits and splits.count("test") == splits.count("test_unfiltered"), card
    steps = {s.label: s.argv for s in build_plan("RC-C1").steps}
    assert "--unfiltered" in steps["comparisons, unfiltered test"]
    # the strict subset is the whole filtered test at F = 0.86 (D02 amendment 7): no own step
    assert not any("--strict" in argv for argv in steps.values())


def test_the_environment_check_knows_the_kaggle_pitfalls() -> None:
    pins = kaggle.parse_requirements(REPO / "requirements" / "train.txt")
    by_name = {p.name: p for p in pins}
    assert (by_name["torchao"].op, by_name["torchao"].version) == (">=", "0.16.0")
    assert (by_name["optimum"].op, by_name["optimum"].version) == (">=", "1.24.0")
    assert by_name["peft"].op == "==" and "pyyaml" in by_name  # base.txt is followed
    kaggle_default = {
        "torchao": "0.10.0", "optimum": "1.23.0", "peft": "0.21.2", "gptqmodel": None,
    }  # fmt: skip

    def version_of(name: str) -> str | None:
        return kaggle_default.get(name, "99.0")

    problems, lines = kaggle.check_versions(pins, quantization=False, version_of=version_of)
    assert any("torchao 0.10.0" in p and "pip uninstall -y torchao" in p for p in problems)
    assert any(p.startswith("optimum 1.23.0") for p in problems)
    assert not any("gptqmodel" in p for p in problems)  # only quantization cards need it
    quant, _ = kaggle.check_versions(pins, quantization=True, version_of=version_of)
    assert any("gptqmodel is not installed" in p for p in quant)
    # gptqmodel imports a class that tokenicer 0.0.31 dropped: pinned, for quantized cards only
    assert by_name["tokenicer"] == kaggle.Pin("tokenicer", "==", "0.0.23")
    assert any(p.startswith("tokenicer 99.0") for p in quant)
    assert not any("tokenicer" in p for p in problems)
    assert kaggle.satisfied("2.11.0+cu128", kaggle.Pin("torch", ">=", "2.8"))
    assert kaggle.check_gpus(2, 1) and not kaggle.check_gpus(1, 2) and not kaggle.check_gpus(0, 0)


def test_a_quantization_card_tries_the_kernel_import_before_its_first_step() -> None:
    """E4's final session trained, then stage 06 failed on ``from tokenicer import Tokenicer``."""
    from types import SimpleNamespace

    seen: list[list[str]] = []

    def fails(command, **kwargs):  # noqa: ANN001, ANN003
        seen.append(command)
        err = "Traceback\nImportError: cannot import name 'Tokenicer' from 'tokenicer'\n"
        return SimpleNamespace(returncode=1, stderr=err)

    (problem,) = kaggle.check_quantization_imports(fails)
    assert "cannot import name 'Tokenicer'" in problem and "Tokenicer" in seen[0][-1]
    assert not kaggle.check_quantization_imports(lambda *a, **k: SimpleNamespace(returncode=0))


def test_kvasir_seg_is_found_below_the_attached_dataset(tmp_path: Path) -> None:
    seg = tmp_path / "input" / "kvasir-seg" / "Kvasir-SEG"
    for name in ("images", "masks"):
        (seg / name).mkdir(parents=True)
        (seg / name / "a.jpg").write_bytes(b"x")
    counts = kaggle.copy_kvasir_seg(tmp_path / "input", tmp_path / "data")
    assert counts == {"images": 1, "masks": 1}
    assert (tmp_path / "data" / "kvasir_seg" / "masks" / "a.jpg").is_file()
    with pytest.raises(FileExistsError):
        kaggle.copy_kvasir_seg(tmp_path / "input", tmp_path / "data")


def test_the_generic_notebook_takes_the_card_and_seed_in_its_first_cell() -> None:
    notebook = json.loads((REPO / "notebooks" / "run_card.ipynb").read_text())
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code[0].lstrip().startswith("# ---- fill in")
    assert 'CARD = "RC-E2"' in code[0] and "SEED = 0" in code[0] and "FROM = []" in code[0]
    assert "scripts/run_card.py" in code[-1]
    assert notebook["nbformat"] == 4


def test_a_later_session_runs_only_what_is_left_when_the_adapter_is_attached(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path / "work")
    adapter = Path(config["paths"]["checkpoint_root"]) / "E1" / "seed2" / "adapter"
    adapter.mkdir(parents=True)  # attached from the first session's hand-off
    session = runner_mod.Session(build_plan("RC-E1", 2), tmp_path / "work", "now")
    calls: list[str] = []
    runner_mod.run_steps(
        session, config, {}, repo=tmp_path, data_root=None, handoffs=[],
        runner=lambda c, e, log: calls.append(c[1]) or 0,
    )  # fmt: skip
    assert [s.status for s in session.steps] == ["skipped", "ok", "ok"]
    assert calls == ["scripts/06_evaluate.py", "scripts/07_benchmark_efficiency.py"]


def test_every_runnable_card_says_what_to_attach_and_what_it_hands_off() -> None:
    header = "## 2b. Shared data, hand-offs and the unattended run"
    for card in RUNNABLE_CARDS:
        if card.startswith("RC-D1"):
            continue  # RC-D1 writes the shared data; its own sections 3 and 4 say how
        text = card_file(card, RUNS).read_text()
        assert header in text and "scripts/run_card.py --card" in text, card
        assert text.index(header) < text.index("## 3."), card
    d1 = card_file("RC-D1", RUNS).read_text()
    assert "prepare_data.py bundle" in d1 and "RC-D1-counts" in d1 and "Private" in d1
    assert "CC BY-NC 4.0" in d1 and "research and educational use" in d1
    for doc in ("schedule.md", "team_setup.md"):
        assert (REPO / "docs" / doc).is_file()
    schedule = (REPO / "docs" / "schedule.md").read_text()
    assert "seeds 0 Soheil, 1 Soheil (account 3), 2 Amir" in (RUNS / "README.md").read_text()
    assert "estimate" in schedule and "unknown until RC-E0b times its first 100 answers" in schedule


def test_rc_g2_runs_in_sessions_with_only_and_one_handoff_per_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    full = build_plan("RC-G2")
    assert [h.name for h in full.handoffs] == [
        "G2_B2_seed0_pruned_E5_magnitude", "G2_B2_seed0_pruned_E5_activation",
        "G2_B2_seed0_pruned_E5_taylor", "G2_B2_seed0_pruned_E6", "G2_B2_seed0_pruned_E7",
        "G2_B2_seed0_pruned_E5R", "G2_B2_seed0_pruned_E7U",
    ]  # fmt: skip
    five = build_plan("RC-G2", only=["E7U", "E5R"])  # session 5 (amendment of 2026-11-17)
    assert [s.label for s in five.steps] == ["run E5R B2 seed0", "run E7U B2 seed0"]
    # a saved pruned model of a part is read (2026-11-18: resume runs do 06 and 07 only)
    items, _ = runner_mod.wanted_items(build_plan("RC-G2", only=["E5R"]), _config(tmp_path))
    assert ("checkpoint_root", "E5R/B2/seed0/pruned") in items
    assert ("checkpoint_root", "E7U/B2/seed0/pruned") not in items
    one = build_plan("RC-G2", only=["E5:activation", "E5:magnitude"])  # the card's order
    assert [s.label for s in one.steps] == [
        "run E5 magnitude B2 seed0",
        "run E5 activation B2 seed0",
    ]
    assert [n.label for n in one.needs] == [
        "E2 seed0 adapter", "teacher cache",  # a saved pruned model is read when attached
        "E5 magnitude B2 seed0 pruned (optional)", "E5 activation B2 seed0 pruned (optional)",
    ]  # fmt: skip
    scores = build_plan("RC-G2", only=["E7:scores"])
    assert [s.argv for s in scores.steps] == [
        ("scripts/04_score_pruning_units.py", "--exp", "E7", "--seed", "0")
    ]
    assert not scores.handoffs and [n.label for n in scores.needs] == ["E2 seed0 adapter"]
    monkeypatch.setattr(cards_mod, "_g2_scores_committed", lambda: False)
    with pytest.raises(CardError, match="run --only E7:scores first"):
        build_plan("RC-G2", only=["E7", "E7:check"])
    with pytest.raises(CardError, match="run --only E7:scores first"):
        build_plan("RC-G2", only=["E7U"])
    monkeypatch.setattr(cards_mod, "_g2_scores_committed", lambda: True)
    last = build_plan("RC-G2", only=["E7:check", "E7"])
    assert [s.label for s in last.steps] == ["run E7 B2 seed0", "first-order check E7 seed0"]
    assert [h.name for h in last.handoffs] == ["G2_B2_seed0_pruned_E7"]
    with pytest.raises(CardError, match="unknown choice"):
        build_plan("RC-G2", only=["E8"])
    with pytest.raises(CardError, match="--only takes 'benchmark'"):
        build_plan("RC-E3", 0, only=["E6"])
    done = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_card.py"), "--card", "RC-G2", "--only",
         "E5:taylor", "--only", "E6", "--dry-run", "--allow-blocked", "--out", str(tmp_path),
         "--data-root", "/kaggle/input/data", "--from", "/kaggle/input/cache"],
        capture_output=True, text=True, cwd=REPO, check=False, timeout=120,
    )  # fmt: skip
    assert "run E5 taylor B2 seed0" in done.stdout and "G2_B2_seed0_pruned_E6" in done.stdout
    assert "run E7" not in done.stdout


def test_quantization_cards_get_expandable_segments(tmp_path: Path) -> None:
    env = runner_mod.session_env(tmp_path, 2, {}, quantization=True)
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in runner_mod.session_env(tmp_path, 1, {})
    assert build_plan("RC-E9").quantization and not build_plan("RC-G2").quantization


@pytest.mark.parametrize("attached", [False, True])
def test_e9_reuses_the_quantized_handoff(tmp_path: Path, attached: bool) -> None:
    from medcompress.compression.quantization.ptq import MANIFEST_NAME, TENSORS_NAME
    from medcompress.utils.bundles import export_handoff, verify_bundle

    plan = build_plan("RC-E9")
    config = _config(tmp_path / "work")
    paths = []
    if attached:
        source = _config(tmp_path / "original")
        rel = "E9/nobudget/seed0/quantized"
        checkpoint = Path(source["paths"]["checkpoint_root"]) / rel
        checkpoint.mkdir(parents=True)
        (checkpoint / MANIFEST_NAME).write_text("{}", encoding="utf-8")
        (checkpoint / TENSORS_NAME).write_bytes(b"test")
        bundle = tmp_path / "E9_seed0_quantized"
        export_handoff(source, [("checkpoint_root", rel)], bundle, kind="quantized", meta={})
        paths, ignored = runner_mod.select_handoffs(plan, config, [bundle])
        assert paths == [bundle] and not ignored
        verify_bundle(bundle, kind="quantized")
        config["paths"]["checkpoint_root"] = str(bundle / "checkpoint_root")

    calls = []
    session = runner_mod.Session(plan, tmp_path / "work", "now")
    runner_mod.run_steps(
        session,
        config,
        {},
        repo=tmp_path,
        data_root=None,
        handoffs=paths,
        runner=lambda command, _env, _log: calls.append(command[1]) or 0,
    )
    assert session.ok
    assert session.steps[0].status == ("skipped" if attached else "ok")
    expected = ["scripts/06_evaluate.py", "scripts/07_benchmark_efficiency.py"]
    expected.extend(["scripts/06_evaluate.py"] * 2)
    assert calls == (expected if attached else ["scripts/03_quantize.py", *expected])


def test_the_benchmark_alone_runs_again_from_the_saved_hand_off() -> None:
    """2026-11-15: RC-E3 seed 0's and E9's peaks included the replaced fp16 weights; the timing
    pass alone runs again from the quantized hand-off, without quantizing or evaluating."""
    e3 = build_plan("RC-E3", 0, only=["benchmark"])
    assert [s.argv[0] for s in e3.steps] == ["scripts/07_benchmark_efficiency.py"] * 3
    assert [s.argv[s.argv.index("--variant") + 1] for s in e3.steps] == ["w4", "w8", "w8a8"]
    assert {(n.kind, n.run.label if n.run else None) for n in e3.needs} == {
        ("adapter", "E2 seed0"), ("quantized", "E3 w8 seed0"), ("quantized", "E3 w4 seed0"),
        ("quantized", "E3 w8a8 seed0"),
    }  # fmt: skip
    assert not e3.handoffs and e3.quantization and e3.tag == "RC-E3_seed0"
    e9 = build_plan("RC-E9", only=["benchmark"])
    assert [s.label for s in e9.steps] == ["benchmark E9 seed0"] and e9.gpus == 2
    assert {n.kind for n in e9.needs} == {"teacher_adapter", "quantized"} and e9.tag == "RC-E9"
    with pytest.raises(CardError, match="takes 'benchmark'"):
        build_plan("RC-E3", 0, only=["validation"])
    with pytest.raises(CardError, match="--only is for RC-G2"):
        build_plan("RC-E4", 0, only=["benchmark"])


def test_hand_off_names_carry_the_runs_of_a_chosen_subset() -> None:
    """2026-11-23: two sessions of RC-E5 (magnitude and activation; Taylor) both wrote
    ``E5_seed0_outcomes``. A session that runs a chosen subset now names its bundles by it;
    the full set keeps the plain name."""
    from medcompress.cards import build_plan

    def names(card: str, **kw: object) -> list[str]:
        return [h.name for h in build_plan(card, 0, **kw).handoffs]  # type: ignore[arg-type]

    assert names("RC-E5") == ["E5_seed0_pruned", "E5_seed0_outcomes"]
    assert names("RC-E5", variants=["magnitude", "activation"], budgets=["B2"]) == [
        "E5_seed0_magnitude_activation_B2_pruned",
        "E5_seed0_magnitude_activation_B2_outcomes",
    ]
    assert names("RC-E5", variants=["taylor"], budgets=["B2"]) == [
        "E5_seed0_taylor_B2_pruned",
        "E5_seed0_taylor_B2_outcomes",
    ]
    assert names("RC-E7", budgets=["B2"]) == ["E7_seed0_B2_pruned", "E7_seed0_B2_outcomes"]
    assert names("RC-E6", budgets=["B1", "B2", "B3"]) == ["E6_seed0_pruned", "E6_seed0_outcomes"]
    assert names("RC-E3", variants=["w4"]) == ["E3_seed0_w4_quantized", "E3_seed0_w4_outcomes"]
    assert names("RC-E8", budgets=["B1"])[1] == "E8_seed0_B1_outcomes"


def test_rc_r1_scores_e0_on_validation_first_while_its_operating_point_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E0's test reads its validation thresholds, which are not committed (2026-11-23)."""
    from medcompress import cards

    monkeypatch.setattr(cards, "e0_operating_point_committed", lambda: False)
    labels = [s.label for s in cards.build_plan("RC-R1").steps]
    assert labels[0] == "validation E0 (operating point)"
    assert labels[1:3] == ["test evaluation E0 seed0", "unfiltered test evaluation E0 seed0"]
    monkeypatch.setattr(cards, "e0_operating_point_committed", lambda: True)
    assert cards.build_plan("RC-R1").steps[0].label == "test evaluation E0 seed0"


def test_e4_pauses_on_the_session_limit_and_exports_its_resume_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-11-24: E4's training (about 7-14 h) runs in sessions of about 6 h. A stage that
    stopped on ``MEDCOMPRESS_STOP_AFTER_HOURS`` exits 8; the card stops as "paused", the resume
    state (beside E4's quantized model) is exported, and the next session attaches it."""
    from medcompress.cli import PAUSED_EXIT_CODE, run_stage
    from medcompress.config import RunContext
    from medcompress.handoffs import handoff_items
    from medcompress.utils.session import SessionPaused, stop_after_seconds

    def stage() -> None:
        raise SessionPaused("stopped after update 300 of 625")

    assert run_stage("02_train_student", stage) == PAUSED_EXIT_CODE == runner_mod.PAUSED
    monkeypatch.setenv("MEDCOMPRESS_STOP_AFTER_HOURS", "5.5")
    assert stop_after_seconds() == 5.5 * 3600
    monkeypatch.delenv("MEDCOMPRESS_STOP_AFTER_HOURS")
    assert stop_after_seconds() is None
    config = _config(tmp_path / "work")
    assert handoff_items("resume", config, RunContext("E4", seed=0)) == [
        ("checkpoint_root", "E4/nobudget/seed0/resume")
    ]  # where qakd keeps it
    assert handoff_items("resume", config, RunContext("E2", seed=0)) == [
        ("checkpoint_root", "E2/seed0/resume")
    ]
    plan = build_plan("RC-E4", 0)
    assert [h.name for h in plan.handoffs] == ["E4_seed0_quantized", "E4_seed0_outcomes",
                                               "E4_seed0_resume"]  # fmt: skip
    assert any(n.kind == "resume" and n.optional for n in plan.needs)
    session = runner_mod.Session(plan, tmp_path / "work", "now")
    runner_mod.run_steps(session, config, {}, repo=tmp_path, data_root=None, handoffs=[],
                         runner=lambda c, e, log: 8)  # fmt: skip
    assert [s.status for s in session.steps] == ["paused"] and not session.ok
    assert session.outcome.startswith("PAUSED: train E4 seed0")
    resume = Path(config["paths"]["checkpoint_root"]) / "E4" / "nobudget" / "seed0" / "resume"
    (resume / "step").mkdir(parents=True)
    (resume / "step" / "trainable.pt").write_bytes(b"x")
    runner_mod.export_handoffs(session, config)
    assert (tmp_path / "work" / "handoff" / "E4_seed0_resume").is_dir()


def test_rc_r1_runs_students_on_one_t4_and_a_resume_skips_what_is_done(tmp_path: Path) -> None:
    """2026-11-25: RC-R1 (2 GPUs) showed both T4s to E1's test, which split the tied 3B
    student. Students now see one T4, the teacher both; a resumed session skips a test whose
    results are committed and whose outcomes are attached."""
    plan = build_plan("RC-R1")
    gpus = {s.label: s.gpus for s in plan.steps}
    assert gpus["test evaluation E0 seed0"] is None and gpus["test evaluation E1 seed0"] == 1
    assert gpus["unfiltered test evaluation E2 seed0"] == 1 and plan.gpus == 2
    assert all(s.skip_if_tested is not None for s in plan.steps)
    assert any(n.kind == "outcomes" and n.optional and n.run.exp == "E0" for n in plan.needs)
    env = runner_mod.session_env(tmp_path, 2, base={})
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert runner_mod.step_gpu_env(env, 1)["CUDA_VISIBLE_DEVICES"] == "0"
    assert (
        runner_mod.step_gpu_env({"CUDA_VISIBLE_DEVICES": "1,0"}, 1)["CUDA_VISIBLE_DEVICES"] == "1"
    )
    assert runner_mod.step_gpu_env(env, None) is env
    config = _config(tmp_path / "work")
    repo = tmp_path / "repo"
    from medcompress.config import RunContext

    e0 = RunContext("E0", seed=0)
    files = (("metrics_test.csv", "outcomes_test.npz"),
             ("metrics_test_unfiltered.csv", "outcomes_test_unfiltered.npz"))  # fmt: skip
    for metrics, outcomes in files:
        committed = repo / e0.run_dir(config["paths"]["results_root"]) / metrics
        committed.parent.mkdir(parents=True, exist_ok=True)
        committed.write_text("x")
        attached = e0.run_dir(Path(config["paths"]["output_root"])) / outcomes
        attached.parent.mkdir(parents=True, exist_ok=True)
        attached.write_bytes(b"x")
    seen: list[tuple[str, str | None]] = []
    session = runner_mod.Session(plan, tmp_path / "work", "now")
    runner_mod.run_steps(
        session, config, {}, repo=repo, data_root=None, handoffs=[],
        runner=lambda c, e, log: seen.append((c[c.index("--exp") + 1],
                                              e.get("CUDA_VISIBLE_DEVICES"))) or 0,
    )  # fmt: skip
    statuses = [(s.label, s.status) for s in session.steps]
    assert [st for _l, st in statuses[:2]] == ["skipped"] * 2  # E0's tests: done and attached
    assert all(st == "ok" for _l, st in statuses[2:]) and len(seen) == len(statuses) - 2
    assert {exp for exp, _d in seen} <= {"E1", "E2"} and {d for _e, d in seen} == {"0"}
