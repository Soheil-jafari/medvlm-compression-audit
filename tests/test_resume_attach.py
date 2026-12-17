"""A ``resume`` hand-off attached by a card and read again by its steps (CPU; 2026-12-08).

E4 T2 (at b3947b1) stopped before training with exit code 5: ``run_card.py`` attached the
resume hand-off before step 1, which copies the state into ``<checkpoint root>/E4/nobudget/
seed0/resume`` (training writes into it), and stage 02, given the same hand-off with
``--from``, found the copy and refused it. A linked hand-off passes the second attach (the same
link); a copied one never could. Both attaches date from 2026-10-16, so no card had resumed
from an attached resume hand-off before.

Now the card copies the state once; the steps it starts (which get the card's tokens in
``VERIFIED_ENV``) verify and check the hand-off again but do not copy it. These tests run
``scripts/run_card.py`` itself with a runner that does what each step does first: load the
step's config and call ``cli.attach_inputs`` with the step's ``--from`` (exit code 5 on a failed
check). The teacher cache is placed in the session instead of attached, since the linked kinds
need symlinks (Windows here); the test that attaches it as a hand-off runs where symlinks work.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from medcompress import card_runner
from medcompress.card_runner import run_config
from medcompress.cards import Run, build_plan
from medcompress.config import experiment_config_path, load_config
from medcompress.handoffs import handoff_items
from medcompress.utils import bundles

REPO = Path(__file__).resolve().parents[1]
BASE = load_config("base.yaml")
E4 = Run("E4", 0)
ROOT_ENV = ("MEDCOMPRESS_CHECKPOINT_ROOT", "MEDCOMPRESS_CACHE_ROOT", "MEDCOMPRESS_OUTPUT_ROOT")


def _symlinks_work() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            (Path(tmp) / "b").symlink_to(Path(tmp), target_is_directory=True)
        except OSError:
            return False
    return True


def _writer(root: Path) -> dict:
    config = dict(BASE)
    config["paths"] = {
        name: str(root / name.removesuffix("_root"))
        for name in ("data_root", "cache_root", "checkpoint_root", "output_root", "results_root")
    }
    return config


def _handoff(tmp: Path, kind: str, run: Run | None, content: str) -> Path:
    """A hand-off as ``card_runner.export_handoffs`` writes it, from the run's own config."""
    config = _writer(tmp / "writer")
    context = run.context if run is not None else None
    for root, rel in handoff_items(kind, config, context):
        item = Path(config["paths"][root]) / rel
        item.mkdir(parents=True, exist_ok=True)
        (item / "progress.json").write_text(content)
    writer = run or Run("E0")
    meta = bundles.handoff_meta(
        run_config(writer, BASE),
        experiment=writer.exp,
        seed=None if run is None else run.seed,
    )
    items = handoff_items(kind, config, context)
    return bundles.export_handoff(config, items, tmp / "bundle", kind=kind, meta=meta).root


def _resume_path(out: Path) -> Path:
    return out / "checkpoints" / "E4" / "nobudget" / "seed0" / "resume"


def _quantized_path(out: Path) -> Path:
    return out / "checkpoints" / "E4" / "nobudget" / "seed0" / "quantized"


def _option(command: list[str], name: str) -> list[str]:
    return [command[i + 1] for i, token in enumerate(command[:-1]) if token == name]


class Steps:
    """Each step's own input check, then what the step does to the resume state."""

    def __init__(self, out: Path, training: str = "finish") -> None:
        self.out, self.training = out, training
        self.seen: list[tuple[str, int, str | None]] = []

    def __call__(self, command: list[str], env: dict, log: Path) -> int:
        from medcompress import cli

        script = Path(command[1]).name
        saved = dict(os.environ)
        os.environ.clear()
        os.environ.update(env)
        try:
            config = load_config(experiment_config_path(_option(command, "--exp")[-1]))
            cli.attach_inputs(config, None, [Path(p) for p in _option(command, "--from")])
        except SystemExit as exc:  # the step's own check failed (exit code 5)
            self.seen.append((script, int(exc.code), None))
            return int(exc.code)
        finally:
            os.environ.clear()
            os.environ.update(saved)
        resume = _resume_path(self.out)
        state = (resume / "progress.json").read_text() if resume.is_dir() else None
        self.seen.append((script, 0, state))
        if script != "02_train_student.py":
            return 0
        (resume / "progress.json").write_text("update 300")  # training saved its state
        if self.training == "pause":
            return card_runner.PAUSED
        shutil.rmtree(resume)  # qakd removes it once the model is saved
        _quantized_path(self.out).mkdir(parents=True)
        (_quantized_path(self.out) / "model.safetensors").write_bytes(b"w")
        return 0


def _run_card(tmp: Path, monkeypatch, handoffs: list[Path], steps: Steps | None) -> int:  # noqa: ANN001
    spec = importlib.util.spec_from_file_location("run_card_e4", REPO / "scripts" / "run_card.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "find_inputs", lambda args: None)  # no shared data here
    monkeypatch.setattr(module, "_environment", lambda session: [])  # no GPU here
    monkeypatch.setattr(module, "collect_results", lambda session, repo: None)  # not the repo
    real_run_steps = card_runner.run_steps

    def run_steps(session, config, env, **kwargs) -> None:  # noqa: ANN001, ANN003
        if steps is None:
            raise AssertionError("the card reached its steps")
        real_run_steps(session, config, env, runner=steps, **kwargs)

    monkeypatch.setattr(module, "run_steps", run_steps)
    for name in (*ROOT_ENV, bundles.VERIFIED_ENV):
        monkeypatch.delenv(name, raising=False)
    saved, cwd = dict(os.environ), Path.cwd()
    try:
        argv = ["--card", "RC-E4", "--seed", "0", "--out", str(tmp / "work"), "--allow-blocked"]
        for path in handoffs:
            argv += ["--from", str(path)]
        return module.main(argv)
    finally:
        os.environ.clear()
        os.environ.update(saved)
        os.chdir(cwd)


def _teacher_cache_in_session(out: Path) -> None:
    (out / "cache" / "teacher").mkdir(parents=True)


def test_rc_e4_with_a_resume_hand_off_reaches_training_and_its_tests(
    tmp_path: Path, monkeypatch
) -> None:  # noqa: ANN001
    """Through both attaches: the card's copy, then every step's check. Training finds the
    attached state, and the tests after it neither stop nor bring back the used state."""
    out = tmp_path / "work"
    resume = _handoff(tmp_path / "s1", "resume", E4, "update 150")
    _teacher_cache_in_session(out)
    steps = Steps(out)
    code = _run_card(tmp_path, monkeypatch, [resume], steps)
    assert [(script, code) for script, code, _ in steps.seen] == [
        ("02_train_student.py", 0),
        ("06_evaluate.py", 0),
        ("07_benchmark_efficiency.py", 0),
        ("06_evaluate.py", 0),
        ("06_evaluate.py", 0),
    ]
    assert steps.seen[0][2] == "update 150"  # training starts from the attached state
    assert all(state is None for _, _, state in steps.seen[1:])  # not copied back after use
    assert not _resume_path(out).exists()
    assert not (out / "handoff" / "E4_seed0_resume").exists()  # no stale resume exported
    assert (out / "handoff" / "E4_seed0_quantized").is_dir()
    assert code == 0
    assert (resume / "checkpoint_root" / "E4" / "nobudget" / "seed0" / "resume" /
            "progress.json").read_text() == "update 150"  # fmt: skip  # the dataset is untouched


def test_a_paused_session_exports_the_advanced_state_not_the_attached_one(
    tmp_path: Path, monkeypatch
) -> None:  # noqa: ANN001
    out = tmp_path / "work"
    resume = _handoff(tmp_path / "s1", "resume", E4, "update 150")
    _teacher_cache_in_session(out)
    steps = Steps(out, training="pause")
    assert _run_card(tmp_path, monkeypatch, [resume], steps) == card_runner.PAUSED
    assert [script for script, _, _ in steps.seen] == ["02_train_student.py"]
    exported = out / "handoff" / "E4_seed0_resume"
    assert (exported / "checkpoint_root" / "E4" / "nobudget" / "seed0" / "resume" /
            "progress.json").read_text() == "update 300"  # fmt: skip


@pytest.mark.parametrize("left", ["foreign", "stale"])
def test_a_directory_already_at_the_resume_path_stops_the_card(
    tmp_path: Path, monkeypatch, left: str
) -> None:  # noqa: ANN001
    """An unrelated folder, or an earlier session's state left in a persisted
    ``/kaggle/working``, is never overwritten: the card stops at its input check (exit 5)."""
    out = tmp_path / "work"
    resume = _handoff(tmp_path / "s1", "resume", E4, "update 150")
    _teacher_cache_in_session(out)
    there = _resume_path(out)
    there.mkdir(parents=True)
    content = "something else" if left == "foreign" else "update 450"
    (there / "progress.json").write_text(content)
    assert _run_card(tmp_path, monkeypatch, [resume], None) == card_runner.INPUT_CHECK_FAILED
    assert (there / "progress.json").read_text() == content
    report = next(out.glob("run_report_*.md")).read_text("utf-8")
    assert "already exists here" in report


def test_a_step_run_on_its_own_still_copies_and_still_refuses_what_is_there(
    tmp_path: Path,
) -> None:
    """Without the card's tokens (a stage script run by hand) nothing changed: the state is
    copied, and a second attach, or anything already there, stops the run."""
    resume = _handoff(tmp_path / "s1", "resume", E4, "update 150")
    config = _writer(tmp_path / "session")
    os.environ.pop(bundles.VERIFIED_ENV, None)
    bundles.attach_handoff(config, resume)
    copied = Path(config["paths"]["checkpoint_root"]) / "E4" / "nobudget" / "seed0" / "resume"
    assert (copied / "progress.json").read_text() == "update 150" and not copied.is_symlink()
    with pytest.raises(bundles.BundleError, match="already exists here"):
        bundles.attach_handoff(config, resume)


def test_the_card_token_does_not_excuse_a_linked_kind(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Linked kinds are unchanged: with the card's token set, a teacher cache path that holds
    anything but the same link still stops the step."""
    cache = _handoff(tmp_path / "e0b", "teacher_cache", None, "cache")
    monkeypatch.setenv(bundles.VERIFIED_ENV, bundles.verified_token(bundles.read_bundle(cache)))
    config = _writer(tmp_path / "session")
    (Path(config["paths"]["cache_root"]) / "teacher").mkdir(parents=True)
    with pytest.raises(bundles.BundleError, match="already exists here"):
        bundles.attach_handoff(config, cache)


@pytest.mark.skipif(not _symlinks_work(), reason="symlinks need privileges here (Kaggle: Linux)")
def test_rc_e4_with_the_teacher_cache_and_a_resume_hand_off_both_attached(
    tmp_path: Path, monkeypatch
) -> None:  # noqa: ANN001
    """T2's own inputs: the teacher cache (linked; each step finds the same link) and the
    resume state (copied once by the card)."""
    out = tmp_path / "work"
    resume = _handoff(tmp_path / "s1", "resume", E4, "update 150")
    cache = _handoff(tmp_path / "e0b", "teacher_cache", None, "cache")
    steps = Steps(out)
    assert _run_card(tmp_path, monkeypatch, [cache, resume], steps) == 0
    assert [code for _, code, _ in steps.seen] == [0] * 5
    assert steps.seen[0][2] == "update 150"
    assert (out / "cache" / "teacher").is_symlink()


def _quantized_content(tmp: Path) -> Path:
    """A complete ``E4_seed0_quantized`` hand-off (manifest and codes; contents are not read)."""
    from medcompress.compression.quantization.ptq import MANIFEST_NAME, TENSORS_NAME

    config = _writer(tmp / "writer")
    (root, rel), *_ = items = handoff_items("quantized", config, E4.context)
    folder = Path(config["paths"][root]) / rel
    folder.mkdir(parents=True)
    (folder / MANIFEST_NAME).write_text(json.dumps({"recipe": {"backend": "gptq"}}))
    (folder / TENSORS_NAME).write_bytes(b"codes")
    meta = bundles.handoff_meta(run_config(E4, BASE), experiment="E4", seed=0)
    return bundles.export_handoff(config, items, tmp / "bundle", kind="quantized", meta=meta).root


def test_rc_e4_with_its_trained_model_skips_the_training_and_needs_no_teacher_cache(
    tmp_path: Path,
) -> None:
    """The evaluation-only session (2026-12-17): validation, benchmark and both tests; without
    the model the teacher cache is still required and the training runs."""
    plan = build_plan("RC-E4", 0)
    config = _writer(tmp_path / "session")
    assert any("teacher cache" in m for m in card_runner.missing_needs(plan, config))
    saved = _quantized_content(tmp_path)
    root, rel = handoff_items("quantized", config, E4.context)[0]
    shutil.copytree(saved / root / rel, Path(config["paths"][root]) / rel)
    assert card_runner.missing_needs(plan, config) == []
    calls: list[list[str]] = []

    def runner(command, env, log) -> int:  # noqa: ANN001
        calls.append([Path(command[1]).name, *[a for a in command if a.startswith("evaluation.")]])
        return 0

    for rows, noted in (("", True), ("metric\ntrain_steps\n", False)):
        repo = tmp_path / f"repo{noted}"
        metrics = repo / E4.context.run_dir(config["paths"]["results_root"]) / "metrics.csv"
        metrics.parent.mkdir(parents=True, exist_ok=True)
        metrics.write_text(rows)
        session = card_runner.Session(plan, tmp_path / "out", "now")
        calls.clear()
        card_runner.run_steps(session, config, {}, repo=repo, data_root=None, handoffs=[],
                              runner=runner)  # fmt: skip
        assert calls == [["06_evaluate.py"], ["07_benchmark_efficiency.py"],
                         ["06_evaluate.py", "evaluation.split=test"],
                         ["06_evaluate.py", "evaluation.split=test_unfiltered"]]  # fmt: skip
        assert [s.status for s in session.steps] == ["skipped"] + ["ok"] * 4 and session.ok
        assert any("training rows" in u for u in session.unusual) is noted


@pytest.mark.skipif(not _symlinks_work(), reason="symlinks need privileges here (Kaggle: Linux)")
def test_the_evaluation_only_session_saves_the_outcomes_and_not_the_model_again(
    tmp_path: Path, monkeypatch
) -> None:  # noqa: ANN001
    out = tmp_path / "work"
    saved = _quantized_content(tmp_path)
    steps = Steps(out)
    outcomes = out / "outputs" / "E4" / "nobudget" / "seed0"
    outcomes.mkdir(parents=True)
    (outcomes / "outcomes_test.npz").write_bytes(b"o")
    assert _run_card(tmp_path, monkeypatch, [saved], steps) == 0
    assert [s for s, _, _ in steps.seen] == ["06_evaluate.py", "07_benchmark_efficiency.py",
                                             "06_evaluate.py", "06_evaluate.py"]  # fmt: skip
    made = {p.name for p in (out / "handoff").iterdir()}
    assert made == {"E4_seed0_outcomes"}
