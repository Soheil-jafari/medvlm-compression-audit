"""Which configs a card checks an attached hand-off against (CPU; 2026-12-06).

Z1 (RC-E10Q) stopped at the card's input check: the card compared E10's adapter, made with the
2B, against ``base.yaml``, which names the 3B, although every step of RC-E10Q resolves the 2B
and would have accepted it. The card now checks each hand-off against the config of every step
that reads it. These tests stay off the file links (``attach_handoff`` links with symlinks), so
they run on any machine: the manifests are real (written by ``export_handoff`` from the
writer's own config, as ``card_runner.export_handoffs`` writes them) and verified, then checked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from medcompress.card_runner import (
    reader_configs,
    run_config,
    select_handoffs,
    step_config_source,
)
from medcompress.cards import RUNNABLE_CARDS, CardError, Need, Run, build_plan
from medcompress.config import load_config
from medcompress.handoffs import handoff_items
from medcompress.utils import bundles

BASE = load_config("base.yaml")
REPO = Path(__file__).resolve().parents[1]
TWO_B = ("models/qwen3_vl_2b_student.yaml", "89644892e4d85e24eaac8bacfd4f463576704203")
THREE_B = ("models/qwen2_5_vl_3b_student.yaml", "66285546d2b821cf421d4f5eb2576359d3770cd3")
TEACHER_KINDS = ("teacher_cache", "teacher_adapter")


def _paths(root: Path) -> dict:
    config = dict(BASE)
    config["paths"] = {
        name: str(root / name.removesuffix("_root"))
        for name in ("data_root", "cache_root", "checkpoint_root", "output_root", "results_root")
    }
    return config


def _handoff(tmp: Path, kind: str, run: Run, *, recorded_by: Run | None = None,
             student: tuple[str, str] | None = None) -> Path:  # fmt: skip
    """A hand-off of ``run``'s ``kind`` as the card writes it: its items at ``run``'s place,
    its manifest recording ``recorded_by``'s config (default ``run``), or that config with
    another ``student`` (a wrong model under the right name)."""
    writer = recorded_by or run
    config = _paths(tmp / "writer")
    for root, rel in handoff_items(kind, config, run.context):
        item = Path(config["paths"][root]) / rel
        item.mkdir(parents=True, exist_ok=True)
        (item / "weights.bin").write_bytes(f"{kind} {run.label}".encode())
    meta = bundles.handoff_meta(
        run_config(writer, BASE), experiment=writer.exp, seed=writer.seed,
        budget=writer.budget, variant=writer.variant,
    )  # fmt: skip
    if student is not None:
        meta["compat"] = {**meta["compat"], "student": student[0], "student_revision": student[1]}
    items = handoff_items(kind, config, run.context)
    out = tmp / "input" / f"{kind}_{run.exp}_{writer.exp}_{student[0] if student else 'own'}"
    bundles.export_handoff(config, items, out, kind=kind, meta=meta)
    return out


def _check(path: Path, readers) -> None:  # noqa: ANN001
    bundle = bundles.verify_bundle(path)
    for name, config in readers:
        bundles.check_compat(bundle, config, reader=name)


# ------------------------------------------------------------------ RC-E10Q (Z1)


def test_rc_e10q_accepts_e10s_adapter_as_e10_recorded_it(tmp_path: Path) -> None:
    plan = build_plan("RC-E10Q")
    readers = reader_configs(plan)
    assert readers and all(name.startswith("E10Q") for name, _ in readers)
    adapter = _handoff(tmp_path, "adapter", Run("E10"))
    manifest = bundles.read_bundle(adapter).meta["compat"]
    assert (manifest["student"], manifest["student_revision"]) == TWO_B  # what Z1's held
    assert select_handoffs(plan, BASE, [adapter]) == ([adapter], [])
    _check(adapter, readers)
    # the check of b82fbf9, against base.yaml: Z1's message
    with pytest.raises(bundles.BundleError, match="student: 'models/qwen3_vl_2b_student.yaml' "
                       "there, 'models/qwen2_5_vl_3b_student.yaml' here"):  # fmt: skip
        _check(adapter, [(None, BASE)])


def test_rc_e10q_refuses_a_3b_adapter_in_e10s_place(tmp_path: Path) -> None:
    plan = build_plan("RC-E10Q")
    wrong = _handoff(tmp_path, "adapter", Run("E10"), student=THREE_B)
    # it holds E10's adapter item, so the card selects it and the check is what refuses it
    assert select_handoffs(plan, BASE, [wrong]) == ([wrong], [])
    with pytest.raises(bundles.BundleError, match=r"\(E10Q's config\): student: "):
        _check(wrong, reader_configs(plan))


def test_a_3b_card_refuses_a_2b_adapter_in_e2s_place(tmp_path: Path) -> None:
    plan = build_plan("RC-E3", 0)
    wrong = _handoff(tmp_path, "adapter", Run("E2", 0), student=TWO_B)
    assert select_handoffs(plan, BASE, [wrong]) == ([wrong], [])
    with pytest.raises(bundles.BundleError, match=r"\(E3's config\): student: "):
        _check(wrong, reader_configs(plan))
    _check(_handoff(tmp_path / "own", "adapter", Run("E2", 0)), reader_configs(plan))


def test_rc_e10_resumes_with_its_own_adapter_and_resume_state(tmp_path: Path) -> None:
    plan = build_plan("RC-E10")
    readers = reader_configs(plan)
    assert [name for name, _ in readers if " with " not in name] == ["E10"]  # --config, --exp
    for kind in ("adapter", "resume"):
        _check(_handoff(tmp_path / kind, kind, Run("E10")), readers)
        with pytest.raises(bundles.BundleError, match="student: "):
            _check(_handoff(tmp_path / f"{kind}3b", kind, Run("E10"), student=THREE_B), readers)


# ------------------------------------------------------------------ outcomes (RC-C1)


def test_outcomes_compare_the_student_with_the_writers_pinned_config(tmp_path: Path) -> None:
    """RC-C1 and ``09_compare_arms.py`` read every arm's outcomes under ``base.yaml``; E10's and
    E10Q's (the 2B) pass, a record whose student is not its run's is refused either way."""
    readers = reader_configs(build_plan("RC-C1"))
    assert [name for name, _ in readers] == ["base.yaml"]
    for exp in ("E10", "E10Q", "E2", "E7"):
        run = Run(exp, 0, "B2") if exp == "E7" else Run(exp, 0)
        _check(_handoff(tmp_path / exp, "outcomes", run), readers)
    with pytest.raises(bundles.BundleError, match="E10's pinned config.*student: "):
        _check(_handoff(tmp_path / "e10x", "outcomes", Run("E10"), student=THREE_B), readers)
    with pytest.raises(bundles.BundleError, match="E2's pinned config.*student: "):
        _check(_handoff(tmp_path / "e2x", "outcomes", Run("E2", 0), student=TWO_B), readers)
    # every other setting is still the reader's
    other = dict(BASE, inputs={**BASE["inputs"], "image_longest_side": 448})
    with pytest.raises(bundles.BundleError, match="image_longest_side: 672 there, 448 here"):
        _check(_handoff(tmp_path / "side", "outcomes", Run("E10")), [("other", other)])


def test_outcomes_of_an_unknown_run_stop_instead_of_passing(tmp_path: Path) -> None:
    root = tmp_path / "odd"
    (root / "output_root" / "X").mkdir(parents=True)
    (root / "output_root" / "X" / "outcomes_val.npz").write_bytes(b"x")
    bundles.write_bundle_manifest(
        root, kind="outcomes", items=[{"root": "output_root", "path": "X"}], commit="0" * 40,
        meta={"experiment": "E99", "compat": {"student": TWO_B[0]}},
    )  # fmt: skip
    with pytest.raises(bundles.BundleError, match="the config of E99.*cannot be read"):
        _check(root, [(None, BASE)])


# ------------------------------------------------------------------ every card


def _plan(card: str):  # noqa: ANN202
    for seed in (None, 0):
        try:
            return build_plan(card, seed)
        except CardError:
            continue
    return None


def _reads(plan) -> list[Need]:  # noqa: ANN001
    """The hand-offs a plan reads by run (as ``card_runner.wanted_items`` collects them)."""
    needs = list(plan.needs)
    for step in plan.steps:
        if step.skip_if_present is not None:
            needs.append(step.skip_if_present)
            if step.skip_if_present.kind == "adapter" and step.skip_if_present.run is not None:
                needs.append(Need("resume", step.skip_if_present.run))
        if step.skip_if_pruned is not None:
            needs.append(Need("pruned", step.skip_if_pruned))
    return [n for n in needs if not n.text]


CARDS = [card for card in RUNNABLE_CARDS if (plan := _plan(card)) and _reads(plan)]


def test_the_card_list_covers_every_card_that_reads_hand_offs() -> None:
    assert {"RC-E10", "RC-E10Q", "RC-E8", "RC-A1", "RC-A5", "RC-R1", "RC-E9"} <= set(CARDS)


@pytest.mark.parametrize("card", CARDS)
def test_each_card_accepts_what_its_writers_record_and_refuses_the_other_student(
    card: str, tmp_path: Path
) -> None:
    plan = _plan(card)
    readers = reader_configs(plan)
    for i, need in enumerate(_reads(plan)):
        writer = need.run or Run("E0")  # the teacher's hand-offs are E0's
        good = _handoff(tmp_path / f"{i}", need.kind, writer)
        _check(good, readers)
        teacher = need.kind in TEACHER_KINDS or writer.exp in bundles.TEACHER_EXPERIMENTS
        if teacher:
            continue  # the teacher's hand-offs do not compare the student (2026-11-07)
        own = run_config(writer, BASE)
        other = THREE_B if bundles.compat_values(own)["student"] == TWO_B[0] else TWO_B
        bad = _handoff(tmp_path / f"{i}x", need.kind, writer, student=other)
        with pytest.raises(bundles.BundleError, match="student: "):
            _check(bad, readers)


@pytest.mark.parametrize("card", [c for c in CARDS if c not in ("RC-E10", "RC-E10Q", "RC-E9")])
def test_the_3b_cards_check_the_student_as_before(card: str) -> None:
    """Every config the 3B cards' steps read names base.yaml's student, so their check of the
    student is the one of b82fbf9 (E9's steps name the teacher; its hand-offs are the
    teacher's, which do not compare the student)."""
    base = bundles.compat_values(BASE)
    for name, config in reader_configs(_plan(card)):
        ours = bundles.compat_values(config)
        assert (ours["student"], ours["student_revision"]) == THREE_B, name
        assert (base["student"], base["student_revision"]) == THREE_B


def test_a_steps_config_is_the_one_its_script_resolves() -> None:
    from medcompress.cards import Step

    assert (
        step_config_source(Step("x", ("scripts/a.py", "--config", "experiments/E10.yaml")))[0]
        == "experiments/E10.yaml"
    )
    path, overrides = step_config_source(
        Step("x", ("scripts/06_evaluate.py", "--exp", "E10Q", "-o", "evaluation.split=test"))
    )
    assert Path(path).name == "E10Q.yaml" and overrides == ("evaluation.split=test",)
    assert step_config_source(Step("x", ("scripts/09_compare_arms.py",))) == ("base.yaml", ())


def test_the_cards_own_attach_uses_the_steps_configs(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """``attach_card_handoffs`` is what ``run_card.py`` calls before step 1: Z1's inputs pass
    and are linked; a 3B adapter under E10's name stops it. The links are copies here, so the
    test runs where symlinks need rights (Windows)."""
    import shutil

    from medcompress.card_runner import attach_card_handoffs

    def copy(self: Path, source: Path, target_is_directory: bool = False) -> None:
        (shutil.copytree if target_is_directory else shutil.copy)(source, self)

    monkeypatch.setattr(Path, "symlink_to", copy)
    plan = build_plan("RC-E10Q")
    session = _paths(tmp_path / "session")
    adapter = _handoff(tmp_path, "adapter", Run("E10"))
    (made,) = attach_card_handoffs(plan, session, [adapter])
    assert made.label == "E10 seed 0 adapter"
    root, rel = handoff_items("adapter", session, Run("E10").context)[0]
    assert (Path(session["paths"][root]) / rel / "weights.bin").is_file()
    wrong = _handoff(tmp_path / "wrong", "adapter", Run("E10"), student=THREE_B)
    with pytest.raises(bundles.BundleError, match=r"\(E10Q's config\): student: "):
        attach_card_handoffs(plan, _paths(tmp_path / "other"), [wrong])


@pytest.mark.parametrize("student", [None, THREE_B])
def test_run_card_checks_z1s_inputs_before_step_1(tmp_path: Path, monkeypatch, student) -> None:  # noqa: ANN001
    """``run_card.py`` itself, up to its input check: a 3B adapter under E10's name stops the
    card with exit code 5 (the code Z1 got for the right adapter at b82fbf9). The right adapter
    passes the check; the card then goes on to step 1, which is stopped here (no GPU)."""
    import importlib.util
    import os
    import shutil

    from medcompress import card_runner

    def copy(self: Path, source: Path, target_is_directory: bool = False) -> None:
        (shutil.copytree if target_is_directory else shutil.copy)(source, self)

    monkeypatch.setattr(Path, "symlink_to", copy)
    spec = importlib.util.spec_from_file_location("run_card_z1", REPO / "scripts" / "run_card.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "find_inputs", lambda args: None)  # no shared data here
    monkeypatch.setattr(module, "_environment", lambda session: [])  # no GPU here
    reached: list[str] = []

    def no_steps(session, *args, **kwargs) -> None:  # noqa: ANN001, ANN002, ANN003
        reached.append("steps")
        raise SystemExit(0)

    monkeypatch.setattr(card_runner, "run_steps", no_steps)
    monkeypatch.setattr(module, "run_steps", no_steps, raising=False)
    adapter = _handoff(tmp_path / "in", "adapter", Run("E10"), student=student)
    saved, cwd = dict(os.environ), Path.cwd()
    try:
        argv = ["--card", "RC-E10Q", "--out", str(tmp_path / "work"), "--from", str(adapter),
                "--allow-blocked"]  # fmt: skip
        if student is None:
            with pytest.raises(SystemExit):
                module.main(argv)
            assert reached == ["steps"]
        else:
            assert module.main(argv) == 5 and reached == []
            report = next((tmp_path / "work").glob("run_report_*.md")).read_text("utf-8")
            assert "E10Q's config" in report and "student" in report
    finally:
        os.environ.clear()
        os.environ.update(saved)
        os.chdir(cwd)
