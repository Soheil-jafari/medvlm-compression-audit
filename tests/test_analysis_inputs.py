"""The part of the attached datasets each CPU analysis reads (2026-12-25), and the page's cells."""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_polypgen_cells import BASH, _cells

from medcompress import analysis_inputs as ai
from medcompress.comparison_arms import COMPARED_ARMS
from medcompress.config import RunContext
from medcompress.external_models import EXTERNAL_MODELS
from medcompress.utils.bundles import write_bundle_manifest

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "runs" / "SESSIONS_2026-12-25_analyses.md"
TESTS = ai.INTERNAL_FILES
E7 = RunContext("E7", seed=0, budget="B2")


def _dataset(
    root: Path, slug: str, run: RunContext, files: tuple[str, ...], value: float = 0.0
) -> Path:
    """One dataset with one outcomes hand-off, as Kaggle mounts it."""
    folder = root / "datasets" / "someone" / slug / "handoff" / "bundle"
    rel = run.run_dir("").as_posix()
    target = folder / "output_root" / rel
    target.mkdir(parents=True)
    for name in files:
        np.savez(target / name, probe_margin=np.array([value]))
    items = [{"root": "output_root", "path": rel}]
    write_bundle_manifest(folder, kind="outcomes", meta={}, items=items, commit="abc")
    return folder


def _everything(root: Path) -> None:
    for i, (run, _) in enumerate(ai.comparison_runs()):
        _dataset(root, f"set-{i}", run, TESTS, float(i))


def _cli(argv: list[str]) -> int:
    path = REPO / "scripts" / "analysis_inputs.py"
    spec = importlib.util.spec_from_file_location("analysis_inputs_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main(argv)


def test_the_comparisons_need_every_arm_and_the_main_tiers_seeds() -> None:
    from medcompress.registry import TRAINING_SEEDS

    runs = [run for run, _ in ai.comparison_runs()]
    assert len(runs) == len(COMPARED_ARMS) + 6 == 34
    assert [r.seed for r in runs[:28]] == [0] * 28
    later = {(r.experiment_id, r.variant, r.budget): set() for r in runs[28:]}
    for run in runs[28:]:
        later[(run.experiment_id, run.variant, run.budget)].add(run.seed)
    assert set(later) == {("E2", None, None), ("E5", "magnitude", "B2"), ("E7", None, "B2")}
    assert all({0, *seeds} == set(TRAINING_SEEDS) for seeds in later.values())


def test_a_second_hand_off_of_a_run_without_its_tests_is_not_passed_on(tmp_path: Path) -> None:
    """Two hand-offs of one run cannot both be linked ("already exists here"): one with the
    validation outcomes only stays out, and so does a run the card does not compare."""
    _everything(tmp_path)
    val = _dataset(tmp_path, "e7-val-only", E7, ("outcomes.npz",))
    extra = _dataset(tmp_path, "e1", RunContext("E1", seed=0), TESTS)
    chosen = ai.comparison_handoffs(tmp_path)
    assert chosen.complete and len(chosen.folders) == 34
    assert val not in chosen.folders and extra not in chosen.folders


def test_a_missing_run_is_named_and_copies_that_differ_stop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _everything(tmp_path)
    index = [run for run, _ in ai.comparison_runs()].index(E7)
    again = _dataset(tmp_path, "z-copy", E7, TESTS, float(index))
    chosen = ai.comparison_handoffs(tmp_path)
    assert chosen.complete and again not in chosen.folders and len(chosen.notes) == 1
    assert _cli(["comparisons", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr()
    assert len(out.out.split()) == 34 and "34 of 34 runs found" in out.err
    _dataset(tmp_path, "z-other", E7, TESTS, 99.0)
    assert "E7/B2/seed0" in ai.comparison_handoffs(tmp_path).conflicts[0]
    assert _cli(["comparisons", "--root", str(tmp_path)]) == 5

    empty = ai.comparison_handoffs(tmp_path / "nothing")
    assert len(empty.missing) == 34 and "`e2-seed1-adapter`" in "\n".join(empty.missing)


def test_the_external_step_gets_the_28_models(tmp_path: Path) -> None:
    for model in EXTERNAL_MODELS:
        slug = "x2s-" + model.key.lower().replace("_", "-")
        _dataset(tmp_path, slug, model.run.context, ai.EXTERNAL_FILES)
    _dataset(tmp_path, "internal", E7, TESTS)
    chosen = ai.external_handoffs(tmp_path)
    assert chosen.complete and len(chosen.folders) == chosen.wanted == 28
    assert all("x2s-" in f.as_posix() for f in chosen.folders)


def test_the_exploratory_pass_reads_seed_0_and_nothing_of_polypgen(tmp_path: Path) -> None:
    _dataset(tmp_path, "e7", E7, TESTS)
    _dataset(tmp_path, "e7-seed1", RunContext("E7", seed=1, budget="B2"), TESTS)
    _dataset(tmp_path, "x2s-e7", E7, ai.EXTERNAL_FILES)
    passes = tmp_path / "datasets" / "someone" / "passes" / "rescored" / "E9" / "nobudget" / "seed0"
    passes.mkdir(parents=True)  # a passes dataset has no manifest
    np.savez(passes / "outcomes.npz", probe_margin=np.zeros(1))
    _dataset(tmp_path, "both", RunContext("E6", seed=0, budget="B2"), TESTS)
    mixed = tmp_path / "datasets" / "someone" / "both" / "more" / "E6" / "B2" / "seed2"
    mixed.mkdir(parents=True)
    np.savez(mixed / "outcomes_test.npz", probe_margin=np.zeros(1))
    waiting = ai.exploratory_roots(tmp_path)  # it runs once, with E5R and E7U (2026-12-25)
    assert [m.split(":")[0] for m in waiting.missing] == ["E5R/B2/seed0", "E7U/B2/seed0"]
    _dataset(tmp_path, "e5r", RunContext("E5R", seed=0, budget="B2"), TESTS[:1])
    assert "`stamir/e5r-b2-test-outcomes`" in ai.exploratory_roots(tmp_path).missing[0]
    for name in ("E5R", "E7U"):
        _dataset(tmp_path, f"{name.lower()}-both", RunContext(name, seed=0, budget="B2"), TESTS)
    chosen = ai.exploratory_roots(tmp_path)
    assert not chosen.missing
    assert len(chosen.conflicts) == 1 and "someone/both" in chosen.conflicts[0].replace("\\", "/")
    assert [f.name for f in chosen.folders] == ["e5r", "e5r-both", "e7", "e7u-both", "passes"]
    assert sorted(n.split(": ")[1] for n in chosen.notes) == ["left out (PolypGen)",
                                                              "left out (seed 1)",
                                                              "left out (seed 2)"]  # fmt: skip


# ------------------------------------------------------------------------------- the page


def _notebooks() -> tuple[str, str]:
    found = [c for c in _cells(PAGE) if "analysis_inputs.py" in c]
    assert len(found) == 2
    return found[0], found[1]


def test_the_page_attaches_every_dataset_the_comparisons_name() -> None:
    text = PAGE.read_text(encoding="utf-8")
    attach = text[text.index("## 3.") : text.index("**Time:**")]
    listed = set(re.findall(r"`([a-z0-9*-]+)`", attach))
    named = {
        slug
        for _, where in ai.comparison_runs()
        for slug in re.findall(r"`(?:stamir/)?([a-z0-9]+(?:-[a-z0-9]+)+)`", where)
    }
    assert len(named) == 27 and named <= listed
    assert {"e5r-b2-test-outcomes", "e7u-b2-test-outcomes"} <= listed
    recovered = {"e5-mag-act-b2-test-outcomes", "e5-tay-b2-test-outcomes", "e6-b2-test-outcomes",
                 "e7-b2-test-outcomes"}  # fmt: skip
    assert recovered <= listed  # the four whose arm list names a session, not a dataset


def test_the_cells_give_each_card_its_own_inputs_and_print_no_table() -> None:
    internal, polypgen = _notebooks()
    assert "card comparisons --card RC-C1" in internal and "card external" not in internal
    assert "card external --card RC-X2S --only compare" in polypgen
    gate = internal.index("for WHICH in comparisons exploratory; do")
    assert (
        gate < internal.index("for A in $RUN; do") and "exit 1" in internal[gate:].split("done")[0]
    )
    for cell in (internal, polypgen):
        assert "alexbd79" not in cell and "save_dataset" not in cell
        for line in cell.splitlines():  # the logs stay on Kaggle; the summary has names and counts
            if re.search(r"python scripts/(run_card|fbr_followup_analysis|explor)", line):
                assert '> "$R/log.txt" 2>&1' in line


@pytest.mark.skipif(BASH is None, reason="no bash here")
def test_the_cells_parse_as_bash() -> None:
    for cell in _cells(PAGE):
        body = cell.removeprefix("%%bash\n")
        done = subprocess.run([BASH, "-n"], input=body, text=True, capture_output=True)
        assert done.returncode == 0, done.stderr
