"""The session page of the post hoc additions (2026-12-27): its cells parse, each block runs the
right models with the datasets it attaches, nothing of PolypGen goes to account 3, and what one
session hands off is what the next one reads."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_cards import _config
from test_polypgen_cells import BASH, _cells

from medcompress import card_runner as runner_mod
from medcompress import cards as cards_mod
from medcompress.cards import Run, build_plan
from medcompress.compression import fbr_followup as fu
from medcompress.evaluation import post_hoc_analysis as pa
from medcompress.external_models import EXTERNAL_MODELS
from medcompress.post_hoc_models import POST_HOC_MODELS, QUANTIZED_SEEDS, RECIPE_MODELS
from medcompress.utils import bundles
from medcompress.utils.kaggle_dataset import SourceFile, check_slug, polypgen_kind

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "runs" / "SESSIONS_2026-12-27_post_hoc.md"
ROWS = "# ---- ROWS ----\n"
ROOTS = {"external_images": Path("/kaggle/input/pg"), "external_set": Path("/kaggle/input/set")}


def _parts() -> tuple[list[str], list[str]]:
    cells = _cells(PAGE)
    return [c for c in cells if ROWS in c], [c for c in cells if ROWS not in c]


def _session(block: str) -> tuple[str, list[str]]:
    found = re.search(r'^session (\S+) (?:\d+ )?"([^"]+)"$', block, flags=re.MULTILINE)
    assert found
    return found[1], found[2].split()


@pytest.mark.skipif(BASH is None, reason="no bash here")
def test_the_cells_parse_with_each_of_their_blocks() -> None:
    (account3, polypgen, cpu), blocks = _parts()
    assert len(blocks) == 6
    for cell, mine in ((account3, blocks[:1]), (polypgen, blocks[1:4]), (cpu, blocks[4:])):
        for block in mine:
            body = cell.replace(ROWS, block).removeprefix("%%bash\n")
            done = subprocess.run([BASH, "-n"], input=body, text=True, capture_output=True)
            assert done.returncode == 0, done.stderr


def test_account_3_gets_nothing_of_polypgen_and_the_others_are_soheils() -> None:
    (account3, polypgen, _), blocks = _parts()
    for text in (account3, blocks[0]):
        assert not re.search(r"polypgen|x2s-|ph-|external", text, flags=re.IGNORECASE)
    assert _session(blocks[0])[0] == "alexbd79"
    assert {_session(b)[0] for b in blocks[1:]} == {"soheiljafarifard"}
    assert blocks[0].startswith("export MEDCOMPRESS_SHARE_WITH=soheiljafarifard,stamir\n")
    for block in blocks[1:4]:  # outcomes on PolypGen: the other author only
        lines = block.splitlines()
        assert lines[0] == "export MEDCOMPRESS_SHARE_WITH=stamir" and lines[2] == "restore_release"
    assert "alexbd79" not in polypgen


def test_every_session_checks_first_and_holds_at_most_50_datasets() -> None:
    cells, blocks = _parts()
    for cell in cells:
        assert "scripts/check_session.py" in cell and "|| exit 1" in cell
    for block in blocks:
        _, datasets = _session(block)
        assert len(datasets) == len(set(datasets)) <= 50
        assert block.splitlines()[1].startswith("session ")
        names = {d.partition("/")[2] for d in datasets}
        for row in re.findall(r'^(?:e3|ph)_row \S+ \d+ "([^"]+)"', block, flags=re.MULTILINE):
            assert set(row.split()) <= names  # each row's inputs are attached


def test_each_post_hoc_model_runs_once_with_one_dataset_per_hand_off() -> None:
    _, blocks = _parts()
    rows = re.findall(r'^ph_row (\S+) (\d+) "([^"]+)" (\S+)$', "\n".join(blocks), re.MULTILINE)
    assert sorted(r[0] for r in rows) == sorted(m.key for m in POST_HOC_MODELS)
    for key, _seconds, datasets, slug in rows:
        assert check_slug(slug) == f"ph-{key.lower()}" and len(datasets.split()) == 2, key
        if "recipe" in key:
            assert datasets.split()[1] == "fbrf-" + key.replace("-B2", "").replace(
                "-recipe-s0", "-seed0").lower()  # fmt: skip
    ours = re.findall(r'^e3_row (\S+) \d+ "([^"]+)" (\S+) (\S+) (\d)$', blocks[0], re.MULTILINE)
    assert sorted(r[0] for r in ours) == sorted(m.key for m in QUANTIZED_SEEDS)
    for key, datasets, slug, variant, seed in ours:
        assert key == f"E3-{variant}-s{seed}" and check_slug(slug)
        assert datasets == f"e2-seed{seed}-adapter e3-seed0-handoff"
        assert f"alexbd79/{slug}" in blocks[3] and f"alexbd79/{slug}" in blocks[5]


def test_the_analysis_notebooks_attach_every_polypgen_outcome_they_read() -> None:
    _, blocks = _parts()
    for block, parts in ((blocks[4], ("cautious",)), (blocks[5], ("recipe", "seeds", "refit"))):
        assert block.splitlines()[2] == "analyses " + " ".join(parts)
        _, datasets = _session(block)
        names = {d.partition("/")[2] for d in datasets}
        runs = {m.run.context: "x2s-" + m.key.lower().replace("_", "-") for m in EXTERNAL_MODELS}
        wanted = set()
        for part in parts:
            for source in pa.PART_INPUTS[part][0]():
                mine = source.post_hoc
                wanted.add(runs[source.run] if mine is None else f"ph-{mine.key.lower()}")
        assert {n for n in names if n.startswith(("x2s-", "ph-"))} == wanted
        # analysis D joins sequence folders from the frozen set; nothing else is attached
        extra = {n for n in names if "polypgen" in n}
        assert extra == ({"polypgen-external-set"} if "refit" in parts else set())


# ------------------------------------------------------------------ one session to the next


def _write(config: dict, item: tuple[str, str], name: str) -> None:
    path = Path(config["paths"][item[0]]) / item[1] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * 16)


def _export(plan, root: Path, items: dict[str, list]) -> list[Path]:  # noqa: ANN001
    """Run the card's own export on stand-in files of its hand-offs."""
    config = _config(root)
    for handoff in plan.handoffs:
        for item in items[handoff.kind]:
            _write(config, item, "file.bin")
    session = runner_mod.Session(plan, root, "2026-12-27 09:00", commit="0" * 40)
    runner_mod.export_handoffs(session, config)
    assert session.unusual == []
    return [root / "handoff" / h.name for h in plan.handoffs]


def _attach(plan, root: Path, folders: list[Path]) -> list[str]:  # noqa: ANN001
    """The card's own selection, check and links; what is still missing."""
    config = _config(root)
    needed, _ = runner_mod.select_handoffs(plan, config, folders)
    runner_mod.attach_card_handoffs(plan, config, needed)
    return runner_mod.missing_needs(plan, config)


@pytest.fixture(autouse=True)
def _confirmed(monkeypatch: pytest.MonkeyPatch) -> None:
    amendment = cards_mod.post_hoc_runs() | {"confirmed": "test"}
    monkeypatch.setattr(cards_mod, "post_hoc_runs", lambda: amendment)


@pytest.fixture(autouse=True)
def _links_or_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows without the right to make symbolic links: a copy stands in for the link."""
    link = Path.symlink_to

    def link_or_copy(self: Path, target: Path, target_is_directory: bool = False) -> None:
        try:
            link(self, target, target_is_directory)
        except OSError:
            (shutil.copytree if Path(target).is_dir() else shutil.copy)(target, self)

    monkeypatch.setattr(Path, "symlink_to", link_or_copy)


def _adapter(root: Path, seed: int) -> Path:
    plan = cards_mod.CardPlan("RC-E2", "", 1, (), handoffs=(
        cards_mod.Handoff("adapter", (Run("E2", seed),), f"E2_seed{seed}_adapter"),))  # fmt: skip
    return _export(plan, root, {"adapter": [("checkpoint_root", f"E2/seed{seed}/adapter")]})[0]


@pytest.mark.parametrize("model", QUANTIZED_SEEDS, ids=lambda m: m.key)
def test_a_quantized_seed_goes_from_account_3_to_its_polypgen_session(
    model,
    tmp_path: Path,  # noqa: ANN001
) -> None:
    run = model.run
    adapter = _adapter(tmp_path / "e2", run.seed)
    of_seed0 = cards_mod.Handoff("quantized", (Run("E3", 0, variant=run.variant),), "E3_seed0")
    first = cards_mod.CardPlan("RC-E3", "", 1, (), handoffs=(of_seed0,))
    codes = f"E3/{run.variant}/nobudget/seed{{}}/quantized"
    seed0 = _export(first, tmp_path / "s0", {"quantized": [("checkpoint_root", codes.format(0))]})
    plan = build_plan("RC-E3", run.seed, variants=[run.variant])
    assert _attach(plan, tmp_path / "r1", [adapter, *seed0]) == []
    assert len(_attach(plan, tmp_path / "r2", [adapter])) == 1  # seed 0's manifest is needed
    made = _export(plan, tmp_path / "q", {
        "quantized": [("checkpoint_root", codes.format(run.seed))],
        "outcomes": list(model.outcomes("internal")),
    })  # fmt: skip
    files = [SourceFile(m.name, p.relative_to(m).as_posix(), p.stat().st_size)
             for m in made for p in m.rglob("*") if p.is_file()]  # fmt: skip
    assert polypgen_kind(f"e3-{run.variant}-seed{run.seed}-post-hoc", files) is None
    score = build_plan("RC-PH1", only=[model.key], **ROOTS)
    assert _attach(score, tmp_path / "r3", [adapter, *made]) == []
    assert len(_attach(score, tmp_path / "r4", [adapter, *seed0])) == 2  # not seed 0's


@pytest.mark.parametrize("model", RECIPE_MODELS, ids=lambda m: m.key)
def test_a_follow_up_dataset_is_what_its_polypgen_session_reads(
    model,
    tmp_path: Path,  # noqa: ANN001
) -> None:
    adapter = _adapter(tmp_path / "e2", 0)
    arm = model.run.context
    label = fu.followup_label(arm)
    config = _config(tmp_path / "f")
    items = [("checkpoint_root", f"{fu.SUBDIR}/{label}/seed0"),
             ("output_root", f"{fu.SUBDIR}/{label}/val")]  # fmt: skip
    for item in items:
        _write(config, item, "file.bin")
    folder = fu._export(config, arm, label, tmp_path / "h", f"FBRF_{label}_seed0_model", "adapter",
                        items, {})  # fmt: skip
    plan = build_plan("RC-PH1", only=[model.key], **ROOTS)
    assert _attach(plan, tmp_path / "r", [adapter, Path(folder)]) == []
    assert len(_attach(plan, tmp_path / "r2", [adapter])) == 1
    made = _export(plan, tmp_path / "x", {"outcomes": list(model.outcomes("external"))})
    files = [SourceFile(made[0].name, "file.bin", 1)]
    assert polypgen_kind(f"ph-{model.key.lower()}", files) == "outcomes"  # authors only, enforced
    assert bundles.read_bundle(made[0]).kind == "outcomes"
