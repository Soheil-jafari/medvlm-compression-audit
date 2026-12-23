"""The PolypGen cells of RC-X2 (sections 3b and 3c) and RC-X2S: shell syntax, and the sharing
rule of the permission of 2026-12-20 (RC-X2 section 6): every PolypGen save sets
``MEDCOMPRESS_SHARE_WITH=soheiljafarifard`` on its own line before it; no cell names account 3."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CARDS = (
    REPO / "docs" / "runs" / "RC-X2_external_test_other_centre.md",
    REPO / "docs" / "runs" / "RC-X2S_external_test_scoring.md",
)
SHARE_LINE = re.compile(r"^export MEDCOMPRESS_SHARE_WITH=soheiljafarifard(\s+#.*)?$")


def _cells(card: Path) -> list[str]:
    text = card.read_text(encoding="utf-8").replace("\r\n", "\n")
    return re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL)


def _polypgen_cells() -> list[str]:
    return [c for c in _cells(CARDS[0]) if c.startswith("%%bash")]


def test_the_three_polypgen_cells_are_there_and_private_in_their_set_up() -> None:
    cells = _polypgen_cells()
    assert len(cells) == 3  # the download, the freeze, the vision scan
    download, freeze, scan = cells
    assert "polypgen_download.py" in download and "--name polypgen-raw" in download
    assert "freeze --root" in freeze and "--name polypgen-external-set" in freeze
    assert "scan_vision_finite.py" in scan
    text = CARDS[0].read_text(encoding="utf-8")
    assert text.count("| Notebook | **private**") == 3


def test_every_polypgen_save_shares_with_soheil_only_on_its_own_line() -> None:
    saves = 0
    for card in CARDS:
        for cell in _cells(card):
            lines = [ln.strip() for ln in cell.splitlines()]
            assert not any("alexbd79" in ln for ln in lines), card.name  # account 3: never
            for i, line in enumerate(lines):
                if not re.search(r"python \S*save_dataset\.py", line):
                    continue
                saves += 1
                before = [ln for ln in lines[:i] if "MEDCOMPRESS_SHARE_WITH" in ln]
                assert before and SHARE_LINE.match(before[-1]), (card.name, line)
                assert "MEDCOMPRESS_SHARE_WITH" not in line  # its own line, not this one
    assert saves == 2  # polypgen-raw and polypgen-external-set


def test_the_vision_scan_saves_no_dataset_and_zips_the_hashed_list_only() -> None:
    scan = _polypgen_cells()[2]
    assert "save_dataset" not in scan and "MEDCOMPRESS_SHARE_WITH" not in scan
    assert '--out "$SCAN"' in scan and "SCAN=/kaggle/temp/" in scan  # the per-model scans
    copied = re.findall(r'^cp (.+) "\$OUT/"$', scan, flags=re.MULTILINE)
    assert copied == ["results/data/nonfinite_drop_external.csv"]


def _bash() -> str | None:
    """A bash that runs (on Windows ``bash`` may be a launcher of another system: Git's first)."""
    for candidate in ("C:/Program Files/Git/bin/bash.exe", shutil.which("bash")):
        if candidate and Path(candidate).is_file():
            done = subprocess.run([candidate, "-c", "echo ok"], capture_output=True, text=True)
            if done.stdout.strip() == "ok":
                return candidate
    return None


BASH = _bash()


@pytest.mark.skipif(BASH is None, reason="no bash here")
def test_the_cells_parse_as_bash() -> None:
    for cell in _polypgen_cells():  # the runnable cells (the others hold placeholders)
        body = cell.removeprefix("%%bash\n")
        done = subprocess.run([BASH, "-n"], input=body, text=True, capture_output=True)
        assert done.returncode == 0, done.stderr


# ------------------------------------------------------------ the scoring sessions (2026-12-23)

PAGE = REPO / "docs" / "runs" / "SESSIONS_2026-12-23_polypgen_scoring.md"


def _page_parts() -> tuple[str, list[str]]:
    """The scoring cell and the session blocks that replace its ``ROWS`` line."""
    cells = _cells(PAGE)
    [cell] = [c for c in cells if "# ---- ROWS (section 6) ----" in c]
    return cell, [c for c in cells if c.startswith("export MEDCOMPRESS_SHARE_WITH=")]


def test_the_scoring_page_runs_each_of_the_28_models_once_with_its_own_inputs() -> None:
    from medcompress.external_models import EXTERNAL_MODELS
    from medcompress.utils.kaggle_dataset import check_slug, polypgen_kind

    _, blocks = _page_parts()
    rows = [re.match(r'x2s_row (\S+) (\d+) "([^"]+)"$', line)
            for b in blocks for line in b.splitlines() if line.startswith("x2s_row")]  # fmt: skip
    assert all(rows) and [r[1] for r in rows if r].count("E2-s0") == 1
    keys = [r[1] for r in rows if r]
    assert sorted(keys) == sorted(m.key for m in EXTERNAL_MODELS) and len(keys) == 28
    needs = {m.key: len(m.needs) for m in EXTERNAL_MODELS}
    text = PAGE.read_text(encoding="utf-8")
    for row in rows:
        assert row is not None
        assert len(row[3].split()) == needs[row[1]], row[1]  # one dataset per hand-off it reads
        slug = "x2s-" + row[1].lower().replace("_", "-")
        assert check_slug(slug) and polypgen_kind(slug) is None and f"`{slug}`" in text


def test_the_scoring_page_shares_with_the_other_author_and_checks_first() -> None:
    cell, blocks = _page_parts()
    share = [re.match(r"export MEDCOMPRESS_SHARE_WITH=(\S+)", b)[1] for b in blocks]  # type: ignore[index]
    models = {who: sum(b.count("x2s_row") for b, s in zip(blocks, share, strict=True) if s == who)
              for who in set(share)}  # fmt: skip
    assert models == {"stamir": 14, "soheiljafarifard": 14}  # Soheil's account, Amir's account
    assert not any("alexbd79" in part for part in (cell, *blocks))  # account 3 runs none
    assert [b.count("first_checks") for b in blocks] == [1] + [0] * (len(blocks) - 1)
    lines = blocks[0].splitlines()
    assert lines[1] == "first_checks" and lines[2].startswith("x2s_row") and len(lines) == 3
    assert "scoring-checks" in cell and "MEDCOMPRESS_SHARE_WITH" not in cell


@pytest.mark.skipif(BASH is None, reason="no bash here")
def test_the_scoring_cell_parses_with_every_block_and_stops_when_a_check_fails(
    tmp_path: Path,
) -> None:
    cell, blocks = _page_parts()
    for block in blocks:
        body = cell.replace("# ---- ROWS (section 6) ----", block).removeprefix("%%bash\n")
        done = subprocess.run([BASH, "-n"], input=body, text=True, capture_output=True)
        assert done.returncode == 0, done.stderr
    # the cell's own first_checks with a stand-in for python: exit 6 ends the session before a row
    functions = "\n".join(
        line for line in cell.splitlines() if line.startswith(("note()", "hide()"))
    )
    checks = re.search(r"^first_checks\(\) \{.*?^\}", cell, flags=re.DOTALL | re.MULTILINE)
    assert checks is not None
    for code in (0, 6):
        script = "\n".join([
            f"SUMMARY=summary_{code}.txt; : > $SUMMARY; row_env() {{ :; }}",
            f'python() {{ echo "train: 2 of a/b_c.png pg-0123456789abcdef"; return {code}; }}',
            functions, checks[0], "first_checks", "echo ROWS RUN",
        ])  # fmt: skip
        done = subprocess.run([BASH], input=script, text=True, capture_output=True, cwd=tmp_path)
        assert done.returncode == code, done.stderr
        assert ("ROWS RUN" in done.stdout) == (code == 0)
        assert "pg-0" not in done.stdout and "b_c.png" not in done.stdout  # hidden
