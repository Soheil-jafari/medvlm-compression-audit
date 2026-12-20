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
