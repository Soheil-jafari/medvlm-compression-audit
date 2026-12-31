"""The front page: its links and pictures exist; its rebuild command gives the committed files."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")
TEXT = re.sub(r"```.*?```", "", README, flags=re.DOTALL)
TARGETS = sorted(
    {*re.findall(r"\]\(([^)\s]+)\)", TEXT), *re.findall(r'(?:src|href)="([^"]+)"', TEXT)}
)
RELATIVE = [t for t in TARGETS if not re.match(r"https?://|#", t)]


def _anchor(heading: str) -> str:
    """The anchor GitHub gives to a heading."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("target", RELATIVE)
def test_relative_links_and_pictures_exist(target: str) -> None:
    path = REPO / target.split("#")[0]
    assert path.exists(), f"README.md points to {target}, which does not exist"
    tracked = ["git", "ls-files", "--", target.split("#")[0]]
    listed = subprocess.run(tracked, cwd=REPO, capture_output=True, text=True, check=False)
    if listed.returncode == 0:  # not a checkout: nothing to ask git
        assert listed.stdout.strip(), f"git does not track {target}"


def test_anchors_exist() -> None:
    headings = {_anchor(h) for h in re.findall(r"^#+ (.+)$", TEXT, flags=re.MULTILINE)}
    anchors = {t[1:] for t in TARGETS if t.startswith("#")}
    assert anchors and anchors <= headings, sorted(anchors - headings)


def test_the_rebuild_command_gives_the_committed_files(tmp_path: Path) -> None:
    """The README's command, writing to a new folder; only the line endings may differ."""
    command = "python paper/tmlr/scripts/build_values.py results paper/tables paper/tmlr"
    assert command in README
    arguments = [*command.split()[1:-1], str(tmp_path)]
    subprocess.run([sys.executable, *arguments], cwd=REPO, check=True, capture_output=True)
    built = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.tex"))
    paper = REPO / "paper" / "tmlr"
    committed = [Path("values.tex"), *(p.relative_to(paper) for p in paper.glob("tables/*.tex"))]
    assert built == sorted(committed)
    for name in built:
        fresh = (tmp_path / name).read_bytes().replace(b"\r\n", b"\n")
        assert fresh == (paper / name).read_bytes().replace(b"\r\n", b"\n"), f"{name} is stale"
