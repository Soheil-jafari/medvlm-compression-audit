"""``scripts/compare_outputs.py``: names, shapes and hashes only, never a value."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_outputs.py"


def _module():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location("compare_outputs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args], cwd=repo,
                   check=True, capture_output=True)  # fmt: skip


def test_no_value_is_printed_and_a_change_is_seen_by_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _module()
    tables, summary = tmp_path / "paper" / "tables", tmp_path / "results" / "summary"
    tables.mkdir(parents=True)
    summary.mkdir(parents=True)
    numbers, frame = tables / "numbers.tex", summary / "by_arm.csv"
    numbers.write_bytes(b"\\newcommand{\\resSecret}{0.98765}\n")
    frame.write_bytes(b"experiment,mean\nE2,0.98765\nE7,0.12345\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "x")
    frame.write_bytes(frame.read_bytes().replace(b"\n", b"\r\n"))  # a Windows checkout
    numbers.write_bytes(b"\\newcommand{\\resSecret}{0.55555}\n")
    (tables / "new.tex").write_bytes(b"0.77777\n")
    paths = ["paper/tables", "results/summary"]
    assert module.main([*paths, "--against", "HEAD"], repo=tmp_path) == 0
    out = capsys.readouterr().out
    lines = {line.split(":")[0].split()[-1]: line for line in out.splitlines()}
    assert lines["paper/tables/numbers.tex"].startswith("DIFFERS")
    assert lines["results/summary/by_arm.csv"].startswith("same")
    assert lines["paper/tables/new.tex"].startswith("new")
    assert "2 rows; columns: experiment, mean" in lines["results/summary/by_arm.csv"]
    for hidden in ("0.98765", "0.12345", "0.55555", "0.77777", "resSecret", "E7"):
        assert hidden not in out
    assert module.main([*paths, "--against", "nothing"], repo=tmp_path) == 2
    assert module.main(["missing"], repo=tmp_path) == 2
