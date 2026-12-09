"""Every Kaggle cell retries the clone three times, then stops clearly (P1, 2026-12-02)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DOCS = sorted((REPO / "docs" / "runs").glob("*.md")) + [REPO / "docs" / "team_setup.md"]
CLONE = (
    "git clone -q -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git"
)
STOP = "STOP: git clone failed 3 times"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_every_kaggle_clone_is_retried_and_stops(doc: Path) -> None:
    lines = doc.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if CLONE in line and "/kaggle/working" in "\n".join(lines[max(0, i - 3) : i + 1]):
            assert line.strip() == f"{CLONE} && break", (doc.name, i + 1)
            assert lines[i - 1].startswith("for TRY in 1 2 3; do"), (doc.name, i + 1)
            assert STOP in lines[i + 4] and "exit 1" in lines[i + 4], (doc.name, i + 1)


BASH = shutil.which("bash") or ""
# On Windows, System32's bash.exe starts WSL, not a shell for this script: use Git's bash or skip.
bash_missing = pytest.mark.skipif(
    not BASH or "system32" in BASH.lower(), reason="needs bash (Git's bash on Windows)"
)


def _guard_block() -> str:
    lines = (
        (REPO / "docs" / "runs" / "SESSIONS_2026-11-24_seed0_phase_b.md")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    start = lines.index("cd /kaggle/working && rm -rf medvlm-compression-audit")
    return "\n".join(lines[start + 1 : start + 7])


def _run(tmp_path: Path, fail_times: int) -> subprocess.CompletedProcess[str]:
    """The cell's guard with a stand-in `git` failing `fail_times` times, and no real sleep."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "git").write_text(
        "#!/bin/bash\n"
        'n=$(cat "$COUNT" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$COUNT"\n'
        f'if [ $n -le {fail_times} ]; then echo "fatal: ... error: 504" >&2; '
        "mkdir -p medvlm-compression-audit; exit 128; fi\n"
        "mkdir -p medvlm-compression-audit/.git\n"
    )
    (bin_dir / "sleep").write_text("#!/bin/bash\nexit 0\n")
    for tool in ("git", "sleep"):
        (bin_dir / tool).chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    script = (
        f"export PATH=\"$(cd '{bin_dir.as_posix()}' && pwd):$PATH\" "
        f"COUNT='{(tmp_path / 'count').as_posix()}'\n"
        f"cd '{work.as_posix()}'\n{_guard_block()}\necho REACHED\n"
    )
    return subprocess.run([BASH, "-c", script], capture_output=True, text=True)


@bash_missing
def test_the_guard_stops_after_three_failed_clones(tmp_path: Path) -> None:
    result = _run(tmp_path, fail_times=3)
    assert result.returncode == 1
    assert STOP in result.stdout and "REACHED" not in result.stdout
    assert (tmp_path / "count").read_text().strip() == "3"
    assert result.stdout.count("retrying in 30 s") == 2


@bash_missing
def test_the_guard_goes_on_after_a_retry(tmp_path: Path) -> None:
    result = _run(tmp_path, fail_times=1)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REACHED" in result.stdout and STOP not in result.stdout
    assert (tmp_path / "count").read_text().strip() == "2"
