"""Cell PS3-save of the 2026-12-06 completion page: it compares PS3's two files with the dataset
that refused them, and saves a new version only when the dataset lacks one (2026-12-23)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "runs" / "SESSIONS_2026-12-06_seed0_completion.md"
FOLDER = "passes/fbr/probe_answers/E4/nobudget/seed0"
TEST, FULL = "probe_answers_test.npz", "probe_answers_test_unfiltered.npz"

# the real list_files on a stand-in client; `kaggle kernels output` writes the run's files
PRELUDE = """
import subprocess, sys
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0, "src")
import medcompress.utils.kaggle_dataset as kd
FOLDER, RUN, OLD, ME = {folder!r}, {run!r}, {old!r}, {me!r}
def put(root, files):
    for name, data in files.items():
        path = Path(root) / FOLDER / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
class Api:
    def dataset_list_files(self, ref, page_token=None, page_size=200):
        assert ref == "alexbd79/ex1-passes-acc3-e4"
        files = [NS(name=f"{{FOLDER}}/{{n}}", total_bytes=len(d)) for n, d in OLD.items()]
        return NS(dataset_files=files, next_page_token="", error_message="")
    def dataset_download_files(self, ref, path, quiet, unzip):
        put(path, OLD)
def call(cmd, **_):
    assert cmd[:4] == ["kaggle", "kernels", "output", "alexbd79/ps3/2"]
    put(cmd[cmd.index("-p") + 1], RUN)
    return 0
subprocess.call = call
kd.load_credentials = lambda: "x"
kd.kaggle_api = Api
kd.api_user = lambda api, given: ME
kd.check_login = lambda api: None
"""


def _cell() -> str:
    text = PAGE.read_text(encoding="utf-8").replace("\r\n", "\n")
    [cell] = [c for c in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL)
              if "TMP=/kaggle/temp/ps3" in c]  # fmt: skip
    return cell


BOTH = {TEST: b"answers", FULL: b"more answers"}


@pytest.mark.parametrize(
    ("run", "old", "me", "code", "says"),
    [
        (BOTH, BOTH, "alexbd79", 0, "SAME:"),
        (BOTH, {TEST: b"answers"}, "alexbd79", 3, "INCOMPLETE:"),
        (BOTH, {}, "alexbd79", 3, "INCOMPLETE:"),
        (BOTH, {**BOTH, FULL: b"MORE ANSWERS"}, "alexbd79", 1, "STOP: DIFFERENT"),
        ({TEST: b"answers"}, BOTH, "alexbd79", 1, "kept 1 of the 2 files"),
        (BOTH, BOTH, "soheiljafarifard", 1, "run it on alexbd79's"),
    ],
)
def test_the_cell_saves_only_what_the_dataset_lacks(
    run: dict, old: dict, me: str, code: int, says: str, tmp_path: Path
) -> None:
    found = re.search(r"<<'PY'\n(.*?)\nPY\n", _cell(), flags=re.DOTALL)
    assert found is not None
    script = PRELUDE.format(folder=FOLDER, run=run, old=old, me=me) + found[1]
    for name in ("run", "dataset"):
        (tmp_path / name).mkdir()
    done = subprocess.run(
        [sys.executable, "-c", script, "alexbd79/ps3/2", "ex1-passes-acc3-e4", str(tmp_path)],
        capture_output=True, text=True, cwd=REPO,
    )  # fmt: skip
    assert done.returncode == code, done.stderr
    assert says in done.stdout
    assert ("nothing" in done.stdout) == (code != 3)


def test_only_an_incomplete_dataset_reaches_the_save() -> None:
    cell = _cell()
    lines = cell.splitlines()
    guard = lines.index('[ "$CODE" = 3 ] || exit "$CODE"')
    assert lines[guard - 1] == "CODE=$?" and lines[guard - 2] == "PY"
    saves = [i for i, line in enumerate(lines) if "save_dataset.py --name" in line]
    assert saves == [guard + 1] and lines[saves[0]].endswith("--new-version")
    assert "^passes/fbr/probe_answers/E4/" in cell  # never passes.txt, which holds a test count
    assert "np.load" not in cell
