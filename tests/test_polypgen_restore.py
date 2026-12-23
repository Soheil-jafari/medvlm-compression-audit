"""The packed PolypGen release, restored for the scoring sessions (RC-X2S; synthetic files only)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from test_polypgen_download import _script

from medcompress.data import polypgen as pg

WRAP = "PolypGen2021_MultiCenterData_v3"
PREVIEW = f"{WRAP}/PolypGen2021_MultiCenterData_Concatenated/C1/secretname.jpg"
FILES = {
    f"{WRAP}/data_C1/images_C1/secretname.jpg": b"an image",
    f"{WRAP}/data_C1/masks_C1/secretname_mask.jpg": b"its mask",
    f"{WRAP}/notes with space.txt": b"",
    PREVIEW: b"a preview",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pack(path: Path, rows: list[tuple], schema: str = "path TEXT PRIMARY KEY") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute(f"CREATE TABLE files ({schema}, digest TEXT, content BLOB)")
    db.executemany("INSERT INTO files VALUES (?,?,?)", rows)
    db.commit()
    db.close()
    return path


def _release(tmp_path: Path, files: dict[str, bytes] | None = None) -> tuple[Path, dict, dict]:
    """The pack as the cell wrote it, the committed record of the original files, and the files
    with their receipt. ``files``: what the pack holds instead (the record stays the original's)."""
    receipt = pg.files_digest({PREVIEW: _sha(FILES[PREVIEW])})
    release = {"files": len(FILES), "bytes": sum(map(len, FILES.values())),
               "preview_sha256": receipt}  # fmt: skip
    held = {pg.PREVIEW_RECEIPT: receipt.encode(), **(FILES if files is None else files)}
    rows = [(name, _sha(data), data) for name, data in sorted(held.items())]
    results = tmp_path / "results"
    (results / "data").mkdir(parents=True, exist_ok=True)
    (results / pg.RELEASE_RECORD).write_text(json.dumps(release))
    return _pack(tmp_path / "in put" / pg.PACKED_FILE, rows), release, held


def test_the_restore_writes_every_file_and_digests_the_release(tmp_path: Path) -> None:
    packed, release, held = _release(tmp_path)
    before = packed.read_bytes()
    tree = pg.restore_release(packed, tmp_path / "raw", release)
    for name, data in held.items():
        assert (tmp_path / "raw" / name).read_bytes() == data
    # the digest: SHA-256 over the sorted (path, file SHA-256) pairs, as the previews' receipt
    pairs = json.dumps(sorted([n, _sha(d)] for n, d in held.items()), separators=(",", ":"))
    assert tree == {
        "files": 5,
        "bytes": sum(map(len, held.values())),
        "sha256": _sha(pairs.encode()),
    }
    assert packed.read_bytes() == before and len(list(packed.parent.iterdir())) == 1  # read only
    with pytest.raises(FileExistsError):  # never into a folder that is there
        pg.restore_release(packed, tmp_path / "raw", release)


@pytest.mark.parametrize("name", ["../out.jpg", "a/../../out.jpg", "/out.jpg", "a/../b.jpg"])
def test_a_path_that_leaves_the_folder_stops(tmp_path: Path, name: str) -> None:
    files = dict(FILES)
    files[name] = files.pop(PREVIEW)
    packed, release, _ = _release(tmp_path, files)
    with pytest.raises(pg.RestoreError, match="leaves the folder"):
        pg.restore_release(packed, tmp_path / "t" / "raw", release)
    assert not list(tmp_path.rglob("out.jpg"))


def test_a_changed_repeated_or_missing_file_stops_and_is_not_named(tmp_path: Path) -> None:
    packed, release, held = _release(tmp_path)
    rows = [(n, _sha(d), d) for n, d in sorted(held.items())]
    first = rows[1]
    cases = {
        "differs from its stored SHA-256": [(first[0], first[1], b"other"), *rows[:1], *rows[2:]],
        "write the same file": [first, *rows[:4]],
        "holds 4 files, not 5": rows[:4],
        "not a path and a file's bytes": [(first[0], first[1], "text"), *rows[:1], *rows[2:]],
    }
    for k, (message, entries) in enumerate(cases.items()):
        if message == "write the same file":
            entries = [first, first, *rows[2:]]
        pack = _pack(tmp_path / f"p{k}" / pg.PACKED_FILE, entries, schema="path TEXT")
        with pytest.raises(pg.RestoreError, match=message) as stop:
            pg.restore_release(pack, tmp_path / f"raw{k}", release)
        assert "secretname" not in str(stop.value)


def test_a_consistent_pack_of_other_content_stops_against_the_release_record(
    tmp_path: Path,
) -> None:
    """The stored digests agree with the content here; the committed record does not."""
    image = next(iter(FILES))
    for k, (files, message) in enumerate((
        ({**FILES, PREVIEW: b"A PREVIEW"}, "previews differ"),
        ({**FILES, image: b"an image, longer"}, "total size differs"),
    )):  # fmt: skip
        packed, release, _ = _release(tmp_path / str(k), files)
        with pytest.raises(pg.RestoreError, match=message):
            pg.restore_release(packed, tmp_path / f"raw{k}", release)
    packed, release, _ = _release(tmp_path / "receipt")
    with pytest.raises(pg.RestoreError, match="receipt is not the one"):
        pg.restore_release(packed, tmp_path / "raw9", {**release, "preview_sha256": "0" * 64})


def test_the_first_session_records_the_digest_and_later_ones_stop_on_another(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packed, _, _ = _release(tmp_path)
    results, record = tmp_path / "results", tmp_path / "tree.json"
    script = _script("polypgen")

    def call(out: str, *extra: str, pack: Path = packed) -> tuple[int, str, str]:
        code = script.main(["restore", "--packed", str(pack), "--out", out,
                            "--results-root", str(results), *extra])  # fmt: skip
        captured = capsys.readouterr()
        assert "secretname" not in captured.out + captured.err
        return code, captured.out, captured.err

    code, _, err = call(str(tmp_path / "r0"))  # a later session before the digest is committed
    assert code == 5 and "not committed yet" in err and not (tmp_path / "r0").exists()
    code, _, err = call("/kaggle/working/raw", "--record", str(record))
    assert code == 5 and "/kaggle/temp" in err and not record.exists()
    code, out, _ = call(str(tmp_path / "r1"), "--record", str(record))
    tree = json.loads(record.read_text())
    assert code == 0 and out.rstrip().endswith("RESTORE OK") and "first session" in out
    assert out.startswith("release restored: 5 files") and tree["sha256"] in out
    (results / pg.RELEASE_TREE).write_bytes(record.read_bytes())  # committed
    code, out, _ = call(str(tmp_path / "r2"))
    assert code == 0 and "(as committed)" in out
    # the same size and previews, a consistent pack, one image changed: only the digest sees it
    other, _, _ = _release(tmp_path / "other", {**FILES, next(iter(FILES)): b"AN IMAGE"})
    code, out, err = call(str(tmp_path / "r3"), pack=other)
    assert code == 5 and "not the release" in err and "RESTORE OK" not in out
    code, _, err = call(str(tmp_path / "r4"), pack=tmp_path / "secretname.sqlite")
    assert code == 5 and "the restore failed" in err
    code, _, err = call(str(tmp_path / "r1"))  # the folder is there already
    assert code == 5 and "FileExistsError" in err


def test_the_committed_release_record_holds_what_the_restore_reads() -> None:
    root = Path(__file__).resolve().parents[1] / "results"
    release = json.loads((root / pg.RELEASE_RECORD).read_text("utf-8"))
    assert release["files"] + 1 == 26920 and release["bytes"] == 3874764847
    assert len(release["preview_sha256"]) == 64
