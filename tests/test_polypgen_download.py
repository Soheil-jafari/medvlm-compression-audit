"""RC-X2 part A's download and layout check (synthetic release, a fake Synapse client)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from medcompress.data import polypgen as pg

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name: str):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _image(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(path)


def _mask(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((16, 16), 255, dtype=np.uint8)).save(path)


def _release(root: Path, *, published_names: bool = False) -> None:
    """A release the loader reads correctly; ``published_names``: the folders of the release's
    Synapse page (no centre in a sequence's path, ``seq<k>`` and ``seq<k>_neg``, the folders of
    drawn boxes and of the positive images gathered again)."""
    for k in range(1, 7):
        _image(root / f"data_C{k}" / f"images_C{k}" / f"secretname{k}.jpg", k)
        _mask(root / f"data_C{k}" / f"masks_C{k}" / f"secretname{k}_mask.jpg")
    centre = "" if published_names else "_C2"
    video = root / "sequenceData"
    for k in (1, 2):
        _image(video / "positive" / f"seq{k}" / f"images_seq{k}{centre}" / "f.jpg", 10 + k)
        _mask(video / "positive" / f"seq{k}" / f"masks_seq{k}{centre}" / "f.jpg")
        name = f"seq{k}_neg" if published_names else f"seq{k + 20}{centre}"
        _image(video / "negativeOnly" / name / "f.jpg", 20 + k)
    if published_names:
        _image(root / "data_C1" / "bbox_image_C1" / "secretname1.jpg", 99)
        _image(root / "imagesAll_positive" / "secretname1.jpg", 1)
        _image(root / "imagesAll_positive" / "secret_C4_f.jpg", 11)  # seq1's frame, named by centre


def test_a_release_that_fits_passes_and_gives_an_images_only_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _release(tmp_path / "raw")
    links = tmp_path / "links"
    argv = ["layout", "--root", str(tmp_path / "raw"), "--link-images", str(links)]
    assert _script("polypgen").main(argv) == 0
    out = capsys.readouterr().out
    assert "LAYOUT OK" in out and "data_C#/images_C#/*.jpg: 6" in out
    assert "secretname" not in out  # no file name
    assert len(list(links.iterdir())) == 10  # 6 single frames, 4 of sequences; no mask
    assert all(p.name.startswith("pg-") and p.is_file() for p in links.iterdir())


def test_the_published_folders_are_read_and_unknown_centres_are_a_recorded_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second copies are counted, not read; without the authors' map a sequence the release's
    own files name gets that centre (seq1 by a gathered copy's name, seq2 by a CSV line; reading
    of 2026-12-20), the others are of unknown centre, recorded and not a stop, and seq1 and
    seq1_neg are two clusters (amendment of 2026-12-18, the branch without a map)."""
    raw = tmp_path / "raw"
    _release(raw, published_names=True)
    (raw / "data_C6" / "dataDetails_EndoCV2021_csv").mkdir()
    (raw / "data_C6" / "dataDetails_EndoCV2021_csv" / "d.csv").write_text(
        "imageName,Centre\nsecretname_seq2.jpg,C2\nsecretname1.jpg,C1\n"
    )
    links = tmp_path / "links"
    script = _script("polypgen")
    argv = ["layout", "--root", str(raw), "--link-images", str(links)]
    assert script.main(argv) == 0
    out = capsys.readouterr().out
    assert len(list(links.iterdir())) == 10  # as many as without the copies
    assert "clusters join" not in out  # seq1 and seq1_neg: two clusters
    assert "1 files are second copies (drawn boxes)" in out
    assert "2 files are second copies (gathered)" in out
    assert "paths: 0 of 4 sequences tied to one centre" in out
    assert "names of the gathered copies: 1 of 4 sequences tied to one centre, 0 to several" in out
    assert "a .csv in dataDetails_EndoCV2021_csv: 3 lines, 1 with a sequence and a centre" in out
    assert "columns: imageName, Centre" in out
    assert "frames per sequence: seq1 1, seq2 1, seq1_neg 1, seq2_neg 1" in out
    assert "negative sequences by Figure 7's colours (2 of 2 shown)" in out
    assert "C4 2 of 1566" in out
    assert "2 of 2 positive and 0 of 2 negative sequences get a centre; 0 conflicts" in out
    assert "the centre comes from: documents 1, gathered copies 1" in out
    assert "frames given a centre: C2 1, C4 1" in out
    assert "centres: release-internal" in out
    assert "CENTRE UNKNOWN (recorded, not a stop): 2 images in 2 sequence folders" in out
    assert out.rstrip().endswith("LAYOUT OK") and "secret" not in out  # cell 1 reads the last line
    assert script.main(["describe", "--root", str(raw), "--results-root", str(tmp_path)]) == 0
    described = (tmp_path / "data" / "polypgen_describe.csv").read_text()
    assert "polypgen:images:unknown,2" in described.replace(".0", "")
    assert "polypgen:sequences:unknown,2" in described.replace(".0", "")  # seq1_neg, seq2_neg
    private = tmp_path / "private"
    private.mkdir()
    (private / "polypgen_removed.json").write_text("[]")
    frozen = ["freeze", "--root", str(raw), "--private-dir", str(private),
              "--results-root", str(tmp_path / "res")]  # fmt: skip
    assert script.main(frozen) == 0
    record = json.loads((tmp_path / "res" / pg.FROZEN_RECORD).read_text())
    centres = record["centres"]
    assert centres["branch"] == "release-internal" and centres["map"] is None
    assert centres["unknown_centre"] == {"images": 2, "clusters": 2}
    assert centres["release"]["sequences"] == {"seq1": "C4", "seq2": "C2"}
    rows = pg.read_set(private)
    assert {r["centre"] for r in rows if r["sequence"]} == {pg.UNKNOWN_CENTRE, "C2", "C4"}
    assert {r["centre"] for r in rows if not r["sequence"]} == set(pg.CENTRES)


def _centre_map(path: Path, **fields: object) -> Path:
    data = {
        "source": "the authors' answer of 2027-01-05",
        "centres": {"seq1": "C4", "seq2": "C2", "seq1_neg": "C4", "seq2_neg": "C1"},
        **fields,
    }
    path.write_text(json.dumps(data))
    return path


def test_the_authors_map_gives_the_sequences_their_centres_and_is_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Amendment of 2026-12-18, the branch with a map: its centres, its videos, its source."""
    raw = tmp_path / "raw"
    _release(raw, published_names=True)
    script = _script("polypgen")
    mapped = _centre_map(tmp_path / "map.json", same_video=[["seq1", "seq1_neg"]])
    assert script.main(["layout", "--root", str(raw), "--centre-map", str(mapped)]) == 0
    out = capsys.readouterr().out
    assert "centres: the authors map, the authors' answer of 2027-01-05" in out
    assert "CENTRE UNKNOWN" not in out and "1 clusters join 2 sequence folders" in out
    private, results = tmp_path / "private", tmp_path / "res"
    private.mkdir()
    (private / "polypgen_removed.json").write_text("[]")
    argv = ["freeze", "--root", str(raw), "--private-dir", str(private), "--results-root",
            str(results), "--centre-map", str(mapped)]  # fmt: skip
    assert script.main(argv) == 0
    record = json.loads((results / pg.FROZEN_RECORD).read_text())["centres"]
    assert record["branch"] == "the authors' map (item 1)"
    assert record["map"]["sha256"] == hashlib.sha256(mapped.read_bytes()).hexdigest()
    assert record["map"]["sequences"] == 4 and record["unknown_centre"]["images"] == 0
    rows = pg.read_set(private)
    assert {r["centre"] for r in rows if r["sequence"]} == {"C4", "C2", "C1"}
    assert len({r["cluster"] for r in rows if r["sequence"]}) == 3  # seq1 + seq1_neg: one video
    partial = _centre_map(tmp_path / "partial.json", centres={"seq1": "C4"})
    assert script.main([*argv[:-1], str(partial)]) == 0  # the rest: unknown centre
    record = json.loads((results / pg.FROZEN_RECORD).read_text())["centres"]
    assert record["unknown_centre"] == {"images": 3, "clusters": 3}


def test_a_map_that_does_not_fit_the_release_stops(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    _release(raw)  # the sequences' paths hold C2
    script = _script("polypgen")

    def run(**fields: object) -> str:
        mapped = _centre_map(tmp_path / "m.json", **fields)
        assert script.main(["layout", "--root", str(raw), "--centre-map", str(mapped)]) == 6
        return capsys.readouterr().err

    assert "2 sequences another centre than their path: seq1, seq2" in run(
        centres={"seq1": "C3", "seq2": "C3"}
    )
    assert "the release does not have: seq9" in run(centres={"seq9": "C1"})
    assert "not a centre C1 to C6: C7" in run(centres={"seq1": "C7"})
    assert "holds an address" in run(source="x@example.org")
    assert "one video with two centres" in run(centres={"seq1": "C2", "seq21_neg": "C1"},
                                               same_video=[["seq1", "seq21_neg"]])  # fmt: skip


def test_a_single_frame_without_a_centre_or_a_folder_with_two_stops(tmp_path: Path) -> None:
    """The release gives every single frame its centre: one without is a layout difference."""
    raw = tmp_path / "raw"
    _release(raw)
    _image(raw / "data_C1" / "images_C1" / "x.jpg", 50)
    _mask(raw / "data_C1" / "masks_C1" / "x.jpg")
    _image(raw / "loose" / "images_loose" / "y.jpg", 51)
    _mask(raw / "loose" / "masks_loose" / "y.jpg")
    _image(raw / "sequenceData" / "positive" / "seq1" / "images_seq1_C5" / "z.jpg", 52)
    _mask(raw / "sequenceData" / "positive" / "seq1" / "masks_seq1_C5" / "z.jpg")
    _image(raw / "sequenceData" / "positive" / "seq2" / "images_more" / "w.jpg", 53)
    _mask(raw / "sequenceData" / "positive" / "seq2" / "masks_more" / "w.jpg")
    problems = pg.centre_problems(pg.scan(raw))
    assert problems == [
        "1 single frames (outside a sequence) have no centre",
        "1 sequence folders give their frames more than one centre",
        "1 sequence folders give a centre to some of their frames only",
    ]
    assert _script("polypgen").main(["layout", "--root", str(raw)]) == 6


def test_what_the_loader_would_read_wrongly_stops_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _release(tmp_path / "raw")
    _image(tmp_path / "raw" / "imagesAll_positive" / "secretname9.jpg", 77)  # no copy: a new image
    _image(tmp_path / "raw" / "data_C1" / "more" / "secretname8.jpg", 78)
    links = tmp_path / "links"
    argv = ["layout", "--root", str(tmp_path / "raw"), "--link-images", str(links)]
    assert _script("polypgen").main(argv) == 6 and not links.exists()
    out = capsys.readouterr().out
    assert "1 of 1 files in the imagesAll* folder are no copy of an image found elsewhere" in out
    assert "1 of 11 images have neither a mask nor a negative* folder: more than 0.5 %" in out
    assert "secretname" not in out
    assert pg.layout_problems(tmp_path, []) == ["no image found"]


def test_the_figure_and_the_papers_totals_are_internally_consistent() -> None:
    """Figure 7's reading and the paper's own sums (arXiv 2106.04463v3): 23 negative sequences,
    11 of the 23 positive ones; 2,225 positive and 4,275 negative sequence frames."""
    negative = [s for s in pg.FIGURE_7 if s.endswith("_neg")]
    assert len(negative) == 23 and len(pg.FIGURE_7) - len(negative) == 11
    assert sum(pg.PAPER_SEQUENCE_FRAMES["positive"].values()) == 2225
    assert sum(pg.PAPER_SEQUENCE_FRAMES["negative"].values()) == 4275
    assert {pg.FIGURE_7[s] for s in negative} == set(pg.PAPER_SEQUENCE_FRAMES["negative"])


def test_missing_centres_masks_and_negatives_are_named(tmp_path: Path) -> None:
    _image(tmp_path / "data_C1" / "images_C1" / "a.jpg", 1)
    _mask(tmp_path / "data_C1" / "masks_C1" / "other.jpg")
    items = pg.scan(tmp_path)
    problems = "\n".join(pg.layout_problems(tmp_path, items))
    assert "centres found: C1; expected C1 to C6" in problems
    assert "no folder named negative*" in problems
    assert "1 of 1 images have neither a mask nor a negative* folder: more than 0.5 %" in problems
    assert "1 mask files are matched to no image: counted" in pg.layout_notes(tmp_path, items)


class FakeSynapse:
    def __init__(self, archive: Path, *, unmet: bool = False, may: bool = True) -> None:
        self.archive, self.unmet, self.may = archive, unmet, may
        self.downloads: list[str] = []

    kind, name = "FileEntity", "new_v3.zip"

    def restGET(self, uri: str) -> dict:  # noqa: N802
        assert uri == "/entity/syn2"
        return {"concreteType": f"org.sagebionetworks.repo.model.{self.kind}", "name": self.name,
                "versionNumber": 1}  # fmt: skip

    def getChildren(self, parent: str, includeTypes: list[str]) -> list[dict]:  # noqa: N802, N803
        assert parent == "syn2"
        return [{"id": "syn3", "name": "a.zip"}, {"id": "syn4", "name": "b.zip"}]

    def restPOST(self, uri: str, body: str) -> dict:  # noqa: N802
        assert uri == "/restrictionInformation" and json.loads(body)["objectId"] == "syn2"
        return {"restrictionLevel": "OPEN", "hasUnmetAccessRequirement": self.unmet,
                "userEntityPermissions": {"canDownload": self.may}}  # fmt: skip

    def get(self, file_id: str, downloadFile: bool) -> dict:  # noqa: N803
        assert not downloadFile
        data = self.archive.read_bytes()
        return {"name": "new_v3.zip", "versionNumber": 1, "_file_handle": {
            "contentSize": len(data),
            "contentMd5": hashlib.md5(data, usedforsecurity=False).hexdigest()}}  # fmt: skip


@pytest.fixture
def synapse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    _release(tmp_path / "src")
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for path in sorted((tmp_path / "src").rglob("*.*")):
            name = path.relative_to(tmp_path / "src").as_posix()
            bundle.write(path, f"PolypGen_v3/{name}")
        bundle.writestr("__MACOSX/PolypGen_v3/._junk.jpg", b"x")

    def sync(syn, entity: str, path: str, manifest: str) -> list:  # noqa: ANN001
        assert manifest == "suppress"
        syn.downloads.append(entity)
        if getattr(syn, "refuse", False):
            raise RuntimeError("403 Client Error: secret-token")
        target = Path(path) / "new_v3.zip"
        target.write_bytes(archive.read_bytes())
        return [SimpleNamespace(path=str(target))]

    monkeypatch.setitem(
        sys.modules, "synapseutils", types.SimpleNamespace(syncFromSynapse=sync)
    )  # fmt: skip
    module = _script("polypgen_download")
    monkeypatch.setattr(module, "SPARE", 1024)
    return module, archive


def _run(module, tmp_path: Path, syn: FakeSynapse) -> int:  # noqa: ANN001
    return module.main(
        ["--file", "syn2", "--name", "new_v3.zip", "--out", str(tmp_path / "t" / "polypgen-raw"),
         "--summary", str(tmp_path / "s" / "release.json")], syn=syn,
    )  # fmt: skip


def test_only_the_one_release_is_downloaded_checked_extracted_and_counted(
    tmp_path: Path, synapse, capsys: pytest.CaptureFixture[str]
) -> None:  # noqa: ANN001
    module, archive = synapse
    syn = FakeSynapse(archive)
    assert _run(module, tmp_path, syn) == 0
    out = capsys.readouterr().out
    assert syn.downloads == ["syn2"]  # not the project: it holds both versions
    assert "DOWNLOAD OK" in out and "size and MD5 match" in out
    assert "secretname" not in out and "data_C1: 2 files" in out
    raw = tmp_path / "t" / "polypgen-raw"
    assert not list((tmp_path / "t").rglob("*.zip"))  # save_dataset.py refuses an archive
    assert not list(raw.rglob("._*"))
    summary = json.loads((tmp_path / "s" / "release.json").read_text())
    assert summary["files"] == 18 and summary["system_files_left_out"] == 1
    assert summary["inside"] == "PolypGen_v3"
    assert summary["archive"] == {
        "id": "syn2", "name": "new_v3.zip", "version": 1, "bytes": archive.stat().st_size,
        "md5": hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest(),
    }  # fmt: skip
    assert f"MD5 {summary['archive']['md5']}" in out
    assert summary["files_per_top_folder"]["sequenceData"] == 6
    assert "secretname" not in json.dumps(summary)
    assert _script("polypgen").main(["layout", "--root", str(raw)]) == 0


def test_it_stops_if_the_entity_is_not_the_one_archive(
    tmp_path: Path, synapse, capsys: pytest.CaptureFixture[str]
) -> None:  # noqa: ANN001
    module, archive = synapse
    folder, other = FakeSynapse(archive), FakeSynapse(archive)
    folder.kind, other.name = "Folder", "new_v4.zip"
    assert _run(module, tmp_path, folder) == 5 and folder.downloads == []
    got = capsys.readouterr()
    assert (
        "syn2 is a Folder with 2 entries, not one archive" in got.err and "syn4  b.zip" in got.out
    )
    assert _run(module, tmp_path, other) == 5 and other.downloads == []
    assert "syn2 holds new_v4.zip, expected new_v3.zip" in capsys.readouterr().err
    assert module.RELEASE == "syn45200214"  # the entity the paper names


def test_it_stops_before_the_download_without_access_or_disk(
    tmp_path: Path, synapse, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:  # noqa: ANN001
    module, archive = synapse
    for syn in (FakeSynapse(archive, unmet=True), FakeSynapse(archive, may=False)):
        assert _run(module, tmp_path, syn) == 5 and syn.downloads == []
        err = capsys.readouterr().err
        assert "accept the conditions of use" in err and "Synapse:syn26376615" in err
    syn = FakeSynapse(archive)
    syn.refuse = True
    assert _run(module, tmp_path, syn) == 5
    err = capsys.readouterr().err
    assert "Download scope" in err and "secret-token" not in err
    with pytest.raises(module.Stop, match="not enough disk"):
        module.check_disk(tmp_path, 3_000_000_000, free=6_000_000_000)
    module.check_disk(tmp_path, 3_000_000_000, free=7_000_000_000)


def test_the_token_comes_from_the_kaggle_secret_only_and_is_never_shown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _script("polypgen_download")
    monkeypatch.setenv(module.TOKEN, "from-the-environment")
    with pytest.raises(module.Stop, match="add the Kaggle Secret"):
        module.read_token()  # the environment is not read

    class Secrets:
        def get_secret(self, name: str) -> str:
            assert name == module.TOKEN
            return " tok-123 "

    class Client:
        def __init__(self, **kwargs: object) -> None: ...

        def login(self, authToken: str, silent: bool) -> None:  # noqa: N803
            assert authToken == "tok-123"
            raise ValueError(f"bad token {authToken}")

    monkeypatch.setitem(
        sys.modules, "kaggle_secrets", types.SimpleNamespace(UserSecretsClient=Secrets)
    )
    monkeypatch.setitem(sys.modules, "synapseclient", types.SimpleNamespace(Synapse=Client))
    with pytest.raises(module.Stop) as caught:
        module.login(tmp_path)
    assert "tok-123" not in str(caught.value) and "View and Download" in str(caught.value)
    argv = ["--out", str(tmp_path / "o" / "raw"), "--summary", str(tmp_path / "s.json")]
    assert module.main(argv) == 5
    printed = capsys.readouterr()
    assert "tok-123" not in printed.out + printed.err


# The v3 archive holds one inner zip (the first run, 2026-12-20, RC-X2 section 6).


def _zip_of(folder: Path, prefix: str = "") -> bytes:
    """A zip, in memory, of every file under ``folder``, each path below ``prefix``."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for path in sorted(folder.rglob("*.*")):
            bundle.write(path, prefix + path.relative_to(folder).as_posix())
    return buffer.getvalue()


def _outer(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return path


@pytest.fixture
def serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """The script with a fake Synapse that serves the archive it is given, and a release."""
    _release(tmp_path / "release", published_names=True)

    def sync(syn, entity: str, path: str, manifest: str) -> list:  # noqa: ANN001
        target = Path(path) / "new_v3.zip"
        target.write_bytes(syn.archive.read_bytes())
        return [SimpleNamespace(path=str(target))]

    monkeypatch.setitem(sys.modules, "synapseutils", SimpleNamespace(syncFromSynapse=sync))
    module = _script("polypgen_download")
    monkeypatch.setattr(module, "SPARE", 1024)
    return module, tmp_path / "release"


def _images(raw: Path) -> list[Path]:
    return [p for p in raw.rglob("*") if p.suffix == ".jpg"]


@pytest.mark.parametrize(
    ("folder", "wrapper"), [("v3/", "PolypGen2021_MultiCenterData/"), ("", "")]
)
def test_one_inner_zip_is_extracted_where_it_lies_and_the_readme_kept_apart(
    tmp_path: Path, serve, capsys: pytest.CaptureFixture[str], folder: str, wrapper: str
) -> None:  # noqa: ANN001
    module, release = serve
    inner = _zip_of(release, wrapper)
    archive = _outer(tmp_path / "outer.zip", {
        f"{folder}README.txt": b"terms of use",
        f"{folder}PolypGen2021_MultiCenterData.zip": inner,
        f"__MACOSX/{folder}._PolypGen2021_MultiCenterData.zip": b"x",  # not a second archive
    })  # fmt: skip
    assert _run(module, tmp_path, FakeSynapse(archive)) == 0
    out = capsys.readouterr().out
    raw = tmp_path / "t" / "polypgen-raw"
    released = sorted(p.relative_to(release).as_posix() for p in release.rglob("*.*"))
    below = raw / folder / wrapper
    assert sorted(p.relative_to(below).as_posix() for p in below.rglob("*.*")
                  if p.name != "README.txt") == released  # fmt: skip
    assert (raw / folder / "README.txt").is_file() and not list(raw.rglob("*.zip"))
    summary = json.loads((tmp_path / "s" / "release.json").read_text())
    with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as bundle:
        crc = bundle.getinfo(f"{folder}PolypGen2021_MultiCenterData.zip").CRC
    assert summary["inner_archive"] == {
        "name": f"{folder}PolypGen2021_MultiCenterData.zip", "bytes": len(inner),
        "crc32": f"{crc:08x}", "files": len(released), "system_files_left_out": 0,
        "extracted_into": folder.rstrip("/") or ".",
    }  # fmt: skip
    kept_in = folder.rstrip("/") or "."
    assert summary["outer_archive_other_files"] == {"files": 1, "folders": [kept_in]}
    assert summary["files"] == len(released) + 1 and summary["system_files_left_out"] == 1
    assert summary["inside"] == (folder + wrapper).rstrip("/")
    assert summary["files_per_top_folder"]["sequenceData"] == 6
    assert "(files)" not in summary["files_per_top_folder"]  # the README is counted apart
    assert "secretname" not in out + json.dumps(summary)
    assert f"{len(inner)} bytes, CRC-32 {crc:08x} (the outer archive's listing)" in out
    assert f"{len(released)} files extracted into {folder.rstrip('/') or '.'}, then deleted" in out
    assert "1 other file(s) of the outer archive" in out
    assert _script("polypgen").main(["layout", "--root", str(raw)]) == 0  # finds the release


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("third level", "the inner archive holds 1 further archive(s), a third level"),
        ("two inner zips", "2 further archives (release.zip, release_v2.zip); only one inner"),
        ("inner tar", "a further archive that is not a zip (release.tar, .tar)"),
        ("escaping path", "holds 1 path(s) that would leave the folder"),
    ],
)
def test_a_third_level_two_inner_archives_a_tar_or_an_escaping_path_stop(
    tmp_path: Path, serve, capsys: pytest.CaptureFixture[str], case: str, message: str
) -> None:  # noqa: ANN001
    module, release = serve
    inner = _zip_of(release, "PolypGen2021_MultiCenterData/")
    members = {"README.txt": b"terms"}
    if case == "third level":
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr("PolypGen2021_MultiCenterData/more.zip", inner)
        members["release.zip"] = buffer.getvalue()
    elif case == "two inner zips":
        members |= {"release.zip": inner, "release_v2.zip": inner}
    elif case == "inner tar":
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as bundle:
            bundle.add(release, arcname="PolypGen2021_MultiCenterData")
        members["release.tar"] = buffer.getvalue()
    else:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr("PolypGen2021_MultiCenterData/data_C1/images_C1/a.jpg", b"x")
            bundle.writestr("../../outside.jpg", b"x")
        members["release.zip"] = buffer.getvalue()
    archive = _outer(tmp_path / "outer.zip", members)
    assert _run(module, tmp_path, FakeSynapse(archive)) == 5
    got = capsys.readouterr()
    assert message in got.err and "DOWNLOAD OK" not in got.out
    raw = tmp_path / "t" / "polypgen-raw"
    assert not _images(raw)  # nothing where layout looks
    assert not (tmp_path / "s" / "release.json").exists()
    assert not list(tmp_path.glob("**/outside.jpg"))
    assert _script("polypgen").main(["layout", "--root", str(raw)]) != 0


def test_a_compression_method_zipfile_cannot_read_stops_before_anything_is_extracted(
    tmp_path: Path, serve
) -> None:  # noqa: ANN001
    module, release = serve
    data = bytearray(_zip_of(release, "PolypGen2021_MultiCenterData/"))
    for signature, offset in ((b"PK\x03\x04", 8), (b"PK\x01\x02", 10)):  # Deflate64 is method 9
        start = data.find(signature)
        while start != -1:
            data[start + offset : start + offset + 2] = (9).to_bytes(2, "little")
            start = data.find(signature, start + 4)
    archive = tmp_path / "outer.zip"
    archive.write_bytes(bytes(data))
    raw = tmp_path / "t" / "polypgen-raw"
    with pytest.raises(module.Stop, match=r"compression method Python's zipfile cannot read \(9\)"):
        module.extract(archive, raw)
    assert not _images(raw)
