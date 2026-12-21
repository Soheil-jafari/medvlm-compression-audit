"""PolypGen's second download (RC-X2 section 6; research lead, 2026-12-20): the concatenated copies,
the images without a mask, the files in mask folders, and the centres the release itself gives
(synthetic releases only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
from test_polypgen_download import _image, _mask, _release, _script

from medcompress.data import polypgen as pg

CONCAT = "PolypGen2021_MultiCenterData_Concatenated"
POSITIVE = Path("sequenceData") / "positive"


def _wide(path: Path, original: Path, times: int = 2, taller: int = 0, extra: int = 0) -> None:
    """A copy of ``original``'s size widened ``times`` times (image and mask side by side)."""
    with Image.open(original) as image:
        width, height = image.size
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width * times + extra, height + taller)).save(path)


def _with_copies(raw: Path) -> None:
    """The published layout and a concatenated copy of every positive image."""
    _release(raw, published_names=True)
    for k in range(1, 7):
        _wide(raw / CONCAT / f"C{k}" / f"secretname{k}.jpg",
              raw / f"data_C{k}" / f"images_C{k}" / f"secretname{k}.jpg")  # fmt: skip
    for k in (1, 2):
        _wide(
            raw / CONCAT / f"seq{k}" / "f.jpg",
            raw / POSITIVE / f"seq{k}" / f"images_seq{k}" / "f.jpg",
        )


def _layout(raw: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> tuple[int, str]:
    code = _script("polypgen").main(["layout", "--root", str(raw), *extra])
    return code, capsys.readouterr().out


# ------------------------------------------------------------------ 1. the concatenated copies


def test_concatenated_copies_that_are_their_originals_widened_are_second_copies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    _with_copies(raw)
    _image(raw / "data_C1" / "bbox_image_C1" / "secretname1_mask.jpg", 1)  # a copy, not a mask
    links = tmp_path / "links"
    code, out = _layout(raw, capsys, "--link-images", str(links))
    assert code == 0 and out.rstrip().endswith("LAYOUT OK")
    assert "8 files are second copies (concatenated): not read as images" in out
    assert "8 of 8 concatenated copies pass" in out and "width ratios 2 x 8" in out
    assert "8 have one original by name (0 of them through a gathered copy's name)" in out
    assert len(list(links.iterdir())) == 10  # as many images as without the copies
    assert "secretname" not in out
    items = pg.scan(raw)
    assert pg.orphan_masks(raw, items) == 0  # second copies are no masks
    check = pg.concatenated_check(raw, items)
    assert check.ok and len(check.originals) == 8
    assert check.originals[f"{CONCAT}/seq2/f.jpg"].sequence == "seq2"  # by its group, not seq1's


@pytest.mark.parametrize(
    ("case", "copy", "line"),
    [
        ("a width no whole multiple", {"times": 1, "extra": 8}, "width no whole multiple 1"),
        ("another height", {"taller": 2}, "height differs 1"),
        ("the same width", {"times": 1}, "width ratios 1 x 1, 2 x 7"),
    ],
)
def test_a_concatenated_copy_that_does_not_fit_stops_the_layout_with_the_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str, copy: dict, line: str
) -> None:
    raw = tmp_path / "raw"
    _with_copies(raw)
    original = raw / "data_C3" / "images_C3" / "secretname3.jpg"
    _wide(raw / CONCAT / "C3" / "secretname3.jpg", original, **copy)
    code, out = _layout(raw, capsys)
    assert code == 6 and "LAYOUT OK" not in out
    assert "the concatenated copies do not all fit: 7 of 8 concatenated copies pass" in out
    assert line in out


def test_a_concatenated_copy_without_its_original_by_name_stops(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    _with_copies(raw)
    original = raw / "data_C3" / "images_C3" / "secretname3.jpg"
    (raw / CONCAT / "C3" / "secretname3.jpg").unlink()
    _wide(raw / CONCAT / "C3" / "renamed3.jpg", original)  # no image of C3 has that name
    _wide(raw / CONCAT / "C5" / "secretname3.jpg", original)  # C3's name in C5: not C5's image
    code, out = _layout(raw, capsys)
    assert code == 6 and "7 of 9 concatenated copies pass" in out and "2 none" in out
    # the naming, in counts: renamed3 holds no name of C3 and is held in none; secretname3 in C5
    # holds none of C5's names (secretname5) either
    assert "of those with none, 0 have a name holding exactly one image's name" in out
    _wide(raw / CONCAT / "C3" / "C3_secretname3_preview.jpg", original)
    code, out = _layout(raw, capsys)
    assert code == 6 and "3 none" in out and "of those with none, 1 have a name holding" in out


# ------------------------------------------------- 2. an image without its mask (0.5 % rule)


def _many(raw: Path, unlabelled: int) -> None:
    """201 or more images: 200 labelled, and ``unlabelled`` with no exactly matching mask (each
    with a mask whose name differs by one character)."""
    _release(raw)
    for k in range(190):
        _image(raw / "data_C3" / "images_C3" / f"m{k}.jpg", 100 + k)
        _mask(raw / "data_C3" / "masks_C3" / f"m{k}.jpg")
    for k in range(unlabelled):
        _image(raw / "data_C3" / "images_C3" / f"lost{k}.jpg", 500 + k)
        _mask(raw / "data_C3" / "masks_C3" / f"lost{k}_.jpg")  # never paired by a similar name


def _freeze(raw: Path, tmp_path: Path, *extra: str) -> int:
    private = tmp_path / "private"
    private.mkdir(exist_ok=True)
    (private / "polypgen_removed.json").write_text("[]")
    return _script("polypgen").main(["freeze", "--root", str(raw), "--private-dir", str(private),
                                     "--results-root", str(tmp_path / "res"), *extra])  # fmt: skip


def test_up_to_half_a_percent_of_images_without_a_mask_are_excluded_counted_and_listed_hashed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    _many(raw, unlabelled=1)  # 1 of 201: 0.4975 %
    code, out = _layout(raw, capsys)
    assert code == 0
    assert "1 of 201 images (at most 0.5 %) have no exactly matching mask" in out
    assert "1 mask files are matched to no image: counted" in out
    assert _freeze(raw, tmp_path) == 0
    record = json.loads((tmp_path / "res" / pg.FROZEN_RECORD).read_text())
    lost = pg.sample_id_of("data_C3/images_C3/lost0.jpg")
    assert record["unlabelled_left_out"] == {"images": 1, "ids": [lost], "orphan_masks": 1}
    rows = pg.read_set(tmp_path / "private")
    assert len(rows) == 200 and lost not in {r["sample_id"] for r in rows}
    assert "lost0" not in json.dumps(record)


def test_more_than_half_a_percent_of_images_without_a_mask_stops_layout_and_freeze(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    _many(raw, unlabelled=2)  # 2 of 202: 0.99 %
    code, out = _layout(raw, capsys)
    assert code == 6
    assert "2 of 202 images have neither a mask nor a negative* folder: more than 0.5 %" in out
    assert _freeze(raw, tmp_path) == 6
    assert "more than 0.5 %" in capsys.readouterr().err
    assert not (tmp_path / "res" / pg.FROZEN_RECORD).exists()


def test_two_images_matched_to_one_mask_stop(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _release(raw)
    _image(raw / "data_C1" / "images_C1" / "secretname1.png", 60)  # the .jpg's mask fits it too
    problems = pg.layout_problems(raw, pg.scan(raw))
    assert "1 mask files are matched to more than one image" in problems


# --------------------------------------------------------- 3. files in mask folders, not images


def test_the_text_files_in_mask_folders_are_counted_by_describe_and_do_not_stop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    _release(raw, published_names=True)
    for k in (1, 2):
        (raw / POSITIVE / f"seq{k}" / f"masks_seq{k}" / "f.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (raw / POSITIVE / "seq2" / f"masks_seq{2}" / "g.txt").write_text("seq2 C5\n")  # not a source
    assert _layout(raw, capsys)[0] == 0
    script = _script("polypgen")
    assert script.main(["describe", "--root", str(raw), "--results-root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert (
        "files that are no image in mask folders: 3, in sequenceData/positive/seq1/masks_seq1, "
        "sequenceData/positive/seq2/masks_seq2" in out
    )
    described = (tmp_path / "data" / "polypgen_describe.csv").read_text().replace(".0\n", "\n")
    assert "polypgen:non_images_in_mask_folders,3" in described
    assert (
        "polypgen:non_images_in_mask_folders:sequenceData/positive/seq2/masks_seq2,2" in described
    )
    assert "polypgen:orphan_masks,0" in described
    assert pg.release_centres(raw, pg.scan(raw)).centres.get("seq2") is None  # no document there


# ---------------------------------------- 4. the centres the release gives (reading of 2026-12-20)


def _documents(raw: Path, *lines: str, name: str = "list.txt") -> Path:
    path = raw / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_sources_that_agree_give_a_centre_and_one_source_alone_suffices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    _release(raw, published_names=True)  # seq1's gathered copy is named with C4
    seq1 = raw / POSITIVE / "seq1" / "images_seq1" / "f.jpg"
    _wide(raw / CONCAT / "seq1" / "secret_C4_f.jpg", seq1)  # found through the gathered name
    listing = _documents(
        raw,
        "sequenceData/positive/seq1/images_seq1/f.jpg C4",  # agrees
        "seq2,C2",  # seq2: this line alone
        "sequenceData/negativeOnly/seq2_neg/f.jpg C6",  # a negative sequence, by its name
        "sequenceData/negativeOnly/seq1/f.jpg C1",  # negative, but no _neg: unclear, left out
        "seq1 seq2 C1",  # two sequences: left out
        "data_C3/images_C3/a.jpg",  # no sequence: not a line about one
    )
    items = pg.scan(raw)
    release = pg.release_centres(raw, items)
    assert release.centres == {"seq1": "C4", "seq2": "C2", "seq2_neg": "C6"}
    assert release.conflicts == {}
    assert release.named["seq1"] == {
        "gathered copies": ("C4",), "concatenated copies": ("C4",), "documents": ("C4",)
    }  # fmt: skip
    assert "seq1_neg" not in release.centres  # no source names it: unknown
    [document] = release.sources["documents"]
    assert document == {"sha256": hashlib.sha256(listing.read_bytes()).hexdigest(), "lines": 6,
                        "lines_used": 3, "lines_left_out": 2, "sequences": 3}  # fmt: skip
    paths = sorted(i.image for i in items if i.sequence)
    assert (
        release.sources["paths"]["sha256"] == hashlib.sha256("\n".join(paths).encode()).hexdigest()
    )
    centred = {pg._sequence_name(i): i.centre for i in pg.apply_release_centres(items, release)
               if i.sequence}  # fmt: skip
    assert centred == {"seq1": "C4", "seq2": "C2", "seq2_neg": "C6", "seq1_neg": ""}
    code, out = _layout(raw, capsys)
    assert code == 0 and "2 of 2 positive and 1 of 2 negative sequences get a centre" in out
    assert (
        "the centre comes from: documents 2, gathered copies+concatenated copies+documents 1" in out
    )
    assert "frames given a centre: C2 1, C4 1, C6 1" in out
    assert "lines naming one sequence and one centre 3, lines left out" in out
    assert "CENTRE UNKNOWN (recorded, not a stop): 1 images in 1 sequence folders" in out
    assert _freeze(raw, tmp_path) == 0
    record = json.loads((tmp_path / "res" / pg.FROZEN_RECORD).read_text())["centres"]
    assert record["branch"] == "release-internal"
    assert record["release"]["sequences"] == {"seq1": "C4", "seq2": "C2", "seq2_neg": "C6"}
    assert record["release"]["frames_per_centre"] == {"C2": 1, "C4": 1, "C6": 1}
    assert record["release"]["sources"]["documents"] == [document]
    assert record["unknown_centre"] == {"images": 1, "clusters": 1}


def test_a_conflict_between_or_within_sources_leaves_the_sequence_unknown_and_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    _release(raw, published_names=True)  # seq1's gathered copy: C4
    _documents(raw, "seq1 C3", "seq2 C2")  # seq1: against the gathered copy's name
    _documents(raw, "seq2 C5", name="other.csv")  # seq2: two lines of the documents disagree
    items = pg.scan(raw)
    release = pg.release_centres(raw, items)
    assert release.conflicts == {"seq1": ["C3", "C4"], "seq2": ["C2", "C5"]}
    assert release.centres == {}
    assert all(i.centre == "" for i in pg.apply_release_centres(items, release) if i.sequence)
    code, out = _layout(raw, capsys)
    assert code == 0 and "2 conflicts (centre unknown): seq1, seq2" in out
    assert "centres: no map" in out  # the release gives no sequence a centre


def test_a_centre_read_from_a_frames_path_gives_way_to_a_conflict(tmp_path: Path) -> None:
    """The release's paths are one source: a document that disagrees makes the sequence unknown,
    though the frame's own path gave it a centre before."""
    raw = tmp_path / "raw"
    _release(raw)  # the sequences' folders hold C2
    items = pg.scan(raw)
    assert {i.centre for i in items if i.sequence} == {"C2"}
    release = pg.release_centres(raw, items)
    assert release.centres == {"seq1": "C2", "seq2": "C2", "seq21_neg": "C2", "seq22_neg": "C2"}
    assert release.named["seq1"] == {"paths": ("C2",)}
    _documents(raw, "seq1 C5")
    release = pg.release_centres(raw, items)
    assert release.conflicts == {"seq1": ["C2", "C5"]} and "seq1" not in release.centres
    seq1 = [i for i in pg.apply_release_centres(items, release) if i.sequence == "seq1"]
    assert seq1 and all(i.centre == "" for i in seq1)


def test_no_source_leaves_every_sequence_unknown_and_the_authors_map_is_not_mixed_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw"
    _release(raw, published_names=True)
    (raw / "imagesAll_positive" / "secret_C4_f.jpg").unlink()  # the one name with a centre
    release = pg.release_centres(raw, pg.scan(raw))
    assert release.centres == {} and release.conflicts == {}
    code, out = _layout(raw, capsys)
    assert code == 0 and "0 of 2 positive and 0 of 2 negative sequences get a centre" in out
    assert "centres: no map" in out
    assert _freeze(raw, tmp_path) == 0
    record = json.loads((tmp_path / "res" / pg.FROZEN_RECORD).read_text())["centres"]
    assert record["branch"] == "no map (item 2)" and record["release"]["sequences"] == {}
    _documents(raw, "seq1 C3")
    mapped = tmp_path / "map.json"
    mapped.write_text(json.dumps({"source": "the authors", "centres": {"seq1": "C4"}}))
    assert _freeze(raw, tmp_path, "--centre-map", str(mapped)) == 0  # the map's, not C3
    record = json.loads((tmp_path / "res" / pg.FROZEN_RECORD).read_text())["centres"]
    assert record["branch"] == "the authors' map (item 1)" and "release" not in record
    rows = pg.read_set(tmp_path / "private")
    assert {r["centre"] for r in rows if r["sequence"] == "seq1" and r["present"] == "True"} == {
        "C4"
    }


def test_a_centre_is_read_only_from_an_exact_uppercase_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Readings (c) and (d) of 2026-12-20: ``C1`` to ``C6`` set off by ``_``, ``-``, ``.``, ``/`` or
    a name's ends; ``c1`` or ``XC1Y`` gives no centre, in a path, a copy's name or a line."""
    for text in ("x_C1.jpg", "a-C3-b", "C5", "dir/C6/f.png", "seq1 (C2)", "seq2,C4"):
        assert len(pg.centre_tokens(text)) == 1, text
    for text in ("x_c1.jpg", "XC1Y", "XC1Y_f.jpg", "C1Y", "AC1", "C7", "C12", "c4_seq1", "seqC1"):
        assert pg.centre_tokens(text) == set(), text
    assert pg.sequence_tokens("negativeOnly/seq2_neg/f.jpg") == {"seq2_neg"}
    assert pg.sequence_tokens("xseq1 seq1abc") == set()
    raw = tmp_path / "raw"
    _release(raw, published_names=True)
    gathered = raw / "imagesAll_positive"
    (gathered / "secret_C4_f.jpg").rename(gathered / "secret_c4_f.jpg")  # seq1's copy: lowercase
    _image(gathered / "XC2Y_f.jpg", 12)  # seq2's frame, the centre inside a word
    _documents(raw, "seq1 c4", "seq2 XC1Y", "seq2_negC6", "seq1_C4x.jpg", "sequence seq2 AC5")
    release = pg.release_centres(raw, pg.scan(raw))
    assert release.centres == {} and release.conflicts == {}
    assert all(not by for by in release.named.values())  # no source names any centre
    [document] = release.sources["documents"]
    assert document["lines_used"] == 0 and document["lines_left_out"] == 0
    _documents(raw, "seq1 c4", "seq2,C2", "seq1/C4.jpg", name="more.txt")
    release = pg.release_centres(raw, pg.scan(raw))
    assert release.centres == {"seq1": "C4", "seq2": "C2"}  # the exact tokens still count
    code, out = _layout(raw, capsys)
    assert code == 0 and "2 of 2 positive and 0 of 2 negative sequences get a centre" in out


def test_v3_preview_receipt_preserves_exact_links_and_rejects_changes(tmp_path):
    download = _script("polypgen_download")
    prefix = "PolypGen2021_MultiCenterData_v3/" + CONCAT
    folder = tmp_path / prefix / "C1"
    images = tmp_path / "data_C1/images_C1"
    folder.mkdir(parents=True)
    images.mkdir(parents=True)
    for k in range(3762):
        image = images / f"frame{k}.jpg"
        Image.new("RGB", (16, 8)).save(image)
        name = image.name if k != 3761 else "other.jpg"
        _wide(folder / name, image, extra=3)
    items = pg.scan(tmp_path)
    facts = dict(id="syn45200214", version=1, bytes=3419253506,
                 md5="bd0c0b6d70a0c0b1a5a36f6a5a200205")
    counts = dict(inner_archive=dict(name=prefix + ".zip", files=3762, bytes=748136035,
                                     crc32="ca19a873"))
    download.record_previews(tmp_path, dict(facts, version=2), counts)
    assert not pg.concatenated_check(tmp_path, items).ok
    download.record_previews(tmp_path, facts, counts)
    check = pg.concatenated_check(tmp_path, items)
    assert check.ok and check.without == 1 and len(check.originals) == 3761
    assert prefix + "/C1/other.jpg" not in check.originals
    Image.new("RGB", (35, 8), "red").save(folder / "other.jpg")
    assert not pg.concatenated_check(tmp_path, items).ok
