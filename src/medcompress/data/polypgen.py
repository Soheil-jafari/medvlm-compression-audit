"""PolypGen, the external co-primary test (D02 amendment 7; RC-X2): loader and overlap check.

Licence (Ali et al., Sci Data 2023, as read by the team on 2026-11-08): CC BY 4.0, research use
allowed, citation and acknowledgement required. Confirming the terms on the release page is the
downloader's step; nothing here downloads anything.

**Layout.** The loader does not assume file names beyond these rules, which the ``describe``
step prints counts for before anything is used (aggregate counts only leave the machine):

- an image is any image file under the root whose path has no ``mask`` part;
- its **centre** is the first ``C<k>`` token in its path (``data_C1``, ``images_C4``, ...), or
  the authors' sequence-to-centre map's (:func:`read_centre_map`), or unknown
  (:data:`UNKNOWN_CENTRE`; amendment of 2026-12-18);
- its **sequence** is the first path part like ``seq<k>`` (a video sequence); each sequence
  folder (``seq1`` and ``seq1_neg`` are two) is its own cluster, unless the authors' map says
  two folders hold one video; a frame outside a sequence is its own cluster;
- its **mask** is the file with the same stem (optionally with a ``_mask`` suffix) in the
  folder whose path replaces ``images`` by ``masks``; a frame without a mask file counts as a
  negative only when it lies under a folder named ``negative*`` (negative-only sequences),
  otherwise it is unlabelled: excluded from the external set and counted, as is the mask left
  without an image, never paired by a similar name; more than 0.5 % of the images unlabelled
  stops ``layout`` (reading of the freeze, research lead, 2026-12-20);
- the release's second copies of its images are not images of their own: the folders with the
  boxes drawn in (``bbox_image_*``), the one that gathers the positive images again
  (``imagesAll_positive``), both named in the folder tree of the release's Synapse page (read
  2026-12-17), and the concatenated copies (``*_Concatenated``, the archive's inner zip; research
  lead, 2026-12-20). They have no masks, so they were never labelled images, nor are they masks;
  ``layout`` counts them, checks that the gathered ones are byte for byte images found elsewhere,
  and that each concatenated one is its original (found by name) widened a whole number of times
  (2 or more) at the same height.

**Probes** (part B plan of RC-X2): one per image, polyp present (a mask with a polyp pixel) or
absent; the lesion area is the mask's polyp pixels over all pixels, stratified with **our**
training quartiles (unchanged). **The bootstrap clusters by video sequence, not by frame**
(:attr:`PolypGenItem.cluster`).

**Centres (amendment of 2026-12-18).** The release's single frames carry their centre in their
folder; its sequences do not. With the authors' map, a sequence gets the map's centre. Without
it, a sequence gets the centre the release's own files give (:func:`release_centres`; reading of
2026-12-20): its paths, the names of its copies and its own text or CSV file lists, only where
every source that names one agrees. Otherwise (or for a sequence the authors' map does not name)
its images are of unknown centre: they count in the overall analysis, form their own stratum of
the image-reliance subset's draw, and are left out of the analysis without C4 (they might be from
C4). This is a recorded state, not a stop.

**Overlap check** (:func:`heldout_flags`): the held-out filter of D02 amendment 6 against our
training split, with the same settings as for our test (full-view cosine >= F = 0.86 with the
pinned embeddings, or crop correlation >= 0.70, or within 4 dHash bits with crop >= 0.50).
Flagged images are removed and counted per centre. Centre C4 is Oslo (a Norwegian centre, as
our Kvasir sources are), so its counts are reported apart and the external test without C4 is
a pre-registered sensitivity analysis.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from medcompress.data.base import VQASample

IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
HELDOUT_F = 0.86
"""F of the held-out filter (D02 amendment 7), the same as for our filtered test."""
SENSITIVITY_CENTRE = "C4"
"""Oslo: reported apart; the external test without it is a sensitivity analysis."""
_CENTRE = re.compile(r"(?:^|[_\-/])C(\d+)(?:$|[_\-/])", re.IGNORECASE)
_SEQUENCE = re.compile(r"^seq[_\-]?(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class PolypGenItem:
    """One PolypGen image: where it is, its mask (if any), centre, sequence and label."""

    image: str
    mask: str | None
    centre: str
    sequence: str | None
    negative_folder: bool
    video: str | None = None
    """The video the authors' map says two or more sequence folders share (else None)."""

    @property
    def cluster(self) -> str:
        """The bootstrap cluster (amendment of 2026-12-18): the sequence folder, or the video
        the authors' map joins it to; a frame outside a sequence is its own. No centre is part
        of it, so a map cannot change the clusters of folders it does not join."""
        if self.video is not None:
            return f"video:{self.video}"
        if self.sequence is not None:
            return _sequence_folder(self.image)
        return self.image

    @property
    def labelled(self) -> bool:
        """A mask, or a frame of a negative-only folder."""
        return self.mask is not None or self.negative_folder


def centre_of(relative: str) -> str:
    """``C<k>`` of the first centre token in the path ("" if none)."""
    match = _CENTRE.search("/" + relative.replace("\\", "/"))
    return f"C{int(match.group(1))}" if match else ""


def sequence_of(relative: str) -> str | None:
    """The first ``seq<k>`` part of the path, or None."""
    for part in Path(relative).parts[:-1]:
        match = _SEQUENCE.match(part)
        if match:
            return f"seq{int(match.group(1))}"
    return None


def _mask_for(root: Path, image: Path) -> Path | None:
    rel = image.relative_to(root)
    parts = [re.sub("images", "masks", p, flags=re.IGNORECASE) for p in rel.parts[:-1]]
    folder = root.joinpath(*parts) if parts else root
    if folder == image.parent:
        return None
    for stem in (image.stem, f"{image.stem}_mask"):
        for suffix in IMAGE_SUFFIXES:
            candidate = folder / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
    return None


_OVERLAY = re.compile(r"box|overlay", re.IGNORECASE)
_GATHERED = re.compile(r"^imagesAll", re.IGNORECASE)
_CONCATENATED = re.compile(r"concatenat", re.IGNORECASE)
COPY_KINDS: tuple[str, ...] = ("drawn boxes", "gathered", "concatenated")
MAX_UNLABELLED_SHARE = 0.005
"""More than this share of the images without a mask (in a positive folder) stops ``layout``
(reading of the freeze, research lead, 2026-12-20); up to it, they are excluded and counted."""


def second_copy(relative: str) -> str | None:
    """``"concatenated"``, ``"drawn boxes"`` or ``"gathered"`` for a file in one of the
    release's folders of copies (module rules), else None."""
    folders = Path(relative).parts[:-1]
    if any(_CONCATENATED.search(p) for p in folders):
        return "concatenated"
    if any(_OVERLAY.search(p) for p in folders):
        return "drawn boxes"
    if any(_GATHERED.match(p) for p in folders):
        return "gathered"
    return None


def scan(root: Path | str) -> list[PolypGenItem]:
    """Every image under ``root`` with its mask, centre and sequence (see the module rules)."""
    root = Path(root)
    items = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        rel = path.relative_to(root).as_posix()
        if any("mask" in part.lower() for part in Path(rel).parts) or second_copy(rel):
            continue
        mask = _mask_for(root, path)
        items.append(
            PolypGenItem(
                image=rel,
                mask=None if mask is None else mask.relative_to(root).as_posix(),
                centre=centre_of(rel),
                sequence=sequence_of(rel),
                negative_folder=any(p.lower().startswith("negative") for p in Path(rel).parts),
            )
        )
    return items


CENTRES: tuple[str, ...] = tuple(f"C{k}" for k in range(1, 7))
"""PolypGen's six centres (Ali et al., Sci Data 2023)."""
UNKNOWN_CENTRE = "unknown"
"""The centre of an image the release (or the authors' map) gives none for (amendment of
2026-12-18): its own stratum in the subset's draw; left out of the analysis without C4."""


def known_centre(centre: str) -> bool:
    """Whether ``centre`` is one of :data:`CENTRES` (not empty, not unknown)."""
    return str(centre) in CENTRES


def folder_patterns(root: Path | str) -> Counter[tuple[str, str]]:
    """``{(folder with its digits as #, file suffix): files}`` under ``root``: the release's
    structure without a file name or a running number."""
    root = Path(root)
    found: Counter[tuple[str, str]] = Counter()
    for path in root.rglob("*"):
        if path.is_file():
            folder = path.relative_to(root).parent.as_posix()
            found[(re.sub(r"\d+", "#", folder), path.suffix.lower() or "(none)")] += 1
    return found


def _sequence_folder(relative: str) -> str:
    """The path down to the part :func:`sequence_of` read (one video's folder)."""
    parts = Path(relative).parts
    for k, part in enumerate(parts[:-1]):
        if _SEQUENCE.match(part):
            return "/".join(parts[: k + 1])
    return relative


def layout_problems(
    root: Path | str, items: Sequence[PolypGenItem], concatenated: ConcatenatedCheck | None = None
) -> list[str]:
    """Where a release differs from what this module's rules read correctly (counts only); empty:
    it fits. A file that is read wrongly gives no error by itself, so every case that would
    change the external set silently is looked for. Images without a centre are
    :func:`unknown_centres`' recorded state, and what is only recorded :func:`layout_notes`'."""
    if not items:
        return ["no image found"]
    root, out = Path(root), centre_problems(items)
    seen = {i.centre for i in items if i.centre}
    if seen != set(CENTRES):
        out.append(f"centres found: {', '.join(sorted(seen)) or 'none'}; expected C1 to C6")
    gathered, elsewhere = gathered_copies(root, items)
    if len(elsewhere) != len(gathered):
        out.append(
            f"{len(gathered) - len(elsewhere)} of {len(gathered)} files in the imagesAll* folder "
            "are no copy of an image found elsewhere: the loader would leave them out"
        )
    if too_many := unlabelled_problem(items):
        out.append(too_many)
    if not any(i.negative_folder for i in items):
        out.append("no folder named negative*: no frame would count as a negative by its folder")
    both = sum(i.negative_folder and i.mask is not None for i in items)
    if both:
        out.append(f"{both} images under a negative* folder have a mask file")
    shared = sum(n > 1 for n in Counter(i.mask for i in items if i.mask).values())
    if shared:
        out.append(f"{shared} mask files are matched to more than one image")
    concatenated = concatenated_check(root, items) if concatenated is None else concatenated
    if concatenated.files and not concatenated.ok:
        out.append(f"the concatenated copies do not all fit: {concatenated.line()}")
    return out


def unlabelled_problem(items: Sequence[PolypGenItem]) -> str | None:
    """A stop if more than 0.5 % of the images have no exactly matching mask and no negative*
    folder (reading of the freeze, research lead, 2026-12-20); None up to it."""
    unlabelled = sum(not i.labelled for i in items)
    if unlabelled <= MAX_UNLABELLED_SHARE * len(items):
        return None
    return (f"{unlabelled} of {len(items)} images have neither a mask nor a negative* folder: "
            "more than 0.5 % (reading of the freeze, 2026-12-20)")  # fmt: skip


def mask_files(root: Path | str) -> list[str]:
    """The image files in a ``mask`` folder or with ``mask`` in their name (no second copy)."""
    root = Path(root)
    found = []
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if (path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                and any("mask" in part.lower() for part in rel.parts)
                and second_copy(rel.as_posix()) is None):  # fmt: skip
            found.append(rel.as_posix())
    return sorted(found)


def orphan_masks(root: Path | str, items: Sequence[PolypGenItem]) -> int:
    """The mask files matched to no image (counted; reading of the freeze, 2026-12-20)."""
    used = {i.mask for i in items if i.mask}
    return sum(rel not in used for rel in mask_files(root))


def mask_folder_others(root: Path | str) -> Counter[str]:
    """``{folder: files}`` of the files in a ``mask`` folder that are no image (the release's
    ``.txt`` files there): not read, counted by ``describe`` (research lead, 2026-12-20)."""
    root = Path(root)
    found: Counter[str] = Counter()
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if (path.is_file() and path.suffix.lower() not in IMAGE_SUFFIXES
                and any("mask" in part.lower() for part in rel.parts[:-1])
                and second_copy(rel.as_posix()) is None):  # fmt: skip
            found[rel.parent.as_posix()] += 1
    return found


def centre_problems(items: Sequence[PolypGenItem]) -> list[str]:
    """What the centres' rules cannot read (counts only; these stop the check): a single frame
    without a centre (the release's own folders give every single frame one), and a sequence
    folder whose frames give more than one centre, or a centre for some frames only."""
    out = []
    singles = sum(i.sequence is None and not known_centre(i.centre) for i in items)
    if singles:
        out.append(f"{singles} single frames (outside a sequence) have no centre")
    by_folder: dict[str, list[str]] = {}
    for item in items:
        if item.sequence is not None:
            by_folder.setdefault(_sequence_folder(item.image), []).append(item.centre)
    several = sum(len({c for c in cs if c}) > 1 for cs in by_folder.values())
    partly = sum(len({c for c in cs if c}) == 1 and "" in cs for cs in by_folder.values())
    if several:
        out.append(f"{several} sequence folders give their frames more than one centre")
    if partly:
        out.append(f"{partly} sequence folders give a centre to some of their frames only")
    return out


def unknown_centres(items: Sequence[PolypGenItem]) -> str | None:
    """The images of unknown centre, as a sentence (counts only); None: every image has one.
    A recorded state, not a stop (amendment of 2026-12-18, item 2)."""
    unknown = [i for i in items if not known_centre(i.centre)]
    if not unknown:
        return None
    folders = {_sequence_folder(i.image) for i in unknown if i.sequence is not None}
    return (
        f"{len(unknown)} images in {len(folders)} sequence folders have no centre: they count in "
        "the overall analysis only, form the stratum 'unknown' of the subset's draw and are "
        "left out of the analysis without C4 (amendment of 2026-12-18, item 2)"
    )


def layout_notes(root: Path | str, items: Sequence[PolypGenItem]) -> list[str]:
    """What is recorded and does not stop the check (counts only)."""
    out = []
    folders: dict[str, set[str]] = {}
    for item in items:
        if item.video is not None:
            folders.setdefault(item.video, set()).add(_sequence_folder(item.image))
    if folders:  # only where the authors' map says so (amendment of 2026-12-18, item 4)
        out.append(
            f"{len(folders)} clusters join {sum(len(f) for f in folders.values())} sequence "
            "folders: the authors' map says each is one video"
        )
    copies = Counter(
        second_copy(p.relative_to(root).as_posix())
        for p in Path(root).rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    for kind in COPY_KINDS:
        if copies[kind]:
            out.append(f"{copies[kind]} files are second copies ({kind}): not read as images")
    unlabelled = sum(not i.labelled for i in items)
    if unlabelled:
        out.append(f"{unlabelled} of {len(items)} images (at most 0.5 %) have no exactly matching "
                   "mask and no negative* folder: excluded from the external set and counted "
                   "(reading of the freeze, 2026-12-20)")  # fmt: skip
    orphans = orphan_masks(root, items)
    if orphans:
        out.append(f"{orphans} mask files are matched to no image: counted")
    return out


def _sha256(path: Path) -> str:
    stat = Path(path).stat()
    return _sha256_of(str(path), stat.st_size, stat.st_mtime_ns)


@functools.cache
def _sha256_of(path: str, size: int, mtime_ns: int) -> str:
    """One read per file and version: ``layout`` asks for the gathered copies more than once."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest_of(lines: Sequence[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def gathered_copies(
    root: Path | str, items: Sequence[PolypGenItem]
) -> tuple[list[str], dict[str, PolypGenItem]]:
    """The files of the ``imagesAll*`` folder, and for each that is byte for byte an image found
    elsewhere, that image."""
    root = Path(root)
    gathered = sorted(
        rel
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        and second_copy(rel := p.relative_to(root).as_posix()) == "gathered"
    )  # fmt: skip
    if not gathered:
        return [], {}
    known = {_sha256(root / item.image): item for item in items}
    found = {rel: known.get(_sha256(root / rel)) for rel in gathered}
    return gathered, {rel: item for rel, item in found.items() if item is not None}


# ------------------------------------- the concatenated copies (research lead, 2026-12-20)


@dataclass(frozen=True)
class ConcatenatedCheck:
    """Each concatenated copy against its original (counts; no file name leaves it)."""

    files: int
    originals: Mapping[str, PolypGenItem]
    """Copy -> its original: the one image of its group with the copy's file name (stem), or the
    one whose gathered copy has it."""
    by_gathered: int
    without: int
    several: int
    ratios: Mapping[int, int]
    """Width over the original's width -> copies, for those of the same height whose width is a
    whole multiple."""
    height_differs: int
    not_multiple: int
    near: tuple[int, int] = (0, 0)
    """Of the copies with no original by name, how many have a name holding exactly one image's
    name of their group, and how many a name held in exactly one: counts that show the naming,
    never a match (the rule stays exact)."""

    archive_verified: bool = False

    @property
    def passed(self) -> int:
        if self.archive_verified:
            return self.files
        return sum(n for ratio, n in self.ratios.items() if ratio >= 2)

    @property
    def ok(self) -> bool:
        return self.passed == self.files

    def line(self) -> str:
        if self.archive_verified:
            return (
                f"{self.files} previews verified against the pinned v3 extraction; "
                f"{len(self.originals)} exact original links, {self.without} unlinked; "
                f"{self.not_multiple} non-integral widths"
            )
        ratios = ", ".join(f"{r} x {n}" for r, n in sorted(self.ratios.items())) or "none"
        return (
            f"{self.passed} of {self.files} concatenated copies pass (width a whole multiple, 2 "
            f"or more, of the original's, the same height); {len(self.originals)} have one "
            f"original by name ({self.by_gathered} of them through a gathered copy's name), "
            f"{self.without} none, {self.several} several; width ratios {ratios}; height "
            f"differs {self.height_differs}; width no whole multiple {self.not_multiple}"
            + (f"; of those with none, {self.near[0]} have a name holding exactly one image's "
               f"name of their group and {self.near[1]} a name held in exactly one (no match)"
               if self.without else "")
        )  # fmt: skip


def _copy_group(relative: str) -> tuple[str, str] | None:
    """``("centre", "C<k>")`` or ``("sequence", "seq<k>")`` from the folders below the copies'
    folder, else None."""
    parts = Path(relative).parts[:-1]
    below = [p for k, p in enumerate(parts) if any(_CONCATENATED.search(q) for q in parts[:k])]
    for part in below:
        if match := _SEQUENCE.match(part):
            return ("sequence", f"seq{int(match.group(1))}")
        if match := re.fullmatch(r"C(\d+)", part, re.IGNORECASE):
            return ("centre", f"C{int(match.group(1))}")
    return None


def _in_group(item: PolypGenItem, group: tuple[str, str] | None) -> bool:
    if group is None:
        return True
    if group[0] == "centre":
        return item.sequence is None and item.centre == group[1]
    return item.sequence == group[1] and not _sequence_name(item).endswith("_neg")


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:  # the header only
        return image.size


PREVIEW_RECEIPT = "polypgen_v3_previews.sha256"


def preview_digest(root: Path, copies: Sequence[str]) -> str:
    """Bind the relative paths and file contents without publishing individual names."""
    return files_digest({name: _sha256(root / name) for name in copies})


def files_digest(digests: Mapping[str, str]) -> str:
    """SHA-256 over the sorted (relative path, file SHA-256) pairs: the previews' receipt and the
    whole release's digest (:func:`restore_release`)."""
    import hashlib
    import json

    rows = sorted(digests.items())
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _verified_v3(root: Path, copies: Sequence[str]) -> bool:
    receipt = root / PREVIEW_RECEIPT
    if not receipt.is_file() or len(copies) != 3762:
        return False
    return receipt.read_bytes() == preview_digest(root, copies).encode("ascii")


def concatenated_check(root: Path | str, items: Sequence[PolypGenItem]) -> ConcatenatedCheck:
    """Each file of the concatenated copies (``*_Concatenated``) with its original: the one image
    of its group (the folder ``C<k>`` below the copies' folder: single frames of that centre;
    ``seq<k>``: that positive sequence's frames) whose file name has the copy's stem, or else the
    one whose gathered copy (``imagesAll*``, byte for byte an image) has it; for releases without a
    verified v3 receipt its width must be a whole multiple, 2 or more, of the original's, at the
    same height (image and mask side by side, research lead, 2026-12-20). Any copy that fails stops
    ``layout``."""
    root = Path(root)
    copies = sorted(
        rel for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        and second_copy(rel := p.relative_to(root).as_posix()) == "concatenated"
    )  # fmt: skip
    if not copies:
        return ConcatenatedCheck(0, {}, 0, 0, 0, {}, 0, 0)
    by_stem: dict[str, list[PolypGenItem]] = {}
    for item in items:
        by_stem.setdefault(Path(item.image).stem, []).append(item)
    _, gathered = gathered_copies(root, items)
    by_gathered_stem: dict[str, list[PolypGenItem]] = {}
    for rel, item in gathered.items():
        by_gathered_stem.setdefault(Path(rel).stem, []).append(item)
    originals: dict[str, PolypGenItem] = {}
    through, without, several = 0, 0, 0
    ratios: Counter[int] = Counter()
    height, not_multiple = 0, 0
    holding, held = 0, 0
    for rel in copies:
        group, stem = _copy_group(rel), Path(rel).stem
        found = [i for i in by_stem.get(stem, []) if _in_group(i, group)]
        if not found:
            found = list({i.image: i for i in by_gathered_stem.get(stem, [])
                          if _in_group(i, group)}.values())  # fmt: skip
            through += len(found) == 1
        if len(found) != 1:
            without += not found
            several += len(found) > 1
            if not found:  # the naming, in counts only
                names = [Path(i.image).stem for i in items if _in_group(i, group)]
                holding += sum(n in stem for n in names) == 1
                held += sum(stem in n for n in names) == 1
            continue
        originals[rel] = found[0]
        width, tall = _image_size(root / rel)
        o_width, o_tall = _image_size(root / found[0].image)
        if tall != o_tall:
            height += 1
        elif width % o_width:
            not_multiple += 1
        else:
            ratios[width // o_width] += 1
    # The pinned release contains one preview without an exact stem. Never infer a
    # centre or a label from it. Only the exact matches above feed release_centres.
    verified = (
        len(originals) == 3761
        and len({i.image for i in originals.values()}) == 3761
        and without == 1
        and several == 0
        and height == 0
        and not_multiple == 3761
        and _verified_v3(root, copies)
    )
    return ConcatenatedCheck(len(copies), originals, through, without, several, dict(ratios),
                             height, not_multiple, (holding, held), verified)  # fmt: skip


# ------------------------------------------- the authors' map (amendment of 2026-12-18, item 1)

_PUBLISHED_SEQUENCE = re.compile(r"^seq\d+(_neg)?$")


class CentreMapError(ValueError):
    """The authors' map cannot be applied as it is (the check stops)."""


@dataclass(frozen=True)
class CentreMap:
    """The authors' sequence-to-centre map: ``centres`` by published sequence name (``seq5``,
    ``seq5_neg``), the groups of names that are ``same_video``, its ``source`` (recorded) and
    the SHA-256 of its file."""

    source: str
    centres: Mapping[str, str]
    same_video: tuple[tuple[str, ...], ...]
    sha256: str


def read_centre_map(path: Path | str) -> CentreMap:
    """The map from a JSON file: ``{"source": "...", "centres": {"seq5": "C5", ...},
    "same_video": [["seq1", "seq1_neg"], ...]}`` (``same_video`` optional). ``source`` says
    where it comes from (the authors' answer and its date, or the release's own file); it is
    committed, so it may not hold an address."""
    import hashlib
    import json

    data = Path(path).read_bytes()
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CentreMapError(f"the centre map is not JSON: {exc}") from exc
    source = str(raw.get("source") or "").strip()
    if not source:
        raise CentreMapError("the centre map has no source (where it comes from)")
    if "@" in source:
        raise CentreMapError("the centre map's source holds an address: it is committed")
    centres = {str(k): str(v) for k, v in dict(raw.get("centres") or {}).items()}
    groups = tuple(tuple(str(n) for n in g) for g in raw.get("same_video") or ())
    named = [*centres, *(n for g in groups for n in g)]
    if bad := sorted({n for n in named if not _PUBLISHED_SEQUENCE.match(n)}):
        raise CentreMapError(f"not a sequence folder's name: {', '.join(bad)}")
    if bad := sorted({c for c in centres.values() if c not in CENTRES}):
        raise CentreMapError(f"not a centre C1 to C6: {', '.join(bad)}")
    flat = [n for g in groups for n in g]
    if len(flat) != len(set(flat)) or any(len(g) < 2 for g in groups):
        raise CentreMapError("same_video: groups of two or more names, each name once")
    for group in groups:
        if len({centres[n] for n in group if n in centres}) > 1:
            raise CentreMapError(f"one video with two centres: {', '.join(group)}")
    return CentreMap(source, centres, groups, hashlib.sha256(data).hexdigest())


def apply_centre_map(
    items: Sequence[PolypGenItem], centre_map: CentreMap | None
) -> list[PolypGenItem]:
    """The items with the map's centres and videos (None: unchanged). Stops if the map names a
    sequence the release does not have, or gives a sequence another centre than its path."""
    from dataclasses import replace

    if centre_map is None:
        return list(items)
    present = {_sequence_name(i) for i in items if i.sequence is not None}
    named = set(centre_map.centres) | {n for g in centre_map.same_video for n in g}
    if absent := sorted(named - present):
        raise CentreMapError(f"the map names {len(absent)} sequences the release does not have: "
                             f"{', '.join(absent)}")  # fmt: skip
    video = {n: "+".join(g) for g in centre_map.same_video for n in g}
    out, clashes = [], set()
    for item in items:
        if item.sequence is None:
            out.append(item)
            continue
        name = _sequence_name(item)
        mapped = centre_map.centres.get(name, "")
        if mapped and item.centre and item.centre != mapped:
            clashes.add(name)
        out.append(replace(item, centre=item.centre or mapped, video=video.get(name)))
    if clashes:
        raise CentreMapError(f"the map gives {len(clashes)} sequences another centre than their "
                             f"path: {', '.join(sorted(clashes))}")  # fmt: skip
    for group in centre_map.same_video:
        centres = {i.centre for i in out if i.video == "+".join(group) and i.centre}
        if len(centres) > 1:
            raise CentreMapError(f"one video with two centres: {', '.join(group)}")
    return out


def centre_record(
    rows: Sequence[Mapping[str, Any]], centre_map: CentreMap | None,
    release: ReleaseCentres | None = None,
) -> dict[str, Any]:  # fmt: skip
    """What the frozen record says about the centres (amendment of 2026-12-18): the branch, the
    map's source and SHA-256, the images and clusters of unknown centre, and without the map the
    centres the release gives (reading of 2026-12-20: per sequence, the conflicts, each source's
    digest; branch ``release-internal`` if it gives any)."""
    unknown = [r for r in rows if not known_centre(str(r["centre"]))]
    if centre_map:
        branch = "the authors' map (item 1)"
    else:
        branch = "release-internal" if release and release.centres else "no map (item 2)"
    record = {
        "branch": branch,
        "map": None if centre_map is None else {
            "source": centre_map.source, "sha256": centre_map.sha256,
            "sequences": len(centre_map.centres), "same_video_groups": len(centre_map.same_video),
        },
        "unknown_centre": {"images": len(unknown),
                           "clusters": len({str(r["cluster"]) for r in unknown})},
    }  # fmt: skip
    if release is not None and centre_map is None:
        record["release"] = release.record()
    return record


# ------------------------------- the centres the release itself gives (reading of 2026-12-20)

RELEASE_SOURCES: tuple[str, ...] = ("paths", "gathered copies", "concatenated copies", "documents")
"""The release's own files that may name a sequence's centre (reading of the amendment of
2026-12-18, research lead, 2026-12-20); not Figure 7, nothing outside the release."""
_NAME = re.compile(r"[\w\-./]+")
"""A name: letters, digits, ``_``, ``-``, ``.`` and ``/``; anything else (a space, a comma, a
backslash, ...) separates names."""
_CENTRE_TOKEN = re.compile(r"(?<![^_\-./])C([1-6])(?![^_\-./])")
"""An exact centre token (readings of 2026-12-20): uppercase ``C1`` to ``C6`` set off by ``_``,
``-``, ``.``, ``/`` or the start or end of the name; never a substring (``c1``, ``XC1Y``)."""
_SEQUENCE_TOKEN = re.compile(r"(?<![^_\-./])(?i:seq)[_\-]?(\d+)(_neg)?(?![^_\-./])")
"""``seq<k>`` or ``seq<k>_neg``, set off the same way (``seq`` in any case)."""


def centre_tokens(text: str) -> set[str]:
    """The centres ``text`` names by the exact token rule (research lead, 2026-12-20)."""
    return {f"C{m.group(1)}" for name in _NAME.findall(text) for m in _CENTRE_TOKEN.finditer(name)}


def sequence_tokens(text: str) -> set[str]:
    """The sequences (``seq<k>``, ``seq<k>_neg``) ``text`` names by the same rule."""
    return {
        f"seq{int(m.group(1))}{'_neg' if m.group(2) else ''}"
        for name in _NAME.findall(text) for m in _SEQUENCE_TOKEN.finditer(name)
    }  # fmt: skip


@dataclass(frozen=True)
class ReleaseCentres:
    """The centres the release's own files give its sequences (by published name)."""

    named: Mapping[str, Mapping[str, tuple[str, ...]]]
    """Sequence -> source -> the centres that source names for it (empty: none)."""
    sources: Mapping[str, Any]
    """Each source's digest and counts (no file name)."""
    frames: Mapping[str, int]
    """Sequence -> its frames."""

    @property
    def centres(self) -> dict[str, str]:
        """The sequences every naming source agrees on, with that centre."""
        out = {}
        for sequence, by_source in self.named.items():
            found = {c for cs in by_source.values() for c in cs}
            if len(found) == 1:
                out[sequence] = found.pop()
        return out

    @property
    def conflicts(self) -> dict[str, list[str]]:
        """The sequences whose sources name more than one centre: unknown centre."""
        out = {}
        for sequence, by_source in self.named.items():
            found = sorted({c for cs in by_source.values() for c in cs})
            if len(found) > 1:
                out[sequence] = found
        return out

    def record(self) -> dict[str, Any]:
        centres = self.centres
        per_centre = Counter()
        for sequence, centre in centres.items():
            per_centre[centre] += self.frames[sequence]
        return {"sequences": dict(sorted(centres.items())),
                "conflicts": dict(sorted(self.conflicts.items())),
                "frames_per_centre": dict(sorted(per_centre.items())),
                "sources": dict(self.sources)}  # fmt: skip

    def lines(self) -> list[str]:
        """What ``layout`` prints (counts and sequence names only)."""
        centres, conflicts = self.centres, self.conflicts
        negative = [s for s in self.named if s.endswith("_neg")]
        positive = [s for s in self.named if not s.endswith("_neg")]
        combos = Counter(
            "+".join(k for k in RELEASE_SOURCES if self.named[s].get(k)) for s in centres
        )
        named = {k: sum(bool(self.named[s].get(k)) for s in self.named) for k in RELEASE_SOURCES}
        per_centre = self.record()["frames_per_centre"]
        documents = self.sources.get("documents", [])
        used = sum(d["lines_used"] for d in documents)
        left_out = sum(d["lines_left_out"] for d in documents)
        return [
            f"{sum(s in centres for s in positive)} of {len(positive)} positive and "
            f"{sum(s in centres for s in negative)} of {len(negative)} negative sequences get a "
            f"centre; {len(conflicts)} conflicts (centre unknown)"
            + (f": {', '.join(sorted(conflicts))}" if conflicts else ""),
            "sequences named by: " + ", ".join(f"{k} {n}" for k, n in named.items()),
            "the centre comes from: "
            + (", ".join(f"{k} {n}" for k, n in sorted(combos.items())) or "no source"),
            "frames given a centre: "
            + (", ".join(f"{c} {n}" for c, n in per_centre.items()) or "none"),
            f"documents: {len(documents)} read; lines naming one sequence and one centre {used}, "
            f"lines left out (several sequences or centres, or positive or negative unclear) "
            f"{left_out}",
        ]


def _documents(root: Path) -> list[Path]:
    """The release's own text and CSV files: not in a box, mask or copies' folder."""
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".txt", ".csv")
        and not any(re.search(r"bbox|mask", part, re.IGNORECASE)
                    for part in p.relative_to(root).parts[:-1])
        and second_copy(p.relative_to(root).as_posix()) is None
    )  # fmt: skip


def _named_in_line(line: str) -> tuple[str, str] | None | bool:
    """``(sequence, centre)`` if the line names exactly one sequence (positive or negative clear)
    and exactly one centre, by the exact token rule; False if it names some but not so; None if it
    names neither."""
    sequences, centres = sequence_tokens(line), centre_tokens(line)
    if not sequences or not centres:
        return None
    unclear = all(not s.endswith("_neg") for s in sequences) and re.search(
        "negative", line, re.IGNORECASE
    )
    if len(sequences) != 1 or len(centres) != 1 or unclear:
        return False
    return sequences.pop(), centres.pop()


def release_centres(
    root: Path | str, items: Sequence[PolypGenItem],
    concatenated: ConcatenatedCheck | None = None,
) -> ReleaseCentres:  # fmt: skip
    """Where the release's own files name a sequence's centre (reading of the amendment of
    2026-12-18, research lead, 2026-12-20), by source: ``paths`` (a frame's whole path, its file
    name included), ``gathered copies`` and ``concatenated copies`` (the file name of a copy of one
    of its frames), ``documents`` (a line of the release's text or CSV files naming exactly one
    sequence and one centre). A centre is read only from an exact token (:func:`centre_tokens`);
    a path or name holding two centres names both. A sequence gets a centre only if every
    source that names one agrees (:attr:`ReleaseCentres.centres`). The digest of a source with no
    file of its own is over the sorted paths it read."""
    root = Path(root)
    frames: dict[str, list[PolypGenItem]] = {}
    for item in items:
        if item.sequence is not None:
            frames.setdefault(_sequence_name(item), []).append(item)
    named: dict[str, dict[str, set[str]]] = {s: {} for s in frames}

    def add(source: str, sequence: str, centre: str) -> None:
        if centre and sequence in named:
            named[sequence].setdefault(source, set()).add(centre)

    paths = [i.image for group in frames.values() for i in group]
    for item in (i for group in frames.values() for i in group):
        for centre in centre_tokens(item.image):
            add("paths", _sequence_name(item), centre)
    sources: dict[str, Any] = {"paths": {"sha256": _digest_of(paths), "files": len(paths)}}
    _, gathered = gathered_copies(root, items)
    concatenated = concatenated_check(root, items) if concatenated is None else concatenated
    for source, copies in (("gathered copies", gathered),
                           ("concatenated copies", concatenated.originals)):  # fmt: skip
        read = [rel for rel, item in copies.items() if item.sequence is not None]
        for rel in read:
            for centre in centre_tokens(Path(rel).name):
                add(source, _sequence_name(copies[rel]), centre)
        sources[source] = {"sha256": _digest_of(read), "files": len(read)}
    documents = []
    for path in _documents(root):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        used = left_out = 0
        seen = set()
        for line in lines:
            found = _named_in_line(line)
            if found is None:
                continue
            if found is False or found[0] not in named:
                left_out += 1
                continue
            used += 1
            seen.add(found[0])
            add("documents", *found)
        documents.append({"sha256": _sha256(path), "lines": len(lines), "lines_used": used,
                          "lines_left_out": left_out, "sequences": len(seen)})  # fmt: skip
    sources["documents"] = sorted(documents, key=lambda d: d["sha256"])
    for source in RELEASE_SOURCES:
        if isinstance(sources[source], dict):
            sources[source]["sequences"] = sum(bool(n.get(source)) for n in named.values())
    return ReleaseCentres(
        {s: {k: tuple(sorted(v)) for k, v in by.items()} for s, by in named.items()},
        sources, {s: len(g) for s, g in frames.items()},
    )  # fmt: skip


def apply_release_centres(
    items: Sequence[PolypGenItem], release: ReleaseCentres
) -> list[PolypGenItem]:
    """The items with the centre the release gives their sequence, or none (unknown) where it
    gives none or its sources conflict: this replaces a centre read from a frame's own path."""
    from dataclasses import replace

    centres = release.centres
    return [
        item if item.sequence is None
        else replace(item, centre=centres.get(_sequence_name(item), ""))
        for item in items
    ]  # fmt: skip


# ------------------------------------------- where a sequence's centre could be read (RC-X2 3b)

FIGURE_7: Mapping[str, str] = {
    **{f"seq{k}": "C4" for k in (1, 2, 3, 6, 10)},
    **{"seq5": "C5", "seq11": "C3", "seq12": "C2", "seq13": "C2", "seq16": "C6", "seq23": "C6"},
    **{f"seq{k}_neg": "C4" for k in (1, 2, 3, 8, 9, 10)},
    **{f"seq{k}_neg": "C1" for k in range(4, 8)},
    **{f"seq{k}_neg": "C5" for k in range(11, 14)},
    **{f"seq{k}_neg": "C6" for k in range(14, 24)},
}
"""Centre by the colour of the sequence's mark in Figure 7 of arXiv 2106.04463v3 (read from the
figure's pixels, 2026-12-17): every negative sequence, 11 of the 23 positive ones. **No analysis
uses it**: :func:`centre_search` only compares it with the paper's totals; using it would be an
amendment, and the amendment of 2026-12-18 (item 3) says it is not used."""
PAPER_SEQUENCE_FRAMES: Mapping[str, Mapping[str, int]] = {
    "positive": {"C1": 228, "C2": 865, "C3": 0, "C4": 450, "C5": 250, "C6": 432},
    "negative": {"C1": 223, "C4": 1566, "C5": 731, "C6": 1755},
}
"""Sequence frames per centre by the same paper. Positive: C2, C4 and C6 as its text gives them;
C1, C3 and C5 are the text's total of the centre minus Figure 6's accepted single frames (they add
up to its 2,225). Negative: Figure 2a, where the share of C6's colour is labelled "C5"."""
_DOCUMENTS: tuple[str, ...] = (".csv", ".txt", ".md", ".json", ".xml", ".yaml", ".yml")
_SEQUENCE_WORD = re.compile(r"seq[_\-]?\d+", re.IGNORECASE)
_CENTRE_WORD = re.compile(r"(?<![A-Za-z0-9])C[1-6](?![0-9])")


def _sequence_name(item: PolypGenItem) -> str:
    """``seq<k>`` or ``seq<k>_neg``: the published name of the item's sequence folder."""
    negative = item.negative_folder or _sequence_folder(item.image).lower().endswith("_neg")
    return f"{item.sequence}{'_neg' if negative else ''}"


def centre_search(root: Path | str, items: Sequence[PolypGenItem]) -> list[str]:
    """Where the release itself ties a sequence to a centre, as lines of counts (no file name):
    its paths, the names of the gathered copies, its documents; then the frames per sequence, and
    the colours of the paper's Figure 7 against the paper's totals."""
    root = Path(root)
    by_sequence: dict[str, list[PolypGenItem]] = {}
    for item in items:
        if item.sequence is not None:
            by_sequence.setdefault(_sequence_name(item), []).append(item)
    if not by_sequence:
        return ["no sequence folder found"]

    def stem(relative: str) -> str:
        return Path(relative).with_suffix("").as_posix()

    def tied(names: Mapping[str, list[str]]) -> str:
        centres = {s: {centre_of(stem(n)) for n in ns} - {""} for s, ns in names.items()}
        one = sum(len(c) == 1 for c in centres.values())
        several = sum(len(c) > 1 for c in centres.values())
        return f"{one} of {len(by_sequence)} sequences tied to one centre, {several} to several"

    _, copies = gathered_copies(root, items)
    named: dict[str, list[str]] = {}
    for rel, item in copies.items():
        if item.sequence is not None:
            named.setdefault(_sequence_name(item), []).append(rel)
    documents = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() not in IMAGE_SUFFIXES
        and not any(re.match(r"bbox", part, re.IGNORECASE) for part in p.relative_to(root).parts)
    ]  # fmt: skip
    readable = [p for p in documents if p.suffix.lower() in _DOCUMENTS]
    lines = [
        "paths: " + tied({s: [i.image for i in group] for s, group in by_sequence.items()}),
        "names of the gathered copies: " + tied(named),
        f"documents (no image, no box file): {len(documents)}, {len(readable)} of them read",
    ]
    for path in sorted(readable):
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
        both = [t for t in text if _SEQUENCE_WORD.search(t) and _CENTRE_WORD.search(t)]
        video = sum(bool(re.search(r"same (video|patient)", t, re.IGNORECASE)) for t in text)
        folder = path.relative_to(root).parent.name or "(top)"
        line = (f"  a {path.suffix.lower()} in {folder}: {len(text)} lines, {len(both)} with a "
                f"sequence and a centre, {video} with 'same video' or 'same patient'")  # fmt: skip
        if path.suffix.lower() == ".csv" and text:
            head = [c.strip().strip('"') for c in text[0].split(",")]
            words = [c for c in head if re.fullmatch(r"[A-Za-z][A-Za-z _()%-]{0,40}", c)]
            line += f"; columns: {', '.join(words) if len(words) == len(head) else '(no header)'}"
        lines.append(line)
    frames = {s: len(group) for s, group in by_sequence.items()}
    order = sorted(frames, key=lambda s: (s.endswith("_neg"), int(re.findall(r"\d+", s)[0])))
    lines.append("frames per sequence: " + ", ".join(f"{s} {frames[s]}" for s in order))
    for kind, totals in PAPER_SEQUENCE_FRAMES.items():
        mine = [s for s in order if s.endswith("_neg") == (kind == "negative")]
        shown = [s for s in mine if s in FIGURE_7]
        found = Counter()
        for s in shown:
            found[FIGURE_7[s]] += frames[s]
        pairs = ", ".join(f"{c} {found[c]} of {totals.get(c, 0)}" for c in CENTRES
                          if found[c] or totals.get(c))  # fmt: skip
        lines.append(
            f"{kind} sequences by Figure 7's colours ({len(shown)} of {len(mine)} shown), frames "
            f"against the paper's total: {pairs}; {sum(frames[s] for s in mine if s not in shown)} "
            "frames in sequences the figure does not show"
        )
    return lines


def link_images(root: Path | str, items: Sequence[PolypGenItem], folder: Path | str) -> int:
    """Links to the images alone (no masks, hashed names) in ``folder``: the dHash overlap count
    reads every image file it is given, so the release's root would count its masks as images."""
    root, folder = Path(root).resolve(), Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for item in items:
        source = root / item.image
        target = folder / f"{sample_id_of(item.image)}{source.suffix.lower()}"
        try:
            target.symlink_to(source)
        except OSError:  # no symlink right (Windows): a hard link
            target.hardlink_to(source)
    return len(items)


def polyp_area(root: Path | str, item: PolypGenItem) -> float:
    """The polyp pixels over all pixels of the item's mask (0 for a negative frame)."""
    from medcompress.data.masks import lesion_area_fraction, load_mask

    if item.mask is None:
        return 0.0
    return lesion_area_fraction(load_mask(str(Path(root) / item.mask)))


def describe_rows(
    items: Sequence[PolypGenItem], areas: Mapping[str, float] | None = None,
    root: Path | str | None = None,
) -> list:  # fmt: skip
    """Aggregate counts (results schema, experiment ``DATA``): per centre the images, masks,
    sequences, clusters, unlabelled frames and, with ``areas``, positives and negatives; with
    ``root``, the masks matched to no image and the files in mask folders that are no image, in
    all and per folder (research lead, 2026-12-20)."""
    rows: list[dict[str, Any]] = []

    def row(metric: str, value: float) -> None:
        rows.append({"experiment": "DATA", "budget": "", "seed": 0, "metric": metric,
                     "value": float(value)})  # fmt: skip

    by_centre: dict[str, list[PolypGenItem]] = {}
    for item in items:
        by_centre.setdefault(item.centre or UNKNOWN_CENTRE, []).append(item)
    row("polypgen:images", len(items))
    row("polypgen:clusters", len({i.cluster for i in items}))
    for centre, group in sorted(by_centre.items()):
        row(f"polypgen:images:{centre}", len(group))
        row(f"polypgen:with_mask:{centre}", sum(i.mask is not None for i in group))
        row(f"polypgen:sequences:{centre}",
            len({_sequence_folder(i.image) for i in group if i.sequence}))  # fmt: skip
        row(f"polypgen:clusters:{centre}", len({i.cluster for i in group}))
        row(f"polypgen:unlabelled:{centre}", sum(not i.labelled for i in group))
        if areas is not None:
            labelled = [i for i in group if i.labelled]
            row(f"polypgen:positives:{centre}", sum(areas.get(i.image, 0.0) > 0 for i in labelled))
            row(f"polypgen:negatives:{centre}", sum(areas.get(i.image, 0.0) == 0 for i in labelled))
    if root is not None:
        row("polypgen:orphan_masks", orphan_masks(root, items))
        others = mask_folder_others(root)
        row("polypgen:non_images_in_mask_folders", sum(others.values()))
        for folder, count in sorted(others.items()):
            row(f"polypgen:non_images_in_mask_folders:{folder}", count)
    return rows


def heldout_flags(
    external: Sequence[str],
    train: Sequence[str],
    fingerprints: Mapping[str, str],
    signatures: Mapping[str, Any],
    embeddings: Mapping[str, Any],
    images: Sequence[str],
    crop: Any,
) -> dict[str, dict[str, bool]]:
    """``{external image: {reason: removed}}`` by the held-out filter against ``train``.

    Keys of the mappings are the image keys of both sets (external and ours must not collide);
    ``embeddings["full"]`` has one row per key of ``images``.
    """
    from medcompress.data.heldout_filter import HeldoutFilter, heldout_neighbours

    neighbours = heldout_neighbours(
        {"train": list(train), "test": list(external)}, fingerprints, signatures, crop,
        embeddings, images,
    )  # fmt: skip
    rule = HeldoutFilter(HELDOUT_F)
    return {path: rule.reasons(neighbours, path) for path in external}


def overlap_rows(items: Sequence[PolypGenItem], flags: Mapping[str, Mapping[str, bool]]) -> list:
    """Counts of the overlap check per centre (removed in all, and by reason)."""
    rows = []
    removed = Counter()
    reasons = Counter()

    def centre(item: PolypGenItem) -> str:
        return item.centre or UNKNOWN_CENTRE

    for item in items:
        why = flags.get(item.image) or {}
        if any(why.values()):
            removed[centre(item)] += 1
            for reason, hit in why.items():
                reasons[(centre(item), reason)] += int(hit)
    for name in sorted({centre(i) for i in items}):
        total = sum(centre(i) == name for i in items)
        rows.append(("polypgen:heldout_removed:" + name, removed[name]))
        rows.append(("polypgen:heldout_checked:" + name, total))
        for reason in ("cosine", "crop", "dhash"):
            rows.append((f"polypgen:heldout_removed_by:{reason}:{name}", reasons[(name, reason)]))
    rows.append(("polypgen:heldout_removed", sum(removed.values())))
    rows.append(("polypgen:heldout_f", HELDOUT_F))
    return [{"experiment": "DATA", "budget": "", "seed": 0, "metric": m, "value": float(v)}
            for m, v in rows]  # fmt: skip


# ------------------------------------------------------------------ part B: the frozen set

EXTERNAL_SPLIT = "external_test"
"""The evaluation's split name of PolypGen (RC-X2 part B)."""
EXTERNAL_FINDINGS: tuple[str, ...] = ("polyp",)
"""The findings PolypGen labels (its masks): the other two have no labels there."""
EXTERNAL_SUITES: tuple[str, ...] = ("clinical", "small_findings", "image_reliance", "calibration")
"""The suites scored on PolypGen (decision of 2026-12-13): no free-text suite (no QA text)."""
SET_FILE = "external_test.csv"
"""The frozen set, in the private folder (it holds file names: never committed)."""
SET_FIELDS: tuple[str, ...] = (
    "sample_id", "image", "mask", "centre", "sequence", "cluster", "area", "present", "reliance",
)  # fmt: skip
RELIANCE_MAX = 1000
"""The image-reliance passes and the mask audit run on at most this many images of the frozen
set (amendment of 2026-12-14); the probe pass runs on all of them."""
RELIANCE_SEED = 0
"""The seed of the subset's draw (amendment of 2026-12-14): drawn once, at freeze time."""
FROZEN_RECORD = Path("data") / "polypgen_external.json"
"""Under ``results/``: the frozen set's digest and size (no file name), committed."""
ID_PREFIX = "pg-"  # no colon: an internal id is ``<img_id>:<hash>``


def sample_id_of(image: str) -> str:
    """``pg-`` and 16 hex digits of the SHA-256 of the image's path below the root: no file name
    leaves the machine in an outcomes file, a results row or a committed list."""
    import hashlib

    return ID_PREFIX + hashlib.sha256(image.encode("utf-8")).hexdigest()[:16]


def freeze_rows(
    items: Sequence[PolypGenItem], areas: Mapping[str, float], removed: Collection[str]
) -> list[dict[str, Any]]:
    """The external set: labelled items not removed by the held-out filter, one row each
    (:data:`SET_FIELDS`), in path order. ``areas``: polyp area of every labelled item."""
    rows = []
    for item in items:
        if not item.labelled or item.image in removed:
            continue
        area = float(areas[item.image])
        rows.append({
            "sample_id": sample_id_of(item.image), "image": item.image,
            "mask": item.mask if area > 0 else "", "centre": item.centre or UNKNOWN_CENTRE,
            "sequence": item.sequence or "", "cluster": item.cluster,
            "area": area, "present": area > 0,
        })  # fmt: skip
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("two PolypGen images share a hashed id: use more digits")
    subset = reliance_subset(rows)
    for row in rows:
        row["reliance"] = row["sample_id"] in subset
    return rows


def reliance_subset(
    rows: Sequence[Mapping[str, Any]], size: int | None = None, seed: int = RELIANCE_SEED
) -> set[str]:
    """The ids of the image-reliance subset (amendment of 2026-12-14): every image if the set
    has ``size`` or fewer; otherwise ``size`` images stratified by centre and label in
    proportion (images of unknown centre are their own stratum, amendment of 2026-12-18;
    floor of each stratum's share, the rest to the largest remainders, ties by
    stratum), drawn with one generator seeded ``seed`` over the strata in order, the images of
    a stratum sorted by id. It depends on the frozen set alone."""
    import numpy as np

    size = RELIANCE_MAX if size is None else size
    if len(rows) <= size:
        return {str(r["sample_id"]) for r in rows}
    strata: dict[tuple[str, bool], list[str]] = {}
    for row in rows:
        key = (str(row["centre"]) or UNKNOWN_CENTRE, _truthy(row["present"]))
        strata.setdefault(key, []).append(str(row["sample_id"]))
    keys = sorted(strata)
    shares = {k: size * len(strata[k]) / len(rows) for k in keys}
    quota = {k: int(shares[k]) for k in keys}
    left = size - sum(quota.values())
    for k in sorted(keys, key=lambda k: (-(shares[k] - quota[k]), k))[:left]:
        quota[k] += 1
    rng = np.random.default_rng(seed)
    chosen: set[str] = set()
    for k in keys:
        ids = sorted(strata[k])
        picked = rng.choice(len(ids), size=quota[k], replace=False)
        chosen.update(ids[int(i)] for i in picked)
    return chosen


def subset_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 over the sorted ids of the image-reliance subset (committed and checked)."""
    import hashlib

    ids = sorted(str(r["sample_id"]) for r in rows if _truthy(r["reliance"]))
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def set_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 over the sorted (id, label, cluster, centre, area) of the set: what the scoring
    checks against the committed record (no file name enters it)."""
    import hashlib

    lines = sorted(
        f"{r['sample_id']}\t{int(_truthy(r['present']))}\t"
        f"{sample_id_of(str(r['cluster']))}\t{r['centre']}\t{float(r['area']):.9g}"
        for r in rows
    )
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _truthy(value: Any) -> bool:
    return value is True or str(value).strip().lower() in ("1", "true", "yes")


def freeze_counts(
    rows: Sequence[Mapping[str, Any]], q1: float, removed: int = 0, unlabelled: int = 0
) -> list[dict[str, Any]]:
    """Counts of the frozen set (results schema): images, positives, negatives, small positives
    (area below our training q1), clusters; in all, without C4 (``:without_C4``: C4 and the images
    of unknown centre left out, as in the sensitivity analysis; 2026-12-20) and per centre; and the
    labelled images the held-out filter removed and the unlabelled ones left out."""
    out: list[dict[str, Any]] = []

    def add(metric: str, group: Sequence[Mapping[str, Any]]) -> None:
        positive = [r for r in group if _truthy(r["present"])]
        for name, value in (
            ("images", len(group)), ("positives", len(positive)),
            ("negatives", len(group) - len(positive)),
            ("small_positives", sum(float(r["area"]) < q1 for r in positive)),
            ("clusters", len({r["cluster"] for r in group})),
            ("reliance_subset_images", sum(_truthy(r["reliance"]) for r in group)),
            ("reliance_subset_positives",
             sum(_truthy(r["reliance"]) for r in positive)),
        ):  # fmt: skip
            row = {"experiment": "DATA", "budget": "", "seed": 0, "value": float(value)}
            out.append({**row, "metric": f"polypgen_external:{name}{metric}"})

    add("", rows)
    kept = [r for r in rows if known_centre(str(r["centre"])) and r["centre"] != SENSITIVITY_CENTRE]
    add(f":without_{SENSITIVITY_CENTRE}", kept)
    for centre in sorted({str(r["centre"]) or "unknown" for r in rows}):
        add(f":{centre}", [r for r in rows if (str(r["centre"]) or "unknown") == centre])
    for name, value in (("removed_by_filter", removed), ("unlabelled_left_out", unlabelled)):
        out.append({"experiment": "DATA", "budget": "", "seed": 0, "value": float(value),
                    "metric": f"polypgen_external:{name}"})  # fmt: skip
    return out


def write_set(folder: Path | str, rows: Sequence[Mapping[str, Any]]) -> Path:
    """The private list (file names inside: outside the repository only)."""
    import csv

    path = Path(folder) / SET_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SET_FIELDS))
        writer.writeheader()
        writer.writerows({k: r[k] for k in SET_FIELDS} for r in rows)
    return path


def read_set(folder: Path | str) -> list[dict[str, Any]]:
    """The private list written by :func:`write_set`."""
    import csv

    path = Path(folder) / SET_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no frozen PolypGen set at {path} (scripts/polypgen.py freeze)")
    with path.open(encoding="utf-8", newline="") as handle:
        return [dict(r) for r in csv.DictReader(handle)]


def unlabelled_record(root: Path | str, items: Sequence[PolypGenItem]) -> dict[str, Any]:
    """The images excluded for want of a mask, by hashed id, and the masks matched to no image
    (reading of the freeze, research lead, 2026-12-20): committed, no file name."""
    left_out = sorted(sample_id_of(i.image) for i in items if not i.labelled)
    return {"images": len(left_out), "ids": left_out, "orphan_masks": orphan_masks(root, items)}


def write_record(
    results_root: Path | str, rows: Sequence[Mapping[str, Any]],
    centre_map: CentreMap | None = None, release: ReleaseCentres | None = None,
    unlabelled: Mapping[str, Any] | None = None,
) -> Path:  # fmt: skip
    """The committed record of the frozen set: digest and size, no file name; the centres'
    branch (:func:`centre_record`); and the images left out without a mask
    (:func:`unlabelled_record`)."""
    import json

    path = Path(results_root) / FROZEN_RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"digest": set_digest(rows), "images": len(rows),
              "positives": sum(_truthy(r["present"]) for r in rows),
              # the image-reliance subset (amendment of 2026-12-14)
              "reliance_subset": {"digest": subset_digest(rows),
                                  "images": sum(_truthy(r["reliance"]) for r in rows)},
              "centres": centre_record(rows, centre_map, release)}  # fmt: skip
    if unlabelled is not None:
        record["unlabelled_left_out"] = dict(unlabelled)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def external_samples(rows: Sequence[Mapping[str, Any]]) -> list[VQASample]:
    """One sample per image of the frozen set, as the evaluation scores the internal tests: the
    finding polyp, present or absent; the mask and area of a positive; the hashed cluster and
    the centre in the metadata (the bootstrap draws whole video sequences)."""
    from medcompress.data.base import VQASample

    samples = []
    for row in rows:
        present = _truthy(row["present"])
        samples.append(
            VQASample(
                sample_id=str(row["sample_id"]), dataset="polypgen", image_path=str(row["image"]),
                question="", answer="", split=EXTERNAL_SPLIT,
                findings={EXTERNAL_FINDINGS[0]: present},
                mask_path=str(row["mask"]) if present and row["mask"] else None,
                lesion_area=float(row["area"]) if present else None,
                # the cluster hashed like the ids: a single frame's cluster holds its path
                metadata={"external_cluster": sample_id_of(str(row["cluster"])),
                          "external_centre": str(row["centre"]),
                          # in the image-reliance subset (amendment of 2026-12-14)
                          "external_reliance": _truthy(row["reliance"])},
            )
        )  # fmt: skip
    return samples


def load_external(config: Mapping[str, Any]) -> list[VQASample]:
    """The frozen set of ``paths.external_set``, checked against the committed record (digest
    and size); stops on any difference or a missing piece."""
    import json

    from medcompress.config import ConfigError

    paths = config["paths"]
    folder, images = paths.get("external_set"), paths.get("external_root")
    if not folder or not images:
        raise ConfigError("the external test needs paths.external_set (the private frozen set) "
                          "and paths.external_root (the PolypGen images)")  # fmt: skip
    record_path = Path(paths["results_root"]) / FROZEN_RECORD
    if not record_path.is_file():
        raise ConfigError(f"no committed record of the frozen PolypGen set ({record_path})")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    try:
        rows = read_set(folder)
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    if set_digest(rows) != record["digest"] or len(rows) != int(record["images"]):
        raise ConfigError(f"the PolypGen set at {folder} is not the frozen one "
                          f"({len(rows)} images; the record says {record['images']})")  # fmt: skip
    subset = record.get("reliance_subset") or {}
    size = sum(_truthy(r.get("reliance")) for r in rows)
    if subset_digest(rows) != subset.get("digest") or size != subset.get("images"):
        raise ConfigError(f"the image-reliance subset at {folder} is not the frozen one ({size} "
                          f"images; the record says {subset.get('images')})")  # fmt: skip
    return external_samples(rows)


# ------------------------------------------- the checks before the first scoring session

CHECKED_GROUPS: tuple[str, ...] = ("", f":without_{SENSITIVITY_CENTRE}", f":{SENSITIVITY_CENTRE}",
                                   f":{UNKNOWN_CENTRE}")  # fmt: skip
"""The groups whose sizes are printed after the non-finite drop (research lead, 2026-12-23)."""


def after_drop(rows: Sequence[Mapping[str, Any]], listed: Collection[str]) -> list:
    """The frozen set's rows that are scored: those not on the committed non-finite list. A listed
    id that is not in the set raises with the count only (no id reaches a log)."""
    missing = len(set(listed) - {str(r["sample_id"]) for r in rows})
    if missing:
        raise ValueError(
            f"{missing} of the {len(set(listed))} listed ids are not in the frozen set"
        )
    return [r for r in rows if str(r["sample_id"]) not in listed]


def missing_files(root: Path | str, rows: Sequence[Mapping[str, Any]]) -> int:
    """How many images and masks of the frozen set are not under ``root`` (a count, no name)."""
    root = Path(root)
    names = [str(r["image"]) for r in rows] + [str(r["mask"]) for r in rows if r["mask"]]
    return sum(not (root / name).is_file() for name in names)


def near_counts(
    fingerprints: Mapping[str, str], splits: Mapping[str, Mapping[str, str]], bits: int
) -> dict[str, int]:
    """How many of the images in ``fingerprints`` lie within ``bits`` dHash bits of an image of
    each split, and of the validation or the test split together (``val or test``). An image near
    several of ours counts once. A split without images raises: its count would be a 0 that was
    never checked."""
    from medcompress.data.dedup import near_duplicate_pairs

    empty = [name for name in ("train", "val", "test") if not splits.get(name)]
    if empty or not fingerprints:
        raise ValueError(f"no images to compare in: {', '.join(empty) or 'the frozen set'}")
    near = {name: {c for c, _, _ in near_duplicate_pairs(ours, fingerprints, threshold=bits)}
            for name, ours in splits.items()}  # fmt: skip
    counts = {name: len(hits) for name, hits in near.items()}
    counts["val or test"] = len(near["val"] | near["test"])
    return counts


# ------------------------------------------- the packed release, restored for the scoring

PACKED_FILE = "polypgen.sqlite"
"""The release as Amir's private dataset ``polypgen-raw-packed`` holds it: one SQLite table
``files (path, digest, content)``, 26,920 files, the previews' receipt among them (RC-X2 section
6, the cell as run)."""
RELEASE_RECORD = Path("data") / "polypgen_release.json"
"""The download's committed record (counts, bytes, the previews' digest; no file name)."""
RELEASE_TREE = Path("data") / "polypgen_release_tree.json"
"""The committed digest of the whole release: written by the first scoring session, checked by
every later one (research lead, 2026-12-23)."""


class RestoreError(ValueError):
    """The packed release cannot be restored as it was recorded (the message names no file)."""


def restore_release(packed: Path | str, root: Path | str, release: Mapping[str, Any]) -> dict:
    """Write the packed release to the new folder ``root`` and return ``files``, ``bytes`` and
    ``sha256`` (:func:`files_digest` over every file, read back from the disk).

    The checks of the cell that packed it: the file count, no absolute or ``..`` path, no file
    written twice, each file's SHA-256 against the stored one, the database opened read-only and
    immutable with ``trusted_schema`` off, and the previews' receipt against ``release`` (the
    committed :data:`RELEASE_RECORD`). Two more tie the content to that record: the previews
    themselves are digested again, and the total size must be the download's. The stored digests
    only show that the pack agrees with itself, hence the returned digest, to be recorded once and
    compared afterwards."""
    import hashlib
    import sqlite3

    root = Path(root)
    expected = int(release["files"]) + 1  # the previews' receipt was written after the count
    root.mkdir(parents=True)
    base = root.resolve()
    db = sqlite3.connect(Path(packed).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        count = db.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        if count != expected:
            raise RestoreError(f"the pack holds {count} files, not {expected}")
        for name, digest, data in db.execute("SELECT path, digest, content FROM files"):
            if not isinstance(name, str) or not isinstance(data, bytes):
                raise RestoreError("an entry of the pack is not a path and a file's bytes")
            target = root / name
            if (name.startswith("/") or Path(name).is_absolute() or ".." in Path(name).parts
                    or not target.resolve().is_relative_to(base)):  # fmt: skip
                raise RestoreError("a path of the pack leaves the folder")
            if target.exists():
                raise RestoreError("two entries of the pack write the same file")
            if hashlib.sha256(data).hexdigest() != digest:
                raise RestoreError("a file of the pack differs from its stored SHA-256")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(data)
    finally:
        db.close()
    files = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    if len(files) != expected:
        raise RestoreError(f"{len(files)} files restored, not {expected}")
    digests = {name: _sha256(path) for name, path in files.items()}
    receipt = files.get(PREVIEW_RECEIPT)
    previews = {name: d for name, d in digests.items()
                if Path(name).suffix.lower() in IMAGE_SUFFIXES
                and second_copy(name) == "concatenated"}  # fmt: skip
    recorded = str(release["preview_sha256"])
    if receipt is None or receipt.read_text(encoding="ascii").strip() != recorded:
        raise RestoreError("the previews' receipt is not the one of the committed release record")
    if files_digest(previews) != recorded:
        raise RestoreError("the previews differ from the committed release record")
    size = sum(path.stat().st_size for path in files.values())
    if size - receipt.stat().st_size != int(release["bytes"]):
        raise RestoreError("the total size differs from the committed release record")
    return {"files": len(files), "bytes": size, "sha256": files_digest(digests)}
