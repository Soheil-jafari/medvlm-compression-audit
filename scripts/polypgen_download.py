#!/usr/bin/env python
"""Download PolypGen's release from Synapse with the person's own access (RC-X2 part A, CPU).

1. Logs in with a Synapse personal access token (View and Download scopes) read from the Kaggle
   Secret ``SYNAPSE_AUTH_TOKEN`` and from nowhere else, into this process only; it is never
   printed or written.
2. Checks that ``--file`` (the entity the paper's Data Records section names) is one file, the v3
   archive, and stops saying what it is if not. Its project holds v2 as well, so the project is
   never synced.
3. Stops, naming the page to open, if the account may not download the file (the conditions of use
   are accepted on the web page, not here).
4. Stops if the disk does not hold 2.2 times the archive plus 1 GiB (8.60 GB for v3's 3,419,253,506
   bytes): the archive and its extracted files during the extraction, then the extracted files and
   the save's staging copy (RC-X2 section 3b, 2026-12-20), about twice the archive each time.
5. Downloads with ``synapseutils.syncFromSynapse``, checks size and MD5, extracts, deletes the
   archive, and prints the files per top-level folder and the total bytes. No file name inside
   the release is printed. The v3 archive holds one inner zip (the first run, 2026-12-20, RC-X2
   section 6): it is extracted with the same checks where it lies, then deleted; its name, size,
   CRC-32 and file count are printed and recorded. A third level, two inner archives or an inner
   one that is no zip stop.

Writes ``--summary`` (JSON: the archive's Synapse id, version, file name, size and MD5, the inner
archive's name, size, CRC-32 and file count, and the counts). The extracted images stay in
``--out``; nothing here saves them. Since the permission of 2026-12-20 (RC-X2 section 6) the cell
saves ``--out`` afterwards as Amir's private dataset ``polypgen-raw``, shared with
Soheil only (``scripts/save_dataset.py`` refuses any other list).

Example (Kaggle CPU notebook, Internet on, the Secret attached):
    pip install -q synapseclient==4.15.0
    python scripts/polypgen_download.py --out /kaggle/temp/polypgen-raw \\
        --summary /kaggle/working/rcx2a/release.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PROJECT = "syn26376615"
"""PolypGen's project on Synapse (https://doi.org/10.7303/syn26376615)."""
RELEASE = "syn45200214"
"""The entity named in the paper's Data Records section (Ali et al., Sci Data 2023)."""
RELEASE_NAME = "PolypGen2021_MultiCenterData_v3.zip"
"""Its file by Synapse's public metadata (read 2026-12-17: version 1, 2022-11-16)."""
TOKEN = "SYNAPSE_AUTH_TOKEN"
DISK_FACTOR = 2.2
"""Free space over the archive's size before the download. The peak is about twice the archive
(images hardly compress): the archive and its extracted files during the extraction, then the
extracted files and the save's staging copy (saved again since 2026-12-20, RC-X2 section 3b)."""
SPARE = 1 << 30
JUNK = ("__MACOSX", ".DS_Store", "Thumbs.db")
ARCHIVES = (".zip", ".tar", ".gz", ".7z", ".rar")
READABLE = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA)
"""The compression methods Python's ``zipfile`` reads (not Deflate64, say)."""


class Stop(RuntimeError):
    """A reason to stop; the message says what to do."""


def gb(size: float) -> str:
    return f"{size / 1e9:.2f} GB"


def read_token() -> str:
    """The Kaggle Secret only (research lead, 2026-12-17): not an environment variable, which a
    cell would have to spell out."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        value = UserSecretsClient().get_secret(TOKEN)
    except Exception:  # not on Kaggle, or the secret is missing or not attached
        value = None
    if not value:
        raise Stop(f"no {TOKEN}: add the Kaggle Secret and attach it to this notebook "
                   "(Add-ons -> Secrets)")  # fmt: skip
    return value.strip()


def login(cache: Path) -> Any:
    from synapseclient import Synapse

    token = read_token()
    syn = Synapse(silent=True, skip_checks=True, cache_root_dir=str(cache))
    try:
        syn.login(authToken=token, silent=True)
    except Exception as exc:  # the client's message could repeat what it was given: not shown
        raise Stop(
            f"the Synapse login failed ({type(exc).__name__}): make a new personal access "
            f"token with the View and Download scopes and store it as {TOKEN}"
        ) from None
    return syn


def page(entity: str) -> str:
    return f"https://www.synapse.org/Synapse:{entity}"


def denied(project: str, file_id: str, why: str) -> Stop:
    return Stop(
        f"this Synapse account may not download {file_id} ({why}). Sign in on "
        f"{page(project)} and on {page(file_id)}, accept the conditions of use if the "
        "page asks, check that the token has the Download scope, then run this again"
    )


def check_entity(syn: Any, file_id: str, name: str = RELEASE_NAME) -> None:
    """``file_id`` must be one file, the release's archive; otherwise stop and say what it is."""
    entity = syn.restGET(f"/entity/{file_id}")
    kind = str(entity.get("concreteType", "")).rsplit(".", 1)[-1]
    print(f"{file_id}: {kind} {entity.get('name')}, version {entity.get('versionNumber')}")
    if kind != "FileEntity":
        children = list(syn.getChildren(file_id, includeTypes=["file", "folder"]))
        for child in children:
            print(f"  {child['id']}  {child['name']}")
        raise Stop(f"{file_id} is a {kind} with {len(children)} entries, not one archive: send "
                   "this list to the research lead")  # fmt: skip
    if entity.get("name") != name:
        raise Stop(f"{file_id} holds {entity.get('name')}, expected {name}: send this line to "
                   "the research lead")  # fmt: skip


def check_access(syn: Any, project: str, file_id: str) -> None:
    body = json.dumps({"objectId": file_id, "restrictableObjectType": "ENTITY"})
    info = syn.restPOST("/restrictionInformation", body)
    permissions = info.get("userEntityPermissions") or syn.restGET(f"/entity/{file_id}/permissions")
    print(f"access: level {info.get('restrictionLevel')}, conditions not yet accepted: "
          f"{info.get('hasUnmetAccessRequirement')}, may download: "
          f"{permissions.get('canDownload')}")  # fmt: skip
    if info.get("hasUnmetAccessRequirement"):
        raise denied(project, file_id, "its conditions of use are not accepted yet")
    if not permissions.get("canDownload"):
        raise denied(project, file_id, "no download permission")


def release_facts(syn: Any, file_id: str) -> dict[str, Any]:
    entity = syn.get(file_id, downloadFile=False)
    handle = entity.get("_file_handle") or {}
    size = handle.get("contentSize")
    if not size:
        raise Stop(f"Synapse did not give the size of {file_id}: the disk cannot be checked")
    return {"id": file_id, "name": entity.get("name"), "version": entity.get("versionNumber"),
            "bytes": int(size), "md5": handle.get("contentMd5")}  # fmt: skip


def check_disk(folder: Path, size: int, free: int | None = None) -> None:
    free = shutil.disk_usage(folder).free if free is None else free
    need = int(DISK_FACTOR * size) + SPARE
    print(f"disk: {gb(free)} free in {folder}; the archive is {gb(size)}; needed {gb(need)}")
    if free < need:
        raise Stop(f"not enough disk in {folder}: {gb(free)} free, {gb(need)} needed")


def download(syn: Any, project: str, facts: dict[str, Any], folder: Path) -> Path:
    import synapseutils

    try:
        got = synapseutils.syncFromSynapse(syn, facts["id"], path=str(folder), manifest="suppress")
    except Exception as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code in (401, 403) or "403" in str(exc) or "Unmet" in type(exc).__name__:
            raise denied(project, facts["id"], f"{type(exc).__name__} at the download") from None
        raise
    paths = [Path(e.path) for e in got if getattr(e, "path", None)]
    if len(paths) != 1 or not paths[0].is_file():
        raise Stop(f"the download gave {len(paths)} files, expected the one archive")
    archive = paths[0]
    if archive.stat().st_size != facts["bytes"]:
        raise Stop(f"the archive has {archive.stat().st_size} bytes, Synapse says {facts['bytes']}")
    if facts["md5"]:
        digest = hashlib.md5(usedforsecurity=False)
        with archive.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 22), b""):
                digest.update(block)
        if digest.hexdigest() != facts["md5"]:
            raise Stop("the archive's MD5 differs from Synapse's")
    print(f"downloaded {facts['name']} ({gb(facts['bytes'])}); size"
          f"{' and MD5' if facts['md5'] else ''} match Synapse's")  # fmt: skip
    return archive


def _escapes(name: str, dest: Path) -> bool:
    """Whether a member's path would leave ``dest`` (absolute, a drive, or ``..``)."""
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
        return True
    try:
        (dest / path).resolve().relative_to(dest.resolve())
    except ValueError:
        return True
    return False


def _unpack(bundle: zipfile.ZipFile, size_on_disk: int, dest: Path, free: int | None,
            what: str, check: Any = None) -> tuple[list[zipfile.ZipInfo], int]:  # fmt: skip
    """One zip's files in ``dest`` with every check: an operating system's own files left out, no
    encryption, no path leaving ``dest``, the disk rule (the zip of ``size_on_disk`` bytes is
    deleted afterwards), and ``check`` (the kept members; raises :class:`Stop`) before anything
    is written. Returns the members extracted and how many were left out."""
    members = [m for m in bundle.infolist() if not m.is_dir()]
    kept = [m for m in members
            if not any(part in JUNK or part.startswith("._")
                       for part in PurePosixPath(m.filename).parts)]  # fmt: skip
    if any(m.flag_bits & 1 for m in kept):
        raise Stop(f"{what} is encrypted")
    methods = sorted({m.compress_type for m in kept} - set(READABLE))
    if methods:
        raise Stop(f"{what} uses a compression method Python's zipfile cannot read "
                   f"({', '.join(map(str, methods))}): nothing of it was extracted; tell the "
                   "research lead")  # fmt: skip
    escaping = sum(_escapes(m.filename, dest) for m in members)
    if escaping:
        raise Stop(f"{what} holds {escaping} path(s) that would leave the folder it is extracted "
                   "into: nothing of it was extracted")  # fmt: skip
    if check is not None:
        check(kept)
    size = sum(m.file_size for m in kept)
    free = shutil.disk_usage(dest).free if free is None else free
    after = free - size + size_on_disk  # once the zip is deleted
    if free < size + SPARE // 4 or after < 1.05 * size + SPARE // 4:
        raise Stop(f"not enough disk for {what}: {gb(size)} once extracted, and a margin of as "
                   f"much; {gb(free)} free now")  # fmt: skip
    for member in kept:
        bundle.extract(member, dest)
    return kept, len(members) - len(kept)


def _is_archive(member: zipfile.ZipInfo) -> bool:
    return member.filename.lower().endswith(ARCHIVES)


def _one_inner_zip(kept: list[zipfile.ZipInfo]) -> None:
    """Prints each further archive (name, size, CRC-32: from the outer listing, before anything is
    extracted); stops unless there is at most one, a zip."""
    inner = [m for m in kept if _is_archive(m)]
    for member in inner:
        print(f"inner archive {member.filename}: {member.file_size} bytes, CRC-32 "
              f"{member.CRC:08x} (the outer archive's listing)")  # fmt: skip
    names = ", ".join(m.filename for m in inner)
    if len(inner) > 1:
        raise Stop(f"the archive holds {len(inner)} further archives ({names}); only one inner "
                   "zip is extracted: tell the research lead")  # fmt: skip
    if inner and not inner[0].filename.lower().endswith(".zip"):
        kind = PurePosixPath(inner[0].filename).suffix
        raise Stop(f"the archive holds a further archive that is not a zip ({names}, {kind}): "
                   "tell the research lead")  # fmt: skip


def _no_third_level(kept: list[zipfile.ZipInfo]) -> None:
    nested = sum(_is_archive(m) for m in kept)
    if nested:
        raise Stop(f"the inner archive holds {nested} further archive(s), a third level: "
                   "tell the research lead")  # fmt: skip


def record_previews(root: Path, facts: dict, counts: dict) -> None:
    """Issue a receipt only after download verified the pinned v3 bytes and ZIP extraction."""
    from medcompress.data.polypgen import PREVIEW_RECEIPT, preview_digest

    inner = counts.get("inner_archive", {})
    prefix = "PolypGen2021_MultiCenterData_v3/PolypGen2021_MultiCenterData_Concatenated"
    if not (
        facts["id"] == RELEASE
        and facts["version"] == 1
        and facts["bytes"] == 3419253506
        and facts["md5"] == "bd0c0b6d70a0c0b1a5a36f6a5a200205"
        and inner.get("name") == prefix + ".zip"
        and inner.get("files") == 3762
        and inner.get("bytes") == 748136035
        and inner.get("crc32") == "ca19a873"
    ):
        return
    copies = [
        p.relative_to(root).as_posix()
        for p in (root / prefix).rglob("*")
        if p.is_file() and p.suffix.lower() == ".jpg"
    ]
    if len(copies) != 3762:
        raise Stop("unexpected v3 preview inventory")
    digest = preview_digest(root, copies)
    with (root / PREVIEW_RECEIPT).open("x", encoding="ascii") as handle:
        handle.write(digest)
    counts["preview_sha256"] = digest


def extract(archive: Path, out: Path, free: int | None = None) -> dict[str, Any]:
    """The archive's files in ``out`` (an operating system's own files left out), then the archive
    deleted; returns the counts.

    An archive that holds exactly one further archive, a zip (the v3 release, RC-X2 section 6,
    2026-12-20): that zip is extracted with the same checks into the folder it lies in, then
    deleted. The outer archive's other files (a README, say) stay where they were, counted apart
    from the release. A third level, two inner archives or an inner one that is no zip stop."""
    if out.exists() and any(out.iterdir()):
        raise Stop(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    archive_bytes = archive.stat().st_size
    with zipfile.ZipFile(archive) as bundle:
        kept, left_out = _unpack(bundle, archive_bytes, out, free, "the archive", _one_inner_zip)
    archive.unlink()
    files = [p for p in out.rglob("*") if p.is_file()]
    if len(files) != len(kept):
        raise Stop(f"{len(files)} files extracted, the archive lists {len(kept)}")
    inner = [m for m in kept if _is_archive(m)]
    if not inner:
        return {"files": len(files), "bytes": sum(p.stat().st_size for p in files),
                "system_files_left_out": left_out, **top_level(out, files)}  # fmt: skip
    member = inner[0]
    path = out / PurePosixPath(member.filename)
    dest = path.parent
    room = None if free is None else free - sum(m.file_size for m in kept) + archive_bytes
    what = f"the inner archive {member.filename}"
    try:
        bundle = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise Stop(f"{what} is not a readable zip: tell the research lead") from None

    def no_clash(members: list[zipfile.ZipInfo]) -> None:
        _no_third_level(members)
        clash = sum((dest / PurePosixPath(m.filename)).exists() for m in members)
        if clash:
            raise Stop(f"{clash} file(s) of {what} would replace files of the outer archive")

    with bundle:
        inner_kept, inner_left_out = _unpack(bundle, member.file_size, dest, room, what, no_clash)
    path.unlink()
    others = [p for p in files if p != path]
    released = [dest / PurePosixPath(m.filename) for m in inner_kept]
    files = [p for p in out.rglob("*") if p.is_file()]
    if len(files) != len(others) + len(inner_kept) or not all(p.is_file() for p in released):
        raise Stop(f"{len(files) - len(others)} files extracted from {what}, it lists "
                   f"{len(inner_kept)}")  # fmt: skip
    where = dest.relative_to(out).as_posix()
    counts = top_level(dest, released)
    folders = sorted({p.parent.relative_to(out).as_posix() for p in others})
    return {
        "files": len(files), "bytes": sum(p.stat().st_size for p in files),
        "system_files_left_out": left_out + inner_left_out,
        "inner_archive": {"name": member.filename, "bytes": member.file_size,
                          "crc32": f"{member.CRC:08x}", "files": len(inner_kept),
                          "system_files_left_out": inner_left_out,
                          "extracted_into": where},
        "outer_archive_other_files": {"files": len(others), "folders": folders},
        "inside": "/".join(x for x in (where, counts["inside"]) if x and x != "."),
        "files_per_top_folder": counts["files_per_top_folder"],
    }  # fmt: skip


def top_level(out: Path, files: list[Path]) -> dict[str, Any]:
    """Files per top-level folder; below a single wrapping folder, one level further down."""
    depth, wrapper = 0, []
    while True:
        names = {p.relative_to(out).parts[depth] if len(p.relative_to(out).parts) > depth + 1
                 else "(files)" for p in files}  # fmt: skip
        if len(names) != 1 or names == {"(files)"}:
            break
        wrapper.append(names.pop())
        depth += 1
    counts = Counter(p.relative_to(out).parts[depth] if len(p.relative_to(out).parts) > depth + 1
                     else "(files)" for p in files)  # fmt: skip
    return {"inside": "/".join(wrapper), "files_per_top_folder": dict(sorted(counts.items()))}


def main(argv: list[str] | None = None, syn: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--file", default=RELEASE, help="the archive to download (a Synapse id)")
    parser.add_argument("--name", default=RELEASE_NAME, help="the archive's expected file name")
    parser.add_argument("--out", type=Path, required=True, help="the extracted release")
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args(argv)
    work = args.out.parent / "polypgen_download"
    work.mkdir(parents=True, exist_ok=True)
    try:
        syn = syn or login(work / "cache")
        check_entity(syn, args.file, args.name)
        check_access(syn, args.project, args.file)
        facts = release_facts(syn, args.file)
        print(f"release: {facts['id']}, version {facts['version']}, {facts['name']}, "
              f"{facts['bytes']} bytes, MD5 {facts['md5'] or 'not given by Synapse'}")  # fmt: skip
        check_disk(work, facts["bytes"])
        archive = download(syn, args.project, facts, work)
        counts = extract(archive, args.out)
        record_previews(args.out, facts, counts)
    except Stop as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 5
    shutil.rmtree(work, ignore_errors=True)
    print(f"{counts['files']} files, {gb(counts['bytes'])}; below "
          f"{counts['inside'] or 'the top level'}:")  # fmt: skip
    for folder, count in counts["files_per_top_folder"].items():
        print(f"  {folder}: {count} files")
    if "inner_archive" in counts:  # archive and folder names only, never an image's
        inner, other = counts["inner_archive"], counts["outer_archive_other_files"]
        print(
            f"inner archive {inner['name']}: {inner['files']} files extracted into "
            f"{inner['extracted_into']}, then deleted"
        )
        print(
            f"{other['files']} other file(s) of the outer archive, kept in "
            f"{', '.join(other['folders']) or 'no folder'}"
        )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps({"project": args.project, "archive": facts, **counts},
                                       indent=2) + "\n", encoding="utf-8")  # fmt: skip
    print("DOWNLOAD OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
