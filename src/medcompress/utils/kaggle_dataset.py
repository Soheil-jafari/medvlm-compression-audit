"""Save folders of a Kaggle notebook as one private Kaggle dataset, through the Kaggle API
(2026-11-29: hand-offs saved by hand cost time and caused mistakes).

How the folders reach the dataset: the Kaggle API uploads only the files at the top of one
folder; a sub-folder is uploaded only as an archive (``--dir-mode zip|tar``), which Kaggle unpacks
on its side. So each source folder is packed here as one archive (``zip`` stored, no compression:
model weights do not compress and a 7 GB deflate takes long), and the files Kaggle lists
afterwards are compared, name by name and size by size, with the source. The comparison accepts
the layouts Kaggle may produce from an archive ``<src>.zip`` (``<src>/<rel>``, ``<src>/<src>/<rel>``
or ``<rel>``) and reports which one it saw; the hand-off finders locate each bundle by its
``bundle_manifest.json`` and its folder name, which every one of these layouts keeps.

Credentials: ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` from the environment or, in a notebook, from
Kaggle Secrets; set only in this process, never printed or written to a file.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{4,48}[a-z0-9]$")
"""A dataset slug: 6-50 characters, lower-case letters, digits and hyphens (the API's limits)."""
LAYOUTS: tuple[str, ...] = ("src/rel", "src/src/rel", "rel")
"""How an archive ``<src>.<ext>`` may appear once Kaggle has unpacked it."""
LICENSE = "unknown"
READY_POLL_S = 20


class DatasetError(RuntimeError):
    """A dataset that cannot be saved or does not match its source; the message says why."""


@dataclass(frozen=True)
class SourceFile:
    source: str  # the source folder's name (the archive's name)
    rel: str  # the path inside that folder, with "/"
    size: int


@dataclass
class SaveResult:
    ref: str
    files: int
    bytes: int
    layout: str | None = None
    listed: dict[str, int] = field(default_factory=dict)
    upload_seconds: float = 0.0
    ready_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


def check_slug(slug: str) -> str:
    """Return ``slug`` if it is a valid dataset name (``SLUG``); raise ``DatasetError`` if not."""
    if not SLUG.match(slug):
        raise DatasetError(f"dataset name {slug!r}: 6-50 characters of a-z, 0-9 and '-', starting "
                           "and ending with a letter or digit")  # fmt: skip
    return slug


def source_files(sources: Sequence[Path]) -> list[SourceFile]:
    """Every file of the source folders. Refuses a missing or empty folder, two sources with one
    name, and an archive inside a source (Kaggle would unpack it, and the listing could no longer
    be compared with the source)."""
    names = [Path(s).name for s in sources]
    if len(set(names)) != len(names):
        raise DatasetError(f"two source folders share a name: {names}")
    files: list[SourceFile] = []
    for src in map(Path, sources):
        if not src.is_dir():
            raise DatasetError(f"source folder not found: {src}")
        found = sorted(p for p in src.rglob("*") if p.is_file())
        if not found:
            raise DatasetError(f"source folder is empty: {src}")
        archives = [p for p in found if p.suffix.lower() in (".zip", ".tar", ".gz", ".7z", ".rar")]
        if archives:
            raise DatasetError(f"{src} holds an archive ({archives[0].name}); Kaggle would unpack "
                               "it: move it out of the folder")  # fmt: skip
        files += [SourceFile(src.name, p.relative_to(src).as_posix(), p.stat().st_size)
                  for p in found]  # fmt: skip
    return files


def pack(src: Path, staging: Path, *, kind: str = "zip", inside: bool = False) -> Path:
    """One archive of ``src`` in ``staging``: ``<name>.zip`` (stored, zip64) or ``<name>.tar``.
    ``inside``: the entries start with the folder's name (``<name>/<rel>``); otherwise they are
    relative to the folder, as the Kaggle client's own ``--dir-mode`` packs them."""
    src = Path(src)
    prefix = f"{src.name}/" if inside else ""
    files = sorted(p for p in src.rglob("*") if p.is_file())
    if kind == "zip":
        target = staging / f"{src.name}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
            for path in files:
                archive.write(path, prefix + path.relative_to(src).as_posix())
    elif kind == "tar":
        target = staging / f"{src.name}.tar"
        with tarfile.open(target, "w") as archive:
            for path in files:
                archive.add(path, prefix + path.relative_to(src).as_posix(), recursive=False)
    else:
        raise DatasetError(f"archive kind must be zip or tar, not {kind!r}")
    return target


def match_listing(
    listed: dict[str, int], files: Sequence[SourceFile], *, sources: int | None = None
) -> str:
    """The layout under which every source file appears once in Kaggle's listing with its size
    (``LAYOUTS``); raises with the first differences otherwise. ``rel`` (the folder name dropped)
    is accepted only for a single source."""
    sources = len({f.source for f in files}) if sources is None else sources
    problems: dict[str, list[str]] = {}
    for layout in LAYOUTS:
        if layout == "rel" and sources > 1:
            continue
        wrong = []
        for f in files:
            name = {"src/rel": f"{f.source}/{f.rel}", "rel": f.rel,
                    "src/src/rel": f"{f.source}/{f.source}/{f.rel}"}[layout]  # fmt: skip
            if name not in listed:
                wrong.append(f"missing {name}")
            elif listed[name] != f.size:
                wrong.append(f"{name}: {listed[name]} bytes, source {f.size}")
        if not wrong:
            return layout
        problems[layout] = wrong
    best = min(problems.items(), key=lambda kv: len(kv[1]))
    raise DatasetError(f"the dataset does not match its source ({len(best[1])} differences in "
                       f"the closest layout {best[0]}: {best[1][:5]}); listed {len(listed)} "
                       "files")  # fmt: skip


# ----------------------------------------------------------------------- the Kaggle API side


def load_credentials(secrets: Callable[[str], str | None] | None = None) -> str:
    """Put ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` into this process's environment (from the
    environment, else Kaggle Secrets) and return the user name. The key is never returned,
    printed or written."""
    values = {k: os.environ.get(k) for k in ("KAGGLE_USERNAME", "KAGGLE_KEY")}
    if not all(values.values()):
        if secrets is None:
            try:
                from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
            except ImportError as exc:
                raise DatasetError(
                    "no Kaggle credentials: set KAGGLE_USERNAME and KAGGLE_KEY, or "
                    "run in a Kaggle notebook with both added as Secrets"
                ) from exc
            client = UserSecretsClient()
            secrets = client.get_secret
        for key in values:
            if not values[key]:
                try:
                    values[key] = secrets(key)
                except Exception as exc:  # the secret is missing or not attached to the notebook
                    raise DatasetError(
                        f"Kaggle Secret {key} is not available: add it (Add-ons -> "
                        "Secrets) and attach it to this notebook"
                    ) from exc
    if not all(values.values()):
        raise DatasetError("KAGGLE_USERNAME or KAGGLE_KEY is empty")
    os.environ.update({k: str(v) for k, v in values.items()})
    return str(values["KAGGLE_USERNAME"])


def kaggle_api() -> Any:
    """The authenticated Kaggle API client (``authenticate`` exits the process on failure, so the
    credentials are checked first by :func:`load_credentials`)."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DatasetError("the kaggle package is not installed: pip install kaggle") from exc

    api = KaggleApi()
    api.authenticate()
    return api


def _not_found(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status == 404 or "404" in text or "not found" in text


def dataset_exists(api: Any, ref: str) -> bool:
    """True when ``ref`` exists; a "not found" answer is False, any other error is raised."""
    try:
        api.dataset_status(ref)
    except Exception as exc:
        if _not_found(exc):
            return False
        raise
    return True


def _field(item: Any, *names: str) -> Any:
    for name in names:
        value = item.get(name) if isinstance(item, dict) else getattr(item, name, None)
        if value is not None:
            return value
    return None


def list_files(api: Any, ref: str, page_size: int = 200) -> dict[str, int]:
    """Every file of the dataset with its size, following the listing's pages."""
    listed: dict[str, int] = {}
    token = None
    while True:
        result = api.dataset_list_files(ref, page_token=token, page_size=page_size)
        error = _field(result, "error_message", "errorMessage")
        if error:
            raise DatasetError(f"listing {ref}: {error}")
        for item in _field(result, "dataset_files", "files", "datasetFiles") or ():
            name = _field(item, "name", "ref")
            size = _field(item, "total_bytes", "totalBytes", "size")
            if name is not None:
                listed[str(name)] = int(size) if size is not None else -1
        token = _field(result, "next_page_token", "nextPageToken")
        if not token:
            return listed


def wait_ready(api: Any, ref: str, timeout_s: float, sleep: Callable[[float], None] = time.sleep,
               clock: Callable[[], float] = time.monotonic) -> float:  # fmt: skip
    """Wait until Kaggle has processed the dataset; returns the seconds waited."""
    start = clock()
    while True:
        try:
            status = str(api.dataset_status(ref)).lower()
        except Exception as exc:  # a dataset just created can be "not found" for a moment
            if not _not_found(exc):
                raise
            status = "not found yet"
        if status == "ready":
            return clock() - start
        if status in ("error", "failed"):
            raise DatasetError(f"Kaggle reports {ref} as {status}")
        if clock() - start > timeout_s:
            raise DatasetError(f"{ref} is still {status} after {timeout_s / 60:.0f} min")
        sleep(READY_POLL_S)


def share_with_default(secrets: Callable[[str], str | None] | None = None) -> list[str]:
    """The Kaggle user names a hand-off is shared with (read access): ``MEDCOMPRESS_SHARE_WITH``
    from the environment, else the Kaggle Secret of that name, comma-separated; none if unset."""
    value = os.environ.get("MEDCOMPRESS_SHARE_WITH")
    if value is None:
        try:
            if secrets is None:
                from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

                secrets = UserSecretsClient().get_secret
            value = secrets("MEDCOMPRESS_SHARE_WITH")
        except Exception:  # optional: no secret, or not on Kaggle
            value = None
    return [u.strip() for u in (value or "").split(",") if u.strip()]


def share(api: Any, ref: str, title: str, users: Sequence[str], workdir: Path) -> list[str]:
    """Give ``users`` read access to the private dataset ``ref`` and read its settings back.
    The client's metadata update makes a dataset public unless ``isPrivate`` is set, so it is
    always set; a read-back that shows the dataset public raises at once."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    meta = {"id": ref, "title": title, "isPrivate": True, "licenses": [{"name": LICENSE}],
            "collaborators": [{"username": u, "role": "reader"} for u in users]}  # fmt: skip
    (workdir / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    api.dataset_metadata_update(ref, str(workdir))
    notes = []
    try:
        back = Path(api.dataset_metadata(ref, str(workdir / "read_back")))
        info = json.loads(back.read_text(encoding="utf-8"))
    except Exception as exc:  # the settings were sent; only the check is missing
        return [f"shared with {', '.join(users)}; the read-back failed ({exc})"]
    info = info.get("info", info)
    private = info.get("isPrivate", info.get("is_private"))
    if private is False:
        raise DatasetError(f"{ref} IS PUBLIC after sharing: make it private on Kaggle now")
    listed = {str(c.get("username", "")).lower() for c in info.get("collaborators") or ()}
    missing = [u for u in users if u.lower() not in listed]
    notes.append(f"shared (read) with {', '.join(users)}"
                 + (f"; not listed back: {missing}" if missing else "")
                 + ("" if private else "; privacy not shown by the read-back"))  # fmt: skip
    return notes


def save(
    api: Any,
    user: str,
    slug: str,
    sources: Sequence[Path],
    staging: Path,
    *,
    new_version: bool = False,
    title: str | None = None,
    kind: str = "zip",
    inside: bool = True,
    packing: Sequence[tuple[str, bool]] | None = None,
    verify: bool = True,
    ready_timeout_s: float = 3600.0,
    sleep: Callable[[float], None] = time.sleep,
) -> SaveResult:
    """Create ``<user>/<slug>`` as a private dataset from ``sources`` (one archive each), wait
    until Kaggle has processed it, and compare its files with the source. An existing slug stops
    unless ``new_version`` (then a new version, nothing deleted). ``packing``: ``(kind, inside)``
    per source instead of one for all (the layout test packs one tree three ways)."""
    check_slug(slug)
    ref = f"{user}/{slug}"
    files = source_files(sources)
    total = sum(f.size for f in files)
    exists = dataset_exists(api, ref)
    if exists and not new_version:
        raise DatasetError(f"{ref} already exists: choose another name, or pass --new-version to "
                           "add a version to it")  # fmt: skip
    if new_version and not exists:
        raise DatasetError(f"--new-version: {ref} does not exist")
    staging = Path(staging)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    free = shutil.disk_usage(staging).free
    if free < total * 1.05 + (64 << 20):
        raise DatasetError(f"not enough disk to pack {total / 1e9:.2f} GB in {staging} "
                           f"({free / 1e9:.2f} GB free)")  # fmt: skip
    try:
        for i, src in enumerate(sources):
            k, inner = packing[i] if packing is not None else (kind, inside)
            pack(Path(src), staging, kind=k, inside=inner)
        meta = {"title": dataset_title(slug, title), "id": ref,
                "licenses": [{"name": LICENSE}]}  # fmt: skip
        (staging / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        started = time.monotonic()
        if new_version:
            result = api.dataset_create_version(str(staging), "saved by save_dataset.py",
                                                quiet=True, dir_mode="skip")  # fmt: skip
        else:
            result = api.dataset_create_new(str(staging), public=False, quiet=True,
                                            convert_to_csv=False, dir_mode="skip")  # fmt: skip
        upload = time.monotonic() - started
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    error = _field(result, "error")
    status = str(_field(result, "status") or "").lower()
    if error or status == "error":
        raise DatasetError(f"Kaggle refused {ref}: {error or status}")
    waited = wait_ready(api, ref, ready_timeout_s, sleep=sleep)
    listed = list_files(api, ref)
    layout = match_listing(listed, files) if verify else None
    return SaveResult(ref, len(files), total, layout, listed, upload, waited)


def dataset_title(slug: str, title: str | None = None) -> str:
    """The title a dataset is created with (6-50 characters; the slug by default)."""
    return (title or slug)[:50].ljust(6, "-")
