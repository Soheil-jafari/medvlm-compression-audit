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

POLYPGEN_OWNER = "stamir"
"""The account that owns every dataset holding PolypGen data (research lead, 2026-12-20)."""
POLYPGEN_SHARE: tuple[str, ...] = ("soheiljafarifard",)
"""The only share list a dataset holding PolypGen data may have: its corresponding author allowed
a private copy visible to Soheil and Amir only (RC-X2 section 6, 2026-12-20)."""
AUTHORS: tuple[str, ...] = ("soheiljafarifard", "stamir")
"""Soheil's and Amir's Kaggle accounts; account 3 is not an author's and never gets PolypGen."""
_POLYPGEN_PART = re.compile(
    r"polypgen|^data_C\d+$|^sequenceData$|^imagesAll_positive$|^external_test\.csv$",
    re.IGNORECASE,
)
"""A path part that marks PolypGen data: the name, the release's own folders (RC-X2 section 3b),
or the frozen set's private list (file names inside)."""
_POLYPGEN_OUTCOMES = re.compile(r"_external_outcomes$|^outcomes_external\.npz$", re.IGNORECASE)
"""A path part that marks a PolypGen scoring hand-off (per-probe answers, hashed ids)."""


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


def polypgen_kind(slug: str, files: Sequence[SourceFile] = ()) -> str | None:
    """``"data"`` if the dataset holds PolypGen data (its name starts with ``polypgen``, or a
    source folder or a path inside it matches :data:`_POLYPGEN_PART`), ``"outcomes"`` if it holds
    PolypGen scoring hand-offs (:data:`_POLYPGEN_OUTCOMES`), else None."""
    parts = [p for f in files for p in (f.source, *f.rel.split("/"))]
    if slug.lower().startswith("polypgen") or any(_POLYPGEN_PART.search(p) for p in parts):
        return "data"
    if any(_POLYPGEN_OUTCOMES.search(p) for p in parts):
        return "outcomes"
    return None


def check_polypgen_sharing(
    slug: str, files: Sequence[SourceFile], users: Sequence[str], owner: str | None = None
) -> str | None:
    """Refuse, before anything is uploaded, a PolypGen dataset with another share list
    (research lead, 2026-12-20). Data: owned by Amir and shared with exactly
    :data:`POLYPGEN_SHARE`. Scoring hand-offs: owned by an author and shared with authors only.
    ``owner`` is checked once known (after the login). Returns the kind, or None."""
    kind = polypgen_kind(slug, files)
    users = [u.lower() for u in users]
    if kind == "data":
        if users != list(POLYPGEN_SHARE):
            raise DatasetError(
                f"{slug} holds PolypGen data: it is shared with {', '.join(POLYPGEN_SHARE)} only, "
                f"not {', '.join(users) or 'no one'}; set MEDCOMPRESS_SHARE_WITH="
                f"{','.join(POLYPGEN_SHARE)} on its own line (RC-X2 section 6). Nothing was saved"
            )
        if owner is not None and owner.lower() != POLYPGEN_OWNER:
            raise DatasetError(
                f"{slug} holds PolypGen data: it is saved from Amir's account "
                f"({POLYPGEN_OWNER}) only, not {owner}. Nothing was saved"
            )
    elif kind == "outcomes":
        others = [u for u in users if u not in AUTHORS]
        if others:
            raise DatasetError(
                f"{slug} holds PolypGen outcomes: it is shared with the authors' accounts only "
                f"({', '.join(AUTHORS)}), not {', '.join(others)}; set "
                "MEDCOMPRESS_SHARE_WITH on its own line. Nothing was saved"
            )
        if owner is not None and owner.lower() not in AUTHORS:
            raise DatasetError(f"{slug} holds PolypGen outcomes: it is saved from an author's "
                               f"account only, not {owner}. Nothing was saved")  # fmt: skip
    return kind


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


def _secret_reader(secrets: Callable[[str], str | None] | None) -> Callable[[str], str | None]:
    if secrets is not None:
        given = secrets

        def safe(key: str) -> str | None:
            try:
                return given(key)
            except Exception:  # a missing secret reads as absent
                return None

        return safe
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except ImportError:
        return lambda key: None  # not on Kaggle: the environment only
    client = UserSecretsClient()

    def read(key: str) -> str | None:
        try:
            return client.get_secret(key)
        except Exception:  # the secret is missing or not attached to the notebook
            return None

    return read


def load_credentials(secrets: Callable[[str], str | None] | None = None) -> str | None:
    """Put the Kaggle login into this process's environment, from the environment, else Kaggle
    Secrets: the legacy ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` first, else a new-style
    ``KAGGLE_API_TOKEN`` (no user name; the client finds it). Returns the user name, or ``None``
    for a token login (:func:`api_user` reads it from the client). Never returned, printed or
    written: the key and the token."""
    read = _secret_reader(secrets)
    names = ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")
    values = {k: os.environ.get(k) or None for k in names}
    for key in names:
        if not values[key]:
            values[key] = read(key) or None
    if values["KAGGLE_USERNAME"] and values["KAGGLE_KEY"]:
        os.environ.update({k: str(values[k]) for k in ("KAGGLE_USERNAME", "KAGGLE_KEY")})
        return str(values["KAGGLE_USERNAME"])
    if values["KAGGLE_API_TOKEN"]:
        os.environ["KAGGLE_API_TOKEN"] = str(values["KAGGLE_API_TOKEN"])
        return None
    raise DatasetError("no Kaggle login: add the Kaggle Secrets KAGGLE_USERNAME and KAGGLE_KEY "
                       "(or KAGGLE_API_TOKEN) and attach them to this notebook (Add-ons -> "
                       "Secrets)")  # fmt: skip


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


def api_user(api: Any, given: str | None) -> str:
    """The logged-in user name: the legacy one given, else the one the client found for the
    token."""
    user = given or (getattr(api, "config_values", None) or {}).get("username")
    if not user:
        raise DatasetError("the Kaggle client did not report a user name for this login")
    return str(user)


def check_login(api: Any) -> None:
    """One authenticated call (the user's own dataset list) before anything else: only after it
    has succeeded is a 403 for the new name read as "not visible, so not ours" (2026-12-01:
    Kaggle answers 403, not 404, for a dataset that does not exist)."""
    try:
        api.dataset_list(mine=True)
    except Exception as exc:
        raise DatasetError(f"the Kaggle login does not work (listing your datasets failed: "
                           f"{type(exc).__name__}: {exc})") from exc  # fmt: skip


def _status_code(exc: Exception) -> int | None:
    for holder in (getattr(exc, "response", None), exc):
        code = getattr(holder, "status_code", None) or getattr(holder, "status", None)
        if isinstance(code, int):
            return code
    return None


def _not_found(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return _status_code(exc) == 404 or "404" in text or "not found" in text


def _forbidden(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return _status_code(exc) == 403 or "403" in text or "forbidden" in text


def _unauthorized(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return _status_code(exc) == 401 or "401" in text or "unauthorized" in text


def dataset_exists(api: Any, ref: str) -> bool | None:
    """True when ``ref`` exists, False on "not found", ``None`` on 403 (Kaggle's answer for a
    dataset that does not exist or that this login cannot see; read so only after
    :func:`check_login`) and on 401 (2026-12-14: Kaggle answered 401 to the status of a new
    name right after a working login, in the E5 activation B3 rerun; read as 403); any other
    error is raised. The real guard against writing over an existing dataset is Kaggle's
    refusal of an existing name at creation, and a login that really stopped working fails
    there with its own error."""
    try:
        api.dataset_status(ref)
    except Exception as exc:
        if _not_found(exc):
            return False
        if _forbidden(exc) or _unauthorized(exc):
            return None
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


def readable_files(api: Any, ref: str) -> tuple[int | None, str]:
    """``(files, "")`` when this login can list ``ref``, or ``(None, Kaggle's answer)`` when that
    answer is "not found" or "forbidden": the test of read access to another account's dataset.
    Its status is no such test: :func:`dataset_exists` did not see datasets that are shared with
    the reader and can be attached (2026-12-25). Any other error is raised, and so is an empty
    listing, which shows neither access nor its lack."""
    try:
        files = list_files(api, ref)
    except Exception as exc:
        if _not_found(exc) or _forbidden(exc):
            return None, f"{type(exc).__name__}: {exc}".splitlines()[0][:160]
        raise
    if not files:
        raise DatasetError(f"listing {ref}: no files")
    return len(files), ""


def wait_ready(api: Any, ref: str, timeout_s: float, sleep: Callable[[float], None] = time.sleep,
               clock: Callable[[], float] = time.monotonic) -> float:  # fmt: skip
    """Wait until Kaggle has processed the dataset; returns the seconds waited."""
    start = clock()
    while True:
        try:
            status = str(api.dataset_status(ref)).lower()
        except Exception as exc:  # a dataset just created can be "not found" for a moment
            if not (_not_found(exc) or _forbidden(exc)):
                raise
            status = "not visible yet"
        if status == "ready":
            return clock() - start
        if status in ("error", "failed"):
            raise DatasetError(f"Kaggle reports {ref} as {status}")
        if clock() - start > timeout_s:
            raise DatasetError(f"{ref} is still {status} after {timeout_s / 60:.0f} min")
        sleep(READY_POLL_S)


def quiet_exit(call: Callable[..., Any], *args: Any) -> Any:
    """Call the Kaggle client and turn its ``exit(1)`` into a :class:`DatasetError` that carries
    what it printed. Client 2.2.5 prints the server's errors and exits when it refuses a settings
    update (an unknown collaborator); ``SystemExit`` is not an ``Exception``, so until 2026-12-17
    it ended ``save_dataset.py`` with exit code 1 after ``DATASET OK``."""
    import contextlib
    import io

    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            return call(*args)
    except SystemExit as exc:
        text = " ".join(said.getvalue().split())
        raise DatasetError(text or f"the Kaggle client ended with exit code {exc.code}") from None


def user_names(value: str | None) -> list[str]:
    """Comma-separated Kaggle user names, in lower case as in their page addresses (Kaggle
    refused ``Stamir`` for ``stamir``, 2026-12-17)."""
    return [u.strip().lower() for u in (value or "").split(",") if u.strip()]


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
    return user_names(value)


def sharing_of(api: Any, ref: str, workdir: Path) -> tuple[bool | None, set[str]]:
    """Whether the dataset ``ref`` is private (None: not shown) and who it is shared with, as
    Kaggle gives its settings back to the owner. Reads only."""
    back = Path(quiet_exit(api.dataset_metadata, ref, str(workdir)))
    info = json.loads(back.read_text(encoding="utf-8"))
    info = info.get("info", info)
    listed = {str(c.get("username", "")).lower() for c in info.get("collaborators") or ()}
    return info.get("isPrivate", info.get("is_private")), listed


def share(api: Any, ref: str, title: str, users: Sequence[str], workdir: Path) -> list[str]:
    """Give ``users`` read access to the private dataset ``ref`` and read its settings back.
    The client's metadata update makes a dataset public unless ``isPrivate`` is set, so it is
    always set; a read-back that shows the dataset public raises at once."""
    check_polypgen_sharing(ref.rsplit("/", 1)[-1], (), users)  # by its name: the last guard
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    meta = {"id": ref, "title": title, "isPrivate": True, "licenses": [{"name": LICENSE}],
            "collaborators": [{"username": u, "role": "reader"} for u in users]}  # fmt: skip
    (workdir / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    quiet_exit(api.dataset_metadata_update, ref, str(workdir))
    notes = []
    try:
        private, listed = sharing_of(api, ref, workdir / "read_back")
    except Exception as exc:  # the settings were sent; only the check is missing
        return [f"shared with {', '.join(users)}; the read-back failed ({exc})"]
    if private is False:
        raise DatasetError(f"{ref} IS PUBLIC after sharing: make it private on Kaggle now")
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
    check_login(api)  # an authenticated call first: then a 403 below means "not visible"
    exists = dataset_exists(api, ref)  # True, False, or None (403: not visible)
    if exists and not new_version:
        raise DatasetError(f"{ref} already exists: choose another name, or pass --new-version to "
                           "add a version to it")  # fmt: skip
    if new_version and exists is False:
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
        text = str(error or status)
        if "in use" in text.lower() or "exist" in text.lower():
            raise DatasetError(f"{ref} already exists: Kaggle refused the name ({text}); choose "
                               "another name, or pass --new-version")  # fmt: skip
        raise DatasetError(f"Kaggle refused {ref}: {text}")
    waited = wait_ready(api, ref, ready_timeout_s, sleep=sleep)
    listed = list_files(api, ref)
    layout = match_listing(listed, files) if verify else None
    return SaveResult(ref, len(files), total, layout, listed, upload, waited)


def dataset_title(slug: str, title: str | None = None) -> str:
    """The title a dataset is created with (6-50 characters; the slug by default)."""
    return (title or slug)[:50].ljust(6, "-")
