#!/usr/bin/env python
"""Save folders of this Kaggle notebook as ONE private Kaggle dataset, through the Kaggle API.

    python scripts/save_dataset.py --name e7-b3-seed0 --src /kaggle/working/handoff
    python scripts/save_dataset.py --layout-test medcompress-layout-test   # once per account

Each ``--src`` folder is packed as one archive (stored zip, entries ``<folder>/<path>``) and
uploaded; Kaggle unpacks it. Afterwards the dataset's file list is compared with the source,
name by name and size by size, and the script prints ``DATASET OK <user>/<slug>`` (exit 0) or
``DATASET ERROR: ...`` (exit 1). An existing name stops the script unless ``--new-version``.

Credentials: Kaggle Secrets ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` attached to the notebook (or
the same environment variables), else a new-style ``KAGGLE_API_TOKEN``; never printed or
written. The notebook needs Internet on. Kaggle answers 403 (not 404) for a name that does not
exist yet: after one authenticated call (your own dataset list) that is read as "not visible",
and Kaggle's refusal of an existing name at creation stays the guard. Tested clients: 2.2.5 (the
cells pin it); 2.0.2 (the notebook image) has the same signatures for every call used here.
Sharing: ``--share-with a,b`` (or the environment variable or Kaggle Secret
``MEDCOMPRESS_SHARE_WITH``) gives those Kaggle users read access; the dataset stays private and
its settings are read back. After ``DATASET OK`` nothing about sharing changes the exit code: a
failure prints ``SHARE ERROR: <reason>`` and the exit stays 0 (the data are safe).

PolypGen (research lead, 2026-12-20; RC-X2 section 6): a dataset whose name starts with
``polypgen``, or whose source holds a PolypGen path (the name, the release's folders ``data_C<n>``,
``sequenceData``, ``imagesAll_positive``, or the frozen set's ``external_test.csv``), is refused
with ``DATASET ERROR`` before anything is uploaded unless its share list is exactly
``soheiljafarifard`` and the account is Amir's (``stamir``). A PolypGen scoring hand-off
(``*_external_outcomes``, ``outcomes_external.npz``) may be shared with the authors' accounts only.

``--layout-test <slug>`` uploads a tiny tree packed three ways (zip with entries relative to the
folder, as the Kaggle client packs it; zip with the folder name inside; tar with the folder name
inside) into one test dataset and prints, for each, the layout Kaggle produced, so the layout of
real hand-offs is known before the first one. Delete the test dataset afterwards on Kaggle.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _staging(given: Path | None) -> Path:
    if given is not None:
        return given
    if Path("/kaggle/temp").parent.is_dir():  # off /kaggle/working (its 20 GB output limit)
        return Path("/kaggle/temp/save_dataset")
    return Path(tempfile.mkdtemp(prefix="save_dataset_")) / "staging"


def share_line(api, ref: str, title: str, users: list[str], staging: Path) -> str:  # noqa: ANN001
    """Share after the dataset is saved and checked; its own result line, never hiding OK."""
    from medcompress.utils.kaggle_dataset import DatasetError, share

    if not users:
        return ("SHARE: not shared (MEDCOMPRESS_SHARE_WITH unset); share it on Kaggle if another "
                "account needs it")  # fmt: skip
    try:
        notes = share(api, ref, title, users, staging / "share")
    except Exception as exc:  # the dataset exists and was checked; only the sharing failed
        why = str(exc) if isinstance(exc, DatasetError) else f"{type(exc).__name__}: {exc}"
        return f"SHARE ERROR: {why}; the dataset is saved; share {ref} on Kaggle by hand"
    return "SHARE OK " + "; ".join(notes)


def layout_test(api, user: str, slug: str, staging: Path) -> int:  # noqa: ANN001
    from medcompress.utils.kaggle_dataset import (
        DatasetError,
        match_listing,
        save,
        share_with_default,
        source_files,
    )

    root = Path(tempfile.mkdtemp(prefix="layout_test_"))
    packing = {"flat_zip": ("zip", False), "inside_zip": ("zip", True), "inside_tar": ("tar", True)}
    sources = []
    for name in packing:
        tree = root / name
        (tree / "bundle_x" / "sub").mkdir(parents=True)
        (tree / "bundle_x" / "bundle_manifest.json").write_text('{"kind": "test"}\n')
        (tree / "bundle_x" / "sub" / "weights.bin").write_bytes(bytes(range(256)) * 4)
        (tree / "top.txt").write_text("layout test\n")
        sources.append(tree)
    result = save(api, user, slug, sources, staging, packing=list(packing.values()), verify=False)
    print(f"uploaded in {result.upload_seconds:.1f} s; processed in {result.ready_seconds:.1f} s")
    print("Kaggle lists:")
    for name, size in sorted(result.listed.items()):
        print(f"  {name}  ({size} bytes)")
    for src in sources:
        files = source_files([src])
        try:
            print(f"{src.name}: layout {match_listing(result.listed, files, sources=1)}")
        except DatasetError as exc:
            print(f"{src.name}: no layout matched: {exc}")
    from medcompress.utils.kaggle_dataset import dataset_title

    print(share_line(api, result.ref, dataset_title(slug), share_with_default(), staging))
    print(f"LAYOUT TEST DONE {result.ref} (delete it on Kaggle when read)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", help="the dataset's slug, e.g. e7-b3-seed0")
    parser.add_argument("--src", type=Path, action="append", default=[], help="a folder to save")
    parser.add_argument("--new-version", action="store_true", help="add a version if it exists")
    parser.add_argument("--title", default=None, help="default: the slug")
    parser.add_argument("--staging", type=Path, default=None, help="where the archives are packed")
    parser.add_argument("--ready-timeout-min", type=float, default=90.0)
    parser.add_argument("--share-with", default=None, help="Kaggle user names, comma-separated")
    parser.add_argument("--layout-test", metavar="SLUG", default=None)
    args = parser.parse_args(argv)

    from medcompress.utils.kaggle_dataset import (
        DatasetError,
        api_user,
        check_polypgen_sharing,
        check_slug,
        kaggle_api,
        load_credentials,
        save,
        share_with_default,
        source_files,
        user_names,
    )

    if args.layout_test is None and (not args.name or not args.src):
        parser.error("give --name and at least one --src (or --layout-test SLUG)")
    try:
        users: list[str] = []
        if args.layout_test is None:
            check_slug(args.name)
            files = source_files(args.src)  # checked before any credential is read
            given_list = args.share_with
            users = user_names(given_list) if given_list is not None else share_with_default()
            kind = check_polypgen_sharing(args.name, files, users)  # before any upload
            print(f"saving {len(files)} files ({sum(f.size for f in files) / 1e9:.2f} GB) from "
                  f"{', '.join(map(str, args.src))} as {args.name}", flush=True)  # fmt: skip
            if kind:
                print(f"PolypGen {kind}: share list {', '.join(users) or 'none'} (allowed)",
                      flush=True)  # fmt: skip
        given = load_credentials()
        api = kaggle_api()
        user = api_user(api, given)
        print(f"logged in as {user} ({'legacy key' if given else 'API token'})", flush=True)
        if args.layout_test is None:
            check_polypgen_sharing(args.name, files, users, owner=user)
        try:
            from importlib.metadata import version

            print(f"kaggle client {version('kaggle')}", flush=True)
        except Exception:  # the version is information only
            pass
        staging = _staging(args.staging)
        if args.layout_test is not None:
            return layout_test(api, user, check_slug(args.layout_test), staging)
        result = save(api, user, args.name, args.src, staging, new_version=args.new_version,
                      title=args.title, ready_timeout_s=args.ready_timeout_min * 60)  # fmt: skip
    except DatasetError as exc:
        print(f"DATASET ERROR: {exc}", flush=True)
        return 1
    except (Exception, SystemExit) as exc:  # any other failure, the client's own exit included,
        # still ends with a DATASET line (2026-12-14)
        import traceback

        traceback.print_exc()
        print(f"DATASET ERROR: {type(exc).__name__}: {exc}", flush=True)
        return 1
    rate = result.bytes / 1e6 / result.upload_seconds if result.upload_seconds else float("nan")
    print(f"uploaded {result.bytes / 1e9:.2f} GB in {result.upload_seconds / 60:.1f} min "
          f"({rate:.0f} MB/s); processed by Kaggle in {result.ready_seconds / 60:.1f} min; "
          f"layout {result.layout}", flush=True)  # fmt: skip
    print(f"DATASET OK {result.ref} ({result.files} files, names and sizes match the source)",
          flush=True)  # fmt: skip
    from medcompress.utils.kaggle_dataset import dataset_title

    print(share_line(api, result.ref, dataset_title(args.name, args.title), users, staging))
    return 0


if __name__ == "__main__":
    sys.exit(main())
