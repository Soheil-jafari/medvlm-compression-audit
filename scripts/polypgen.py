#!/usr/bin/env python
"""PolypGen (RC-X2): describe the download, and check its overlap with our Kvasir images (CPU).

``layout``: whether the release's folders are what the loader reads correctly (counts and folder
patterns only, digits shown as #), and where the release gives a video sequence's centre; run it
first. It exits 6 with the differences if they are not, and nothing else is run on it then.
Sequences without a centre are a recorded state, not a stop (amendment of 2026-12-18): their
images count in the overall analysis only. ``--centre-map`` (every command): the authors'
sequence-to-centre map, a JSON file (``data/polypgen.read_centre_map``); a map that names a
sequence the release lacks, or contradicts a path, exits 6. ``--link-images`` also makes the
images-only folder that the dHash count (``prepare_data.py overlap``) needs.

``describe``: counts per centre (images, masks, sequences, clusters, positives, negatives,
unlabelled frames) to ``results/data/polypgen_describe.csv``; run it first and read the counts
before anything is used (the loader's layout rules are in ``data/polypgen.py``).

``freeze`` (part B, after ``overlap``): the external set, frozen once: the labelled images
minus those the filter removed. Writes the set to ``--private-dir`` (file names: never
committed) and commits ``results/data/polypgen_external.csv`` (counts) and
``results/data/polypgen_external.json`` (its digest and size; every scoring run checks it).

``overlap``: the held-out filter of D02 amendment 6 against our training split, with the same
settings as for our filtered test (F 0.86), counts per centre to
``results/data/polypgen_heldout_filter.csv``; the list of removed images goes to
``--private-dir`` only (outside the repository, never committed). Our training embeddings come
from RC-D1-embed's output (``--embed-dir``) or are computed again with the pinned model.

``scoring-checks`` (the first scoring session, before any model is loaded; research lead,
2026-12-23): counts only, nothing written. The frozen set against its committed digests, its files
under ``--root``, the committed non-finite list; the set's sizes after the drop; how many frozen
images lie within 4 dHash bits of one of our training, validation or test images. These counts are
reported and never stop the session (reading of 2026-12-23); it stops (exit 5) only on something it
could not check or count.

``restore`` (every scoring session, first; research lead, 2026-12-23): the packed release
(``polypgen-raw-packed``) into a new folder outside the notebook's output, checked
(``restore_release``); prints counts, the time, the disk and the release's digest, no file name. The
first session writes that digest with ``--record``; it is then committed as
``results/data/polypgen_release_tree.json``, and every later session stops (exit 5) if it is
missing or differs.

Example (Kaggle CPU notebook, medcompress-data and the PolypGen dataset attached):
    DATA=$(python scripts/find_inputs.py data) || exit 1
    POLYPGEN=/kaggle/input/datasets/<user>/<polypgen-dataset>
    python scripts/polypgen.py describe --root $POLYPGEN
    python scripts/polypgen.py overlap --root $POLYPGEN --data-root $DATA \\
        --private-dir /kaggle/working/polypgen_private
    python scripts/polypgen.py freeze --root $POLYPGEN \\
        --private-dir /kaggle/working/polypgen_private
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


LAYOUT_DIFFERS = 6


def read_release(args: argparse.Namespace) -> tuple:
    """The release's items with their centres: the authors' map's if ``--centre-map`` gives one,
    else the ones the release's own files give (reading of 2026-12-20); and the centres the
    release gives (None with the map) and the check of the concatenated copies. Read once."""
    from medcompress.data.polypgen import (
        apply_centre_map,
        apply_release_centres,
        concatenated_check,
        release_centres,
        scan,
    )

    if getattr(args, "_read", None) is None:
        items = scan(args.root)
        concatenated = concatenated_check(args.root, items)
        mapped = centre_map(args)
        if mapped is not None:
            args._read = (apply_centre_map(items, mapped), None, concatenated)
        else:
            release = release_centres(args.root, items, concatenated)
            args._read = (apply_release_centres(items, release), release, concatenated)
    return args._read


def read_items(args: argparse.Namespace) -> list:
    """The release's items with their centres (:func:`read_release`)."""
    return read_release(args)[0]


def centre_map(args: argparse.Namespace):  # noqa: ANN201
    from medcompress.data.polypgen import read_centre_map

    path = getattr(args, "centre_map", None)
    return None if path is None else read_centre_map(path)


def layout(args: argparse.Namespace) -> int:
    from medcompress.data.polypgen import (
        centre_search,
        folder_patterns,
        layout_notes,
        layout_problems,
        link_images,
        unknown_centres,
    )

    print("files per folder pattern (digits as #):")
    for (folder, suffix), count in sorted(folder_patterns(args.root).items()):
        print(f"  {folder}/*{suffix}: {count}")
    items, release, concatenated = read_release(args)
    problems = layout_problems(args.root, items, concatenated)
    labelled = sum(i.labelled for i in items)
    print(f"the loader reads {len(items)} images, {labelled} labelled, "
          f"{sum(i.mask is not None for i in items)} with a mask, "
          f"{len({i.cluster for i in items})} clusters")  # fmt: skip
    for note in layout_notes(args.root, items):
        print(f"note: {note}")
    if concatenated.files:
        print(f"concatenated copies: {concatenated.line()}")
    print("a centre for each video sequence, searched in the release (counts only):")
    for line in centre_search(args.root, items):
        print(f"  {line}")
    if release is not None:
        print("centres the release gives (reading of 2026-12-20; counts and sequence names):")
        for line in release.lines():
            print(f"  {line}")
    if problems:
        print("STOP: the layout differs from what src/medcompress/data/polypgen.py expects:")
        for problem in problems:
            print(f"  - {problem}")
        return LAYOUT_DIFFERS
    if args.link_images is not None:
        print(f"linked {link_images(args.root, items, args.link_images)} images (no masks)")
    mapped = centre_map(args)
    if mapped:
        print(f"centres: the authors map, {mapped.source}")
    else:
        print(f"centres: {'release-internal' if release.centres else 'no map'}")
    unknown = unknown_centres(items)
    if unknown:
        print(f"CENTRE UNKNOWN (recorded, not a stop): {unknown}")
    print("LAYOUT OK")
    return 0


def describe(args: argparse.Namespace) -> int:
    from medcompress.data.polypgen import describe_rows, mask_folder_others, polyp_area
    from medcompress.utils.io import append_results

    items = read_items(args)
    if not items:
        print(f"STOP: no images under {args.root}", file=sys.stderr)
        return 5
    areas = {i.image: polyp_area(args.root, i) for i in items if i.labelled}
    rows = describe_rows(items, areas, args.root)
    target = args.results_root / "data" / "polypgen_describe.csv"
    target.unlink(missing_ok=True)
    append_results(rows, target)
    for row in rows:
        print(f"{row['metric']}: {row['value']:g}")
    others = mask_folder_others(args.root)
    if others:  # folder names only (research lead, 2026-12-20): not read, no stop
        print(f"files that are no image in mask folders: {sum(others.values())}, in "
              f"{', '.join(sorted(others))}")  # fmt: skip
    print(f"wrote {target}")
    return 0


def overlap(args: argparse.Namespace) -> int:
    import numpy as np

    from medcompress.config import load_config
    from medcompress.data.dedup import image_features
    from medcompress.data.embeddings import (
        EmbeddingSettings,
        embed_images,
        load_embeddings,
        make_embedder,
    )
    from medcompress.data.polypgen import heldout_flags, overlap_rows
    from medcompress.data.prepare import crop_settings
    from medcompress.data.prepared import load_prepared
    from medcompress.utils.bundles import BundleError, attach_data
    from medcompress.utils.io import append_results

    dataset = load_config("data/kvasir_vqa_x1.yaml")["dataset"]
    try:
        paths = attach_data({}, args.data_root)
    except BundleError as exc:
        print(f"check failed: {exc}", file=sys.stderr)
        return 5
    data_root, private = paths.root / "data", paths.root / "private"
    train = sorted({s.image_path for s in load_prepared(data_root, dataset, private)["train"]})
    items = [i for i in read_items(args) if i.labelled]
    crop = crop_settings(dataset)
    ours = {f"kvasir/{p}": data_root / p for p in train}
    theirs = {f"polypgen/{i.image}": Path(args.root) / i.image for i in items}
    fingerprints, signatures = {}, {}
    for key, path in {**ours, **theirs}.items():
        fingerprints[key], signatures[key] = image_features(str(path), crop)
    settings = EmbeddingSettings.from_config(dataset)
    if args.model:
        settings = EmbeddingSettings(args.model, None, settings.side, settings.centre_fraction)
    embedder = make_embedder(settings.model, settings.revision)
    if args.embed_dir is not None:  # our training images from RC-D1-embed's output
        path = args.embed_dir / "embeddings.npz"
        with np.load(path, allow_pickle=False) as saved:
            saved_images = [str(x) for x in saved["images"]]
        saved_emb, _ = load_embeddings(path, saved_images, settings)
        row = {p: k for k, p in enumerate(saved_images)}
        missing = [p for p in train if p not in row]
        if missing:
            print(f"STOP: {path} lacks {len(missing)} training images", file=sys.stderr)
            return 5
        ours_full = saved_emb["full"][[row[p] for p in train]]
    else:
        ours_full = embed_images([str(p) for p in ours.values()], embedder, settings)["full"]
    theirs_full = embed_images([str(p) for p in theirs.values()], embedder, settings)["full"]
    images = [*ours, *theirs]
    full = np.concatenate([ours_full, theirs_full])
    flags = heldout_flags(list(theirs), list(ours), fingerprints, signatures, {"full": full},
                          images, crop)  # fmt: skip
    by_image = {key.split("/", 1)[1]: why for key, why in flags.items()}
    rows = overlap_rows(items, by_image)
    target = args.results_root / "data" / "polypgen_heldout_filter.csv"
    target.unlink(missing_ok=True)
    append_results(rows, target)
    args.private_dir.mkdir(parents=True, exist_ok=True)
    removed = sorted(k for k, why in by_image.items() if any(why.values()))
    (args.private_dir / "polypgen_removed.json").write_text(json.dumps(removed, indent=1))
    for row in rows:
        print(f"{row['metric']}: {row['value']:g}")
    print(f"wrote {target}; the removed images are listed in {args.private_dir} (private)")
    return 0


def freeze(args: argparse.Namespace) -> int:
    """The external set, frozen once (RC-X2 part B; decision of 2026-12-13): the labelled
    images minus those the held-out filter removed (``overlap``'s private list)."""
    from medcompress.config import load_config
    from medcompress.data.polypgen import (
        centre_problems,
        freeze_counts,
        freeze_rows,
        polyp_area,
        unknown_centres,
        unlabelled_problem,
        unlabelled_record,
        write_record,
        write_set,
    )
    from medcompress.utils.io import append_results

    removed_path = args.private_dir / "polypgen_removed.json"
    if not removed_path.is_file():
        print(f"STOP: {removed_path} is missing: run `overlap` first", file=sys.stderr)
        return 5
    removed = set(json.loads(removed_path.read_text(encoding="utf-8")))
    items, release, _ = read_release(args)
    if not items:
        print(f"STOP: no images under {args.root}", file=sys.stderr)
        return 5
    problems = centre_problems(items)
    if too_many := unlabelled_problem(items):
        problems.append(too_many)
    if problems:
        print(f"STOP: not frozen: {'; '.join(problems)}", file=sys.stderr)
        return LAYOUT_DIFFERS
    unknown = unknown_centres([i for i in items if i.labelled])
    if unknown:
        print(f"CENTRE UNKNOWN (recorded in the record): {unknown}")
    areas = {i.image: polyp_area(args.root, i) for i in items if i.labelled}
    rows = freeze_rows(items, areas, removed)
    domain = load_config("domain/endoscopy.yaml")["domain"]
    q1 = float(domain["small_findings"]["thresholds"][0])  # our training q1, unchanged
    private = write_set(args.private_dir, rows)
    left_out = unlabelled_record(args.root, items)
    record = write_record(args.results_root, rows, centre_map(args), release, left_out)
    print(f"left out without a mask: {left_out['images']} images (hashed ids in the record), "
          f"{left_out['orphan_masks']} masks matched to no image")  # fmt: skip
    target = args.results_root / "data" / "polypgen_external.csv"
    target.unlink(missing_ok=True)
    labelled = [i for i in items if i.labelled]
    left_out = sum(i.image in removed for i in labelled)
    counts = freeze_counts(rows, q1, removed=left_out, unlabelled=len(items) - len(labelled))
    append_results(counts, target)
    for row in counts:
        print(f"{row['metric']}: {row['value']:g}")
    print(
        f"froze {len(rows)} images ({len(removed)} removed by the filter); wrote {target} "
        f"and {record} (commit both); the set is in {private} (private, never committed)"
    )
    return 0


def restore(args: argparse.Namespace) -> int:
    """The packed release into ``--out``, against the committed record and digest."""
    import shutil
    import sqlite3
    import time

    from medcompress.data.polypgen import (
        RELEASE_RECORD,
        RELEASE_TREE,
        RestoreError,
        restore_release,
    )

    pinned_path = args.results_root / RELEASE_TREE
    pinned = json.loads(pinned_path.read_text("utf-8")) if pinned_path.is_file() else None
    if pinned is None and args.record is None:
        print("STOP: the release's digest is not committed yet: the first scoring session "
              "records it (--record)", file=sys.stderr)  # fmt: skip
        return 5
    if f"{args.out.as_posix()}/".startswith("/kaggle/working/"):
        print("STOP: --out is in the notebook's output; use /kaggle/temp", file=sys.stderr)
        return 5
    start = time.monotonic()
    try:
        release = json.loads((args.results_root / RELEASE_RECORD).read_text("utf-8"))
        tree = restore_release(args.packed, args.out, release)
    except RestoreError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 5
    except (OSError, sqlite3.Error) as exc:  # their text may hold a path
        why = getattr(exc, "strerror", None) or "no reason given"
        print(f"STOP: the restore failed ({type(exc).__name__}, {why})", file=sys.stderr)
        return 5
    free, minutes = shutil.disk_usage(args.out).free / 1e9, (time.monotonic() - start) / 60
    print(f"release restored: {tree['files']} files, {tree['bytes'] / 1e9:.2f} GB, "
          f"{minutes:.1f} min; {free:.1f} GB still free there")  # fmt: skip
    print("previews and total size: as in the committed release record")
    if pinned is not None and tree != pinned:
        print(f"release digest: {tree['sha256']}")
        print("STOP: this is not the release the first scoring session read", file=sys.stderr)
        return 5
    print(f"release digest: {tree['sha256']} "
          f"({'as committed' if pinned else 'first session: to be committed'})")  # fmt: skip
    if args.record is not None:
        args.record.write_text(json.dumps(tree, indent=2) + "\n", encoding="utf-8")
    print("RESTORE OK")
    return 0


def scoring_checks(args: argparse.Namespace) -> int:
    """Counts only, before any model is scored on the frozen set (research lead, 2026-12-23)."""
    from medcompress.config import ConfigError, load_config
    from medcompress.data.dedup import image_fingerprint
    from medcompress.data.heldout_filter import FILTER_BITS
    from medcompress.data.nonfinite import drop_path, read_drop
    from medcompress.data.polypgen import (
        CHECKED_GROUPS,
        EXTERNAL_SPLIT,
        after_drop,
        freeze_counts,
        load_external,
        missing_files,
        near_counts,
        read_set,
    )
    from medcompress.data.prepared import load_prepared, pinned_split_sha256
    from medcompress.utils.bundles import BundleError, attach_data

    dataset = load_config("data/kvasir_vqa_x1.yaml")["dataset"]
    q1 = float(load_config("domain/endoscopy.yaml")["domain"]["small_findings"]["thresholds"][0])
    paths = {"external_set": str(args.private_dir), "external_root": str(args.root),
             "results_root": str(args.results_root)}  # fmt: skip
    try:
        load_external({"paths": paths})  # the set and its subset against the committed digests
        rows = read_set(args.private_dir)
        listed = read_drop(args.results_root, EXTERNAL_SPLIT)
        if listed is None:
            raise ConfigError(f"no committed list at {drop_path('results', EXTERNAL_SPLIT)}")
        kept = after_drop(rows, listed)
        shared = attach_data({}, args.data_root)
        data = shared.root / "data"
        splits = load_prepared(data, dataset, shared.root / "private",
                               expected_split_sha256=pinned_split_sha256(dataset))  # fmt: skip
    except (BundleError, ConfigError, ValueError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 5
    absent = missing_files(args.root, rows)
    if absent:
        print(f"STOP: {absent} images or masks of the frozen set are not under --root",
              file=sys.stderr)  # fmt: skip
        return 5
    print(f"frozen set: {len(rows)} images, digests as committed; {len(listed)} on the non-finite "
          f"list, all in the set; {len(kept)} are scored")  # fmt: skip
    before = {r["metric"]: int(r["value"]) for r in freeze_counts(rows, q1)}
    after = {r["metric"]: int(r["value"]) for r in freeze_counts(kept, q1)}
    sizes = [f"{name}{group}" for group in CHECKED_GROUPS
             for name in ("images", "positives", "negatives", "small_positives", "clusters",
                          "reliance_subset_images", "reliance_subset_positives")]  # fmt: skip
    lacking = [s for s in sizes if f"polypgen_external:{s}" not in after]
    if lacking:  # never printed as a 0 that was not counted
        print(f"STOP: not counted after the drop: {', '.join(lacking)}", file=sys.stderr)
        return 5
    print("after the drop (before it):")
    for size in sizes:
        key = f"polypgen_external:{size}"
        print(f"  {size}: {after[key]} ({before[key]})")
    prints = {str(r["sample_id"]): image_fingerprint(str(Path(args.root) / str(r["image"])))
              for r in rows}  # fmt: skip
    ours = {name: {p: image_fingerprint(str(data / p)) for p in {s.image_path for s in samples}}
            for name, samples in splits.items()}  # fmt: skip
    try:
        near = near_counts(prints, ours, FILTER_BITS)
    except ValueError as exc:  # an empty split
        print(f"STOP: {exc}", file=sys.stderr)
        return 5
    print(
        "our images: " + ", ".join(f"{name} {len(ours[name])}" for name in ("train", "val", "test"))
    )
    print(f"frozen images within {FILTER_BITS} dHash bits of one of ours (of {len(rows)}):")
    for name in ("train", "val", "test", "val or test"):  # reported, whatever the count
        print(f"  {name}: {near[name]} ({100 * near[name] / len(rows):.2f} % of the frozen set)")
    print("SCORING CHECKS OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    zero = sub.add_parser("layout", help="do the release's folders fit the loader?")
    zero.add_argument("--root", type=Path, required=True)
    zero.add_argument("--link-images", type=Path, default=None, help="make this folder of links")
    one = sub.add_parser("describe", help="counts per centre")
    one.add_argument("--root", type=Path, required=True)
    one.add_argument("--results-root", type=Path, default=Path("results"))
    two = sub.add_parser("overlap", help="the held-out filter against our training images")
    two.add_argument("--root", type=Path, required=True)
    two.add_argument("--data-root", type=Path, required=True, help="the shared data (RC-D1)")
    two.add_argument("--private-dir", type=Path, required=True, help="outside the repository")
    two.add_argument("--embed-dir", type=Path, default=None, help="RC-D1-embed's output")
    two.add_argument("--model", default=None, help="embedding model (tests: tiny)")
    two.add_argument("--results-root", type=Path, default=Path("results"))
    three = sub.add_parser("freeze", help="the external set, frozen once (part B)")
    three.add_argument("--root", type=Path, required=True)
    three.add_argument("--private-dir", type=Path, required=True, help="overlap's folder")
    three.add_argument("--results-root", type=Path, default=Path("results"))
    four = sub.add_parser("scoring-checks", help="counts only, before the first scoring session")
    four.add_argument("--root", type=Path, required=True)
    four.add_argument("--private-dir", type=Path, required=True, help="the frozen set's folder")
    four.add_argument("--data-root", type=Path, required=True, help="the shared data (RC-D1)")
    four.add_argument("--results-root", type=Path, default=Path("results"))
    five = sub.add_parser("restore", help="the packed release, before a scoring session")
    five.add_argument("--packed", type=Path, required=True, help="polypgen.sqlite")
    five.add_argument("--out", type=Path, required=True, help="a new folder in /kaggle/temp")
    five.add_argument("--record", type=Path, default=None, help="first session: write the digest")
    five.add_argument("--results-root", type=Path, default=Path("results"))
    for command in (zero, one, two, three):
        command.add_argument("--centre-map", type=Path, default=None,
                             help="the authors' sequence-to-centre map (JSON)")  # fmt: skip
    args = parser.parse_args(argv)
    commands = {"layout": layout, "describe": describe, "overlap": overlap, "freeze": freeze,
                "scoring-checks": scoring_checks, "restore": restore}  # fmt: skip
    from medcompress.data.polypgen import CentreMapError

    try:
        return commands[args.command](args)
    except CentreMapError as exc:
        print(f"STOP: the centre map: {exc}", file=sys.stderr)
        return LAYOUT_DIFFERS


if __name__ == "__main__":
    sys.exit(main())
