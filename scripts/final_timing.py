#!/usr/bin/env python
"""RC-T1: the final timing on one rented GPU, step by step (docs/runs/RC-T1_final_timing.md).

  sizes      can this Kaggle login read every dataset, and how much is there to download
  check      the machine: the decided GPU, alone and idle, the libraries, the free disk
  download   the datasets (Kaggle login from the environment only) and the two public base models
  run        time every model, one process each; the same command continues after a stop
  verify     the card's pass criteria
  pack       the zip to send

--dry-run takes the same way on a Kaggle T4 with fewer passes; no table reads its files.
Used by: RC-T1.

Example:
    python scripts/final_timing.py run --input-root /workspace/rct1/input --work /workspace/rct1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from medcompress import final_timing as ft  # noqa: E402
from medcompress.config import ConfigError, load_config  # noqa: E402


def _login():  # noqa: ANN202
    from medcompress.utils.kaggle_dataset import check_login, kaggle_api, load_credentials

    load_credentials()
    api = kaggle_api()
    check_login(api)
    return api


def _hub_bytes(source: str, revision: str) -> int:
    from huggingface_hub import HfApi

    info = HfApi().model_info(source, revision=revision, files_metadata=True)
    return sum(f.size or 0 for f in info.siblings or ())


def sizes(models: list[ft.TimedModel], config: dict) -> int:
    listed = ft.listed_sizes(_login(), ft.datasets_of(models))
    total = 0
    for ref, files in listed.items():
        size = sum(files.values())
        total += size
        print(f"READABLE {ref}: {len(files)} files, {size / 1e9:.2f} GB")
    for source, revision in ft.base_models(config):
        size = _hub_bytes(source, revision)
        total += size
        print(f"PUBLIC   {source}: {size / 1e9:.2f} GB")
    print(f"TOTAL {total / 1e9:.1f} GB to download")
    return 0


def download(models: list[ft.TimedModel], config: dict, input_root: Path, hub: bool) -> int:
    api = _login()
    refs = ft.datasets_of(models)
    listed = ft.listed_sizes(api, refs)  # every dataset is readable before the first download
    for ref in refs:
        print(ft.download_dataset(api, ref, input_root, listed[ref]), flush=True)
    if hub:
        from huggingface_hub import snapshot_download

        for source, revision in ft.base_models(config):
            snapshot_download(source, revision=revision)
            print(f"{source}: in the local model cache", flush=True)
    print("DOWNLOAD OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("sizes", "check", "download", "run", "verify", "pack"))
    parser.add_argument("--work", type=Path, default=Path("/workspace/rct1"))
    parser.add_argument("--input-root", type=Path, default=None, help="default <work>/input")
    parser.add_argument("--only", nargs="*", help="model keys, e.g. E0 E3-w4 E7-B2")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-hub", action="store_true", help="download: skip the base models")
    args = parser.parse_args(argv)
    input_root = args.input_root or args.work / "input"
    config = load_config("base.yaml")
    try:
        models = ft.pick(args.only)
        if args.step == "sizes":
            return sizes(models, config)
        if args.step == "download":
            return download(models, config, input_root, not args.no_hub)
        if args.step == "check":
            expected, _ = ft.expected_run(config, args.dry_run)
            for line in ft.check_machine(expected, args.work, dry_run=args.dry_run):
                print(line)
            print("CHECK OK")
            return 0
        if args.step == "run":
            lines = ft.run_models(models, config=config, input_root=input_root, work=args.work,
                                  repo=REPO, dry_run=args.dry_run)  # fmt: skip
            failed = [x for x in lines if "FAIL" in x]
            print(f"RUN {'OK' if not failed else 'HAS FAILURES'}: {len(lines)} models")
            return 1 if failed else 0
        if args.step == "verify":
            ok, lines = ft.verify(args.work, config, dry_run=args.dry_run, models=models)
            print("\n".join(lines))
            return 0 if ok else 1
        from medcompress.utils.bundles import git_commit

        ok, target = ft.pack(args.work, config, commit=git_commit(REPO), dry_run=args.dry_run,
                             models=models)  # fmt: skip
        print(f"{'PACK OK' if ok else 'PACKED, BUT NOT COMPLETE'}: {target}")
        return 0 if ok else 1
    except (ConfigError, RuntimeError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
