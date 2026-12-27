#!/usr/bin/env python
"""Whether a Kaggle notebook has everything its cell needs, before any GPU work.

    python scripts/check_session.py --user soheiljafarifard --gpus 1 --share-with stamir \
        soheiljafarifard/medcompress-data stamir/polypgen-external-set

Several saves failed in December because a Secret was off: the login is tried here, with one
call, not after hours of running. Checks, and prints every problem at once:

* each dataset, by its address ``user/name`` (its title can differ), is attached and not empty;
* the Kaggle login of the Secrets works and is the account ``--user``;
* ``MEDCOMPRESS_SHARE_WITH`` names exactly the accounts of ``--share-with``;
* at least ``--gpus`` GPUs are there;
* nothing of PolypGen is attached on an account other than the two authors'.

Reads only. Exit 0 with ``SESSION OK``, else 3 with one ``STOP:`` line per problem. No key is
printed.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

LIMIT = 50
"""Datasets one notebook may hold (research lead, 2026-12-27)."""
POLYPGEN_ACCOUNTS = ("soheiljafarifard", "stamir")
POLYPGEN_NAMES = ("polypgen", "x2s-", "ph-")
"""How the datasets with PolypGen's images, its frozen set or outcomes on it begin."""


def mounted(address: str, root: Path) -> bool:
    """Whether the dataset is attached: ``<root>/datasets/<user>/<name>`` or ``<root>/<name>``."""
    owner, _, name = address.partition("/")
    return any(p.is_dir() and any(p.iterdir()) for p in (root / "datasets" / owner / name,
                                                         root / name))  # fmt: skip


def gpu_count() -> int:
    """The GPUs torch sees."""
    import torch

    return int(torch.cuda.device_count())


def login() -> str:
    """The account of the Secrets' login, after one call that needs it."""
    from medcompress.utils.kaggle_dataset import (
        api_user,
        check_login,
        kaggle_api,
        load_credentials,
        quiet_exit,
    )

    given = load_credentials()
    api = quiet_exit(kaggle_api)
    check_login(api)
    return api_user(api, given).lower()


def problems(args: argparse.Namespace, root: Path, gpus: Callable[[], int],
             account: Callable[[], str]) -> list[str]:  # fmt: skip
    """Every reason not to start."""
    from medcompress.utils.kaggle_dataset import DatasetError, user_names

    out = []
    if len(args.datasets) > LIMIT:
        out.append(f"{len(args.datasets)} datasets, more than the {LIMIT} a notebook may hold")
    out += [f"not attached: {d} (Add Input, by this address)"
            for d in args.datasets if not mounted(d, root)]  # fmt: skip
    names = [d.partition("/")[2] for d in args.datasets]
    if args.user not in POLYPGEN_ACCOUNTS and any(n.startswith(POLYPGEN_NAMES) for n in names):
        out.append(f"PolypGen belongs to the two authors' accounts only, never to {args.user}")
    if not args.no_login:
        try:
            who = account()
            if who != args.user:
                out.append(f"the Secrets log in as {who}, not {args.user}")
        except DatasetError as exc:
            out.append(str(exc))
    share = user_names(os.environ.get("MEDCOMPRESS_SHARE_WITH"))
    if sorted(share) != sorted(user_names(args.share_with)):
        out.append(f"MEDCOMPRESS_SHARE_WITH is {','.join(share) or 'not set'}, "
                   f"not {args.share_with or 'empty'}")  # fmt: skip
    if args.gpus and (there := gpus()) < args.gpus:
        out.append(f"{there} GPU(s), {args.gpus} needed: set the accelerator")
    return out


def main(argv: list[str] | None = None) -> int:
    from medcompress.inputs import input_root

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="+", help="user/name, from the dataset's address")
    parser.add_argument("--user", required=True, help="the account this notebook belongs to")
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument("--share-with", default="", help="as MEDCOMPRESS_SHARE_WITH must be")
    parser.add_argument("--no-login", action="store_true", help="this notebook saves no dataset")
    args = parser.parse_args(argv)
    bad = [d for d in args.datasets if d.count("/") != 1]
    if bad:
        parser.error(f"give user/name, not {', '.join(bad)}")
    found = problems(args, input_root(), gpu_count, login)
    for line in found:
        print(f"STOP: {line}")
    if found:
        print("nothing ran; fix the above and rerun the cell")
        return 3
    print(f"SESSION OK: {len(args.datasets)} datasets attached, account {args.user}, "
          f"{args.gpus} GPU(s) needed and there")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
