#!/usr/bin/env python
"""Check who can read the project's private Kaggle datasets. Reads only: nothing is shared,
changed or downloaded.

    python scripts/check_sharing.py --with stamir e1-seed0-adapter e7-b1-seed0
    python scripts/check_sharing.py alexbd79/e3-seed0-handoff      # can this account read it?

For a dataset of the logged-in account (a bare name, or its own ``user/name``): ``SHARED`` if it is
private and shared with every ``--with`` user, else ``GAP`` with the users to add on the
dataset's Sharing tab. For another account's dataset: ``READABLE`` or ``GAP`` (this account
cannot see it, so its owner has to share it). Exit 0 with no gap, 1 with a gap, 2 when the login
or a reading failed. Credentials as ``save_dataset.py``: Kaggle Secrets or the environment, never
printed.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def check(api, me: str, ref: str, users: list[str], workdir: Path) -> str:  # noqa: ANN001
    """The result line of one dataset."""
    from medcompress.utils.kaggle_dataset import dataset_exists, sharing_of

    owner, _, name = ref.rpartition("/")
    owner = (owner or me).lower()
    ref = f"{owner}/{name}"
    if owner != me.lower():
        if dataset_exists(api, ref):
            return f"READABLE {ref}: this account ({me}) can read it"
        return f"GAP {ref}: this account ({me}) cannot see it; its owner shares it by hand"
    private, listed = sharing_of(api, ref, workdir / name)
    if private is False:
        return f"GAP {ref}: IT IS PUBLIC; make it private on Kaggle now"
    missing = [u for u in users if u != owner and u not in listed]
    if missing:
        return f"GAP {ref}: not shared with {', '.join(missing)}; add them on its Sharing tab"
    return f"SHARED {ref}: private, shared with {', '.join(sorted(listed)) or 'no one'}"


def main(argv: list[str] | None = None) -> int:
    from medcompress.utils.kaggle_dataset import (
        DatasetError,
        api_user,
        check_login,
        kaggle_api,
        load_credentials,
        user_names,
    )

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="+", help="name (this account's) or user/name")
    parser.add_argument("--with", dest="users", default="", help="user names, comma-separated")
    args = parser.parse_args(argv)
    try:
        given = load_credentials()
        api = kaggle_api()
        me = api_user(api, given)
        check_login(api)
    except DatasetError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 2
    lines = []
    with tempfile.TemporaryDirectory(prefix="check_sharing_") as folder:
        for ref in args.datasets:
            try:
                lines.append(check(api, me, ref, user_names(args.users), Path(folder)))
            except Exception as exc:  # one dataset's failure does not hide the others
                lines.append(f"ERROR {ref}: {type(exc).__name__}: {exc}")
            print(lines[-1])
    gaps = sum(line.startswith("GAP") for line in lines)
    errors = sum(line.startswith("ERROR") for line in lines)
    print(f"{len(lines)} datasets checked: {gaps} gaps, {errors} not read")
    return 2 if errors else int(bool(gaps))


if __name__ == "__main__":
    sys.exit(main())
