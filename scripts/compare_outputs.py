#!/usr/bin/env python
"""Names, shapes and hashes of generated files, never their contents (2026-12-17).

The paper's tables, ``numbers.tex`` and the summary files can hold test-split numbers, which are
not read before the analysis. This is the way to look at such a file after regenerating it: for
every file it prints the name, the number of lines (for a CSV: the rows and the column names) and
the first 12 characters of the SHA-256, and with ``--against`` whether the content is the same as
in a commit. No cell, macro name or macro value is printed. Line endings are ignored, so a Windows
checkout compares equal to the committed file.

Examples:
    python scripts/compare_outputs.py                       # paper/tables, results/summary, ...
    python scripts/compare_outputs.py --against HEAD
    python scripts/compare_outputs.py paper/tables/main.tex --against 47004db
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT: tuple[str, ...] = ("paper/tables", "results/summary", "docs/results/VERDICTS.md")
SUFFIXES = frozenset({".tex", ".csv", ".json", ".md"})


def normalised(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def shape(name: str, data: bytes) -> str:
    """``12 lines``, or a CSV's row count and column names."""
    lines = normalised(data).decode("utf-8", errors="replace").splitlines()
    if not name.endswith(".csv"):
        return f"{len(lines)} lines"
    rows = list(csv.reader(lines))
    columns = ", ".join(rows[0]) if rows else ""
    return f"{max(len(rows) - 1, 0)} rows; columns: {columns}"


def committed(repo: Path, revision: str, name: str) -> bytes | None:
    """The file's content in ``revision``, or None if it is not there."""
    done = subprocess.run(
        ["git", "show", f"{revision}:{name}"], cwd=repo, capture_output=True, check=False
    )
    return done.stdout if done.returncode == 0 else None


def listed(repo: Path, paths: list[str]) -> list[str]:
    """The files under ``paths`` (relative to ``repo``), sorted."""
    names: set[str] = set()
    for text in paths:
        path = repo / text
        files = path.rglob("*") if path.is_dir() else [path]
        names |= {f.relative_to(repo).as_posix() for f in files
                  if f.is_file() and f.suffix in SUFFIXES}  # fmt: skip
    return sorted(names)


def describe(repo: Path, name: str, against: str | None) -> str:
    data = (repo / name).read_bytes()
    digest = hashlib.sha256(normalised(data)).hexdigest()
    line = f"{name}: {digest[:12]}; {shape(name, data)}"
    if against is None:
        return line
    old = committed(repo, against, name)
    if old is None:
        return f"new      {line}"
    same = hashlib.sha256(normalised(old)).hexdigest() == digest
    return f"{'same    ' if same else 'DIFFERS '} {line}"


def main(argv: list[str] | None = None, repo: Path = REPO) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", default=list(DEFAULT))
    parser.add_argument("--against", metavar="REVISION", help="compare with this commit")
    args = parser.parse_args(argv)
    if args.against is not None:
        known = subprocess.run(["git", "rev-parse", "-q", "--verify", f"{args.against}^{{commit}}"],
                               cwd=repo, capture_output=True, check=False)  # fmt: skip
        if known.returncode != 0:
            print(f"unknown commit: {args.against}", file=sys.stderr)
            return 2
    names = listed(repo, args.paths)
    if not names:
        print("no file found", file=sys.stderr)
        return 2
    for name in names:
        print(describe(repo, name, args.against))
    return 0


if __name__ == "__main__":
    sys.exit(main())
