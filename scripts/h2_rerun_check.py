#!/usr/bin/env python
"""The reproduction check of a seed-0 rerun (amendment of 2026-12-13, item 2; CPU, no model).

H2's arm on the external test (E5 activation at B3, seed 0) runs again because its model was
never saved. The rerun writes its results into the clone at the committed paths; this step,
the last of the rerun's card:

1. recomputes the rerun's validation probe rows from its own ``outcomes.npz`` (the
   evaluation's code, the check X1b used, here on validation) and compares them with the
   **committed** ``metrics.csv`` as git ``HEAD`` holds it, never with the file the rerun just
   wrote. It prints the number of rows compared and the largest difference (validation numbers)
   and whether the committed ``removal.json`` (the pruned structure) is byte-identical;
2. moves every file the rerun changed or added under ``results/<exp>/`` to
   ``results/exploratory/rerun/<label>/`` (same paths below ``results/``) and puts the committed
   files back, so the committed internal rows never change. The rule of item 2: identical rows
   (largest difference at most 1e-9, as X1b), the rerun's model is the seed-0 model; otherwise
   the committed rows stay and the rerun's model is used for the external test only;
3. writes ``results/exploratory/rerun/<label>/check.json``.

Exit 0 either way (a difference is a result to report, not a failure); exit 5 if the rerun's
outcomes or the committed file are missing.

Example (the card runs it):
    python scripts/h2_rerun_check.py --exp E5 --variant activation --budget B3 --seed 0
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcompress.cli import INPUT_CHECK_EXIT_CODE, build_parser, resolve_config  # noqa: E402
from medcompress.config import ConfigError, RunContext  # noqa: E402

RERUN_DIR = Path("results") / "exploratory" / "rerun"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True).stdout  # fmt: skip


def committed_copy(repo: Path, rel: Path, target: Path) -> list[str]:
    """Write the files of ``rel`` as ``HEAD`` holds them under ``target`` (same paths)."""
    names = _git(repo, "ls-tree", "-r", "--name-only", "HEAD", "--", rel.as_posix()).split()
    for name in names:
        blob = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{name}"],
                              capture_output=True, check=True).stdout  # fmt: skip
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(blob)
    return names


def move_rerun_files(repo: Path, experiment_dir: Path, label: str) -> list[str]:
    """Move the files the rerun changed or added under ``experiment_dir`` to the rerun's folder
    and restore the committed ones; returns the moved paths (relative to the repository)."""
    listed = _git(repo, "status", "--porcelain", "--untracked-files=all", "--",
                  experiment_dir.as_posix()).splitlines()  # fmt: skip
    moved, tracked = [], []
    for line in listed:
        rel = line[3:].strip().strip('"')
        source = repo / rel
        if source.is_file():
            target = repo / RERUN_DIR / label / Path(rel).relative_to("results")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            moved.append(rel)
        if line[:2] == "??":
            source.unlink(missing_ok=True)
        else:
            tracked.append(rel)
    if tracked:
        _git(repo, "checkout", "HEAD", "--", *tracked)
    return moved


def main(argv: list[str] | None = None) -> int:
    from medcompress.config import repo_root
    from medcompress.evaluation.runner import OUTCOMES_TOLERANCE, check_saved_outcomes

    parser = build_parser(__doc__.splitlines()[0])
    args = parser.parse_args(argv)
    if args.exp is None or args.budget is None:
        parser.error("--exp and --budget are required")
    run = RunContext(args.exp, seed=args.seed, budget=args.budget, variant=args.variant)
    config = resolve_config(args)
    repo = repo_root()
    rel = run.run_dir(Path("results"))
    label = f"{args.exp}_{args.variant or 'none'}_{args.budget}_seed{args.seed}"
    snapshot = Path(config["paths"]["output_root"]) / "rerun_check" / label
    shutil.rmtree(snapshot, ignore_errors=True)
    moved: list[str] = []
    try:
        names = committed_copy(repo, rel, snapshot)
        if f"{rel.as_posix()}/metrics.csv" not in names:
            print(f"STOP: no committed {rel.as_posix()}/metrics.csv in HEAD", file=sys.stderr)
            return INPUT_CHECK_EXIT_CODE
        written = repo / rel / "removal.json"
        committed_removal = snapshot / rel / "removal.json"
        same_structure = (written.is_file() and committed_removal.is_file()
                          and written.read_bytes() == committed_removal.read_bytes())  # fmt: skip
        try:
            found = check_saved_outcomes(config, run, "val", committed_root=snapshot / "results",
                                         tolerance=math.inf)  # fmt: skip
        except ConfigError as exc:
            print(f"STOP: {run.experiment_tag} seed {run.seed}: {exc}", file=sys.stderr)
            return INPUT_CHECK_EXIT_CODE
    finally:  # whatever happens, the committed files are put back (amendment, item 4)
        moved = move_rerun_files(repo, Path("results") / args.exp, label)
        print(f"moved {len(moved)} rerun files to {RERUN_DIR / label}; committed files restored")
    identical = found.largest_difference <= OUTCOMES_TOLERANCE
    record = {
        "run": f"{run.experiment_tag} seed {run.seed}",
        "split": "val",
        "rows_compared": found.compared,
        "largest_difference": found.largest_difference,
        "recomputed_rows_not_committed": found.not_committed,
        "identical": identical,
        "tolerance": OUTCOMES_TOLERANCE,
        "removal_json_identical": same_structure,
        "rule": "identical: the rerun's model is the seed-0 model; otherwise the committed "
        "internal rows stay and the rerun's model is used for the external test only "
        "(amendment of 2026-12-13, item 2)",
        "moved_to": (RERUN_DIR / label).as_posix(),
        "moved": moved,
    }
    out = repo / RERUN_DIR / label / "check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{run.experiment_tag} seed {run.seed}, {found.line()}")
    print(f"removal.json {'identical' if same_structure else 'DIFFERS (or missing)'}")
    same = "IDENTICAL: the rerun's model is the seed-0 model"
    other = "DIFFERENT: the committed rows stay; the rerun's model is for the external test only"
    print(same if identical else other)
    return 0


if __name__ == "__main__":
    sys.exit(main())
