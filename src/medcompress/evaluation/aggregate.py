"""Reading, validating and summarising the committed results tree.

Layout (``results/README.md``)::

    results/<ID>[/<variant>]/<budget|nobudget>/seed<k>/metrics.csv | metrics_test.csv
                                                     | efficiency.csv
    results/comparisons/<name>/<budget|nobudget>/comparison.csv
    results/selection/<round>/<candidate>/metrics.csv          (student selection, D05)
    results/data/summary.csv                                    (aggregate data statistics)
    results/smoke/<card>.csv                                    (smoke tests)
    results/summary/                                            (written by aggregation)

Every CSV uses the long schema ``medcompress.utils.io.RESULTS_COLUMNS``. This
module never estimates numbers: it only reads committed CSVs and summarises them.

The split a row was scored on is not a CSV column; it follows from the file name
(``metrics.csv`` = validation, ``metrics_test.csv`` = test, see :data:`SPLIT_OF_RUN_FILE`)
and is added as a ``split`` column when the rows are loaded, so the summary never averages
validation and test numbers of the same metric together.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from medcompress.registry import BUDGET_IDS, REGISTRY
from medcompress.seed_plan import CHOICE_FILE
from medcompress.utils.io import RESULTS_COLUMNS, parse_float, write_frame

RUN_FILES: tuple[str, ...] = (
    "metrics.csv",
    "metrics_test.csv",
    "metrics_test_unfiltered.csv",
    "metrics_external.csv",
    "efficiency.csv",
    "efficiency_final.csv",
)
SPLIT_OF_RUN_FILE: dict[str, str] = {
    "metrics.csv": "val",
    "metrics_test.csv": "test",
    "metrics_test_unfiltered.csv": "test_unfiltered",  # D02 amendment 6, sensitivity analysis
    "metrics_external.csv": "external_test",  # PolypGen, the external co-primary test
    "efficiency.csv": "",
    "efficiency_final.csv": "",  # the final timing (RC-T1), metric names prefixed "final:"
}
"""Split of the rows in each run file; ``""`` = not tied to a split (footprints, training)."""
COMPARISON_DIRS: dict[str, str] = {
    "comparisons": "",
    "comparisons_strict": "strict_test",  # D02 amendment 3
    "comparisons_unfiltered": "test_unfiltered",  # D02 amendment 6
    "comparisons_external": "external_test",  # RC-X2 part B (2026-12-13)
    "comparisons_external_noC4": "external_test_noC4",  # its sensitivity analysis
}
"""The comparison folders and the split their rows belong to (``""``: the primary test)."""
SENSITIVITY_SPLITS: frozenset[str] = frozenset(
    {"strict_test", "test_unfiltered", "external_test_noC4"}
)
"""Rows of the sensitivity analyses: in the summary and ``numbers.tex`` (their macro names say
so), never in the primary tables, figures or verdicts."""
EXTERNAL_SPLIT = "external_test"
"""PolypGen, the external co-primary test (RC-X2 part B): in the summary and ``numbers.tex``
(``resExternalTest...``); its verdicts are written per test beside the internal ones and
combined (``verdicts.combine_tests``); never in the internal tables or figures."""
SUMMARY_KEYS: tuple[str, ...] = ("experiment", "budget", "split", "metric")
SPECIAL_DIRS: tuple[str, ...] = (
    *COMPARISON_DIRS, "selection", "data", "smoke", "summary",
)  # fmt: skip
SELECTION_ROUNDS: tuple[str, ...] = ("R0", "R1", "R2", "R3")
_SEED_DIR = re.compile(r"^seed(\d+)$")


@dataclass(frozen=True)
class ResultFile:
    """One results CSV and what its path says about its rows."""

    path: Path
    kind: str  # "run" | "comparison" | "selection" | "data" | "smoke"
    experiment: str | None = None
    budget: str | None = None
    seed: int | None = None
    split: str = ""
    relative: str = ""
    """The path relative to the results folder (``smoke/RC-M1.csv``), the same on every machine."""


def split_experiment(experiment: str) -> tuple[str, str | None]:
    """Split ``"E5:taylor"`` into ``("E5", "taylor")`` and ``"E7"`` into ``("E7", None)``."""
    base, _, variant = experiment.partition(":")
    return base, (variant or None)


DATA_LISTS: tuple[str, ...] = ("nonfinite_drop.csv", "nonfinite_drop_external.csv")
"""Lists under ``results/data`` that are not metric rows: the test images dropped by the second
amendment of 2026-11-13 (``data/nonfinite.py``)."""


SUPERSEDED_DIR = "superseded"
"""Runs kept for the record but replaced under a later rule (2026-11-16: RC-G2 session 1, made
while the units inside the protected layers were removable); never read as current rows."""
RERUN_DIR = ("exploratory", "rerun")
"""A seed-0 rerun's own files (amendment of 2026-12-13: H2's arm rerun with its model saved;
``scripts/h2_rerun_check.py``): kept for the record beside the committed run, never read as
its rows or as another run."""


def classify_path(path: Path, root: Path) -> ResultFile | None:
    """Return what a CSV path under ``root`` encodes, or None if it is not a results file."""
    rel = path.relative_to(root)
    parts = rel.parts
    if not parts or parts[0] in ("summary", SUPERSEDED_DIR) or path.suffix != ".csv":
        return None
    if parts[:2] == RERUN_DIR:
        return None
    if parts[0] in COMPARISON_DIRS:  # strict: D02 amendment 3; unfiltered: amendment 6
        budget = parts[2] if len(parts) == 4 else None
        return ResultFile(
            path,
            kind="comparison",
            relative=rel.as_posix(),
            budget=None if budget == "nobudget" else budget,
            split=COMPARISON_DIRS[parts[0]],
        )
    if parts[0] == "selection":
        return ResultFile(path, relative=rel.as_posix(), kind="selection", split="val")
    if parts[0] == "data" and path.name in DATA_LISTS:
        return None  # a committed list, not metric rows
    if parts[0] in ("data", "smoke"):
        return ResultFile(path, relative=rel.as_posix(), kind=parts[0])
    if path.name not in RUN_FILES:
        return None
    # <ID>[/<variant>]/<budget|nobudget>/seed<k>/<file>
    split = SPLIT_OF_RUN_FILE[path.name]
    match = _SEED_DIR.match(parts[-2]) if len(parts) >= 4 else None
    if match is None:
        return ResultFile(path, relative=rel.as_posix(), kind="run", split=split)
    budget_dir = parts[-3]
    id_parts = parts[:-3]
    experiment = ":".join(id_parts)
    return ResultFile(
        path,
        "run",
        relative=rel.as_posix(),
        experiment=experiment,
        budget="" if budget_dir == "nobudget" else budget_dir,
        seed=int(match.group(1)),
        split=split,
    )


def iter_result_files(root: Path) -> list[ResultFile]:
    """Return every results CSV under ``root`` (summary outputs excluded), sorted by path.

    Sorted by the path's parts as strings, case-sensitive, so the order is the same on every
    platform (Windows paths otherwise compare case-insensitively: ``data`` would sort among the
    upper-case arm folders and reorder ``all_rows.csv``)."""
    root = Path(root)
    if not root.is_dir():
        return []
    paths = sorted(root.rglob("*.csv"), key=lambda p: p.relative_to(root).parts)
    files = (classify_path(p, root) for p in paths)
    return [f for f in files if f is not None]


def _known_experiment(experiment: str, kind: str) -> bool:
    base, variant = split_experiment(experiment)
    if kind == "selection":
        return base in SELECTION_ROUNDS and variant is not None
    if kind == "comparison":
        return "_vs_" in experiment  # e.g. "E5:taylor_vs_E2", "best_pruning_vs_E3:w8"
    if kind in ("data", "smoke"):
        return True
    spec = REGISTRY.get(base)
    if spec is None:
        return False
    return variant is None if not spec.variants else variant in spec.variants


def read_result_file(result: ResultFile) -> tuple[pd.DataFrame, list[str]]:
    """Read one CSV and return (rows, problems). Rows get ``source`` and ``split`` columns."""
    problems: list[str] = []
    name = str(result.path)
    try:
        # every cell as text, numbers through Python's correctly rounded float(): the pandas C
        # parser is not exact in every version (54602.917348027004 read as ...27010 in 3.0.5)
        frame = pd.read_csv(result.path, dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001 - report any parse failure as a problem
        return _empty(), [f"{name}: unreadable ({exc})"]
    if tuple(frame.columns) != RESULTS_COLUMNS:
        problems.append(f"{name}: columns {tuple(frame.columns)} != {RESULTS_COLUMNS}")
        return _empty(), problems
    frame["budget"] = frame["budget"].fillna("")
    for column in ("value", "ci_low", "ci_high"):
        frame[column] = frame[column].map(parse_float).astype(float)
    for i, row in frame.iterrows():
        where = f"{name} row {i + 2}"
        if not _known_experiment(str(row["experiment"]), result.kind):
            problems.append(f"{where}: unknown experiment {row['experiment']!r}")
        if row["budget"] not in ("", *BUDGET_IDS):
            problems.append(f"{where}: unknown budget {row['budget']!r}")
        if not str(row["seed"]).isdigit():
            problems.append(f"{where}: seed must be a non-negative integer")
        if not isinstance(row["metric"], str) or not row["metric"]:
            problems.append(f"{where}: empty metric")
        if math.isnan(row["value"]):
            problems.append(f"{where}: value is not a number")
        low, high = row["ci_low"], row["ci_high"]
        if math.isnan(low) != math.isnan(high):
            problems.append(f"{where}: give both CI bounds or neither")
        elif not math.isnan(low) and not low <= row["value"] <= high:
            problems.append(f"{where}: value outside its CI")
        if result.kind == "run" and result.experiment is not None:
            if row["experiment"] != result.experiment:
                problems.append(
                    f"{where}: experiment {row['experiment']!r} != path {result.experiment!r}"
                )
            if row["budget"] != result.budget:
                problems.append(f"{where}: budget {row['budget']!r} != path {result.budget!r}")
            if str(row["seed"]) != str(result.seed):
                problems.append(f"{where}: seed {row['seed']} != path seed{result.seed}")
    if result.kind == "run" and result.experiment is None:
        problems.append(f"{name}: path does not follow <ID>[/<variant>]/<budget>/seed<k>/<file>")
    frame["source"] = result.relative or str(result.path)
    frame["split"] = result.split
    return frame, problems


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=[*RESULTS_COLUMNS, "source", "split"])


def validate_results_tree(root: Path) -> list[str]:
    """Return every schema or layout problem under ``root`` (empty list = valid)."""
    problems: list[str] = []
    for result in iter_result_files(root):
        problems.extend(read_result_file(result)[1])
    return problems


def load_results(root: Path) -> pd.DataFrame:
    """Return all rows under ``root``; raises ``ValueError`` listing problems if invalid."""
    frames: list[pd.DataFrame] = []
    problems: list[str] = []
    for result in iter_result_files(root):
        frame, found = read_result_file(result)
        frames.append(frame)
        problems.extend(found)
    if problems:
        raise ValueError("Invalid results:\n" + "\n".join(problems))
    if not frames:
        return _empty()
    data = pd.concat(frames, ignore_index=True)
    data["seed"] = data["seed"].astype(int)
    return data


def summarise_over_seeds(rows: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (experiment, budget, split, metric) with n_seeds, mean, sd, min, max.

    SD is the sample SD (ddof=1) and NaN for a single seed; ``ci_low`` / ``ci_high``
    are carried over only when there is a single seed (multi-seed CIs come from the
    comparison step, as pre-registered). Rows without a ``split`` column count as ``""``.
    """
    keys = list(SUMMARY_KEYS)
    columns = [*keys, "n_seeds", "mean", "sd", "min", "max"]
    if rows.empty:
        return pd.DataFrame(columns=[*columns, "ci_low", "ci_high", "tier"])
    rows = rows.assign(split=rows["split"].fillna("") if "split" in rows else "")
    grouped = rows.groupby(keys, sort=True)
    summary = grouped["value"].agg(
        n_seeds="count", mean="mean", sd=lambda v: v.std(ddof=1), min="min", max="max"
    )
    summary = summary.reset_index()
    single = grouped.agg(ci_low=("ci_low", "first"), ci_high=("ci_high", "first")).reset_index()
    summary = summary.merge(single, on=keys)
    multi = summary["n_seeds"] > 1
    summary.loc[multi, ["ci_low", "ci_high"]] = math.nan
    summary["tier"] = [
        seed_tier(e, n) for e, n in zip(summary["experiment"], summary["n_seeds"], strict=True)
    ]
    return summary


H4_COMPARISON = "accuracy_vs_clinical"
SEED0_SUFFIX = "_seed0"
EXPLORATORY_SUFFIXES: tuple[str, ...] = (SEED0_SUFFIX, "_3seed", "_vs_own_seeds")
"""Exploratory comparison rows: seed 0 only, and after the futility stop the 3-seed rows and
the seed spreads (amendment of 2026-12-13)."""


def seed_tier(experiment: str, n_seeds: int) -> str:
    """The label of a summary row by the seed plan of 2026-11-08: a comparison is
    ``confirmatory`` (3-seed sides), ``exploratory`` (``*_seed0`` rows and H4) or
    ``descriptive`` (the flips against E0); a run row of a registry arm says how many seeds it
    has (``3 seeds``, ``1 seed``: outside the main tier a single seed is exploratory, inside it
    the run is still incomplete); other rows are blank."""
    if "_vs_" in experiment:
        if experiment.endswith("_vs_E0"):
            return "descriptive"  # the flip analysis (secondary)
        if experiment.endswith(EXPLORATORY_SUFFIXES) or experiment == H4_COMPARISON:
            return "exploratory"
        if experiment == "E7_vs_A1":
            return "secondary"  # pre-specified, no verdict (2026-11-08)
        arm = experiment.rsplit("_vs_", 1)[0].split(":")[0]
        if experiment.endswith("_vs_E2") and arm not in ("E5", "E6", "E7"):
            return "secondary"  # a 3-seed arm outside H1 (E3 w8, in the tier for H2)
        return "confirmatory"
    base, _ = split_experiment(experiment)
    if base not in REGISTRY:
        return ""  # data summaries, selection rounds, smoke tests: no seeds to speak of
    return "1 seed" if int(n_seeds) == 1 else f"{int(n_seeds)} seeds"


def write_summary(rows: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write ``all_rows.csv`` and ``by_arm.csv`` to ``out_dir`` and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "all_rows.csv", out_dir / "by_arm.csv"]
    write_frame(rows, paths[0])  # one float format for every pandas version (utils/io.py)
    write_frame(summarise_over_seeds(rows), paths[1])
    return paths


def paper_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows the paper reports: the test split plus rows not tied to a split.

    Validation rows (``split == "val"``) serve Gate 2, the choice of the best of E5/E6 and the
    student checks; they never reach the paper tables, figures or verdicts.
    """
    if frame.empty or "split" not in frame:
        return frame
    return frame[frame["split"].fillna("") != "val"]


def futility_stopped(results_root: Path) -> bool:
    """Whether the committed comparator choice records the futility stop (``seed_plan``)."""
    path = Path(results_root) / CHOICE_FILE
    if not path.is_file():
        return False
    return bool(json.loads(path.read_text(encoding="utf-8")).get("futility_stop"))


def seed0_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows without seeds 1 and 2 of the registry's arms: what the paper's tables, figures
    and ``numbers.tex`` read after the futility stop (amendment of 2026-12-13, item 1). Every
    compression arm starts from E2 seed 0 and is compared with it, so a 3-seed E2 beside them
    would be another reference; the 3-seed rows have their own table (``report.seeds_table``).
    Comparison rows, data summaries and smoke tests are kept as they are."""
    if frame.empty:
        return frame
    arms = frame["experiment"].astype(str).str.partition(":")[0].isin(set(REGISTRY))
    return frame[~arms | (frame["seed"].astype(int) == 0)]


def primary_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows (or summary rows) without those of the sensitivity analyses
    (:data:`SENSITIVITY_SPLITS`) and of the external test: what the internal tables, figures
    and verdicts read."""
    if frame.empty or "split" not in frame:
        return frame
    return frame[~frame["split"].fillna("").isin({*SENSITIVITY_SPLITS, EXTERNAL_SPLIT})]


def external_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows (or summary rows) of the external test, PolypGen: its per-test verdicts."""
    if frame.empty or "split" not in frame:
        return frame.iloc[0:0]
    return frame[frame["split"].fillna("") == EXTERNAL_SPLIT]


def metric_names(rows: pd.DataFrame) -> list[str]:
    """Return the sorted metric names present in the rows."""
    return sorted(set(rows["metric"])) if not rows.empty else []


def experiments_present(rows: pd.DataFrame) -> Iterable[str]:
    """Return the sorted experiment labels present in the rows."""
    return sorted(set(rows["experiment"])) if not rows.empty else []
