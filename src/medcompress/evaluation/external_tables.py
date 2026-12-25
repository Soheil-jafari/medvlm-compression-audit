"""The paper's PolypGen tables: T6 beside the internal main table, and the registered groups.

T6 (``external.tex``) has the columns, the formats and the dagger of the internal main table, so
the two tests read side by side: :data:`~medcompress.evaluation.report.MAIN_METRICS` of every
model scored at seed 0 (``external_models``), read from the ``external_test`` rows (decision of
2026-12-25). Seeds 1 and 2 are never in it; the 3-seed table is their place.

Two appendix tables take the groups the pre-registration names (amendment of 2026-12-18): the
frozen set's counts per centre, without C4 and of unknown centre, with the measures a group
cannot give (``appendix_polypgen_groups.tex``, from ``results/data/polypgen_external.csv``), and
the registered comparisons on PolypGen with and without C4 (``appendix_polypgen_no_c4.tex``,
from the comparison rows; ``--`` until they exist). Two more show the four metrics per centre,
exploratory and not pre-registered (note of 2026-12-25): seed 0
(``appendix_polypgen_centres.tex``) and seeds 1 and 2 apart
(``appendix_polypgen_centres_seeds.tex``), from ``results/exploratory/polypgen_centres/``.
Nothing is computed here beyond reading the committed rows.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Collection, Mapping
from pathlib import Path

import pandas as pd

from medcompress.evaluation.aggregate import (
    COMPARISON_DIRS,
    EXTERNAL_SPLIT,
    external_rows,
    summarise_over_seeds,
)
from medcompress.evaluation.polypgen_centres import (
    CENTRE_GROUPS,
    CENTRES_DIR,
    GROUPS_FILE,
    RECALL,
    VALUES_FILE,
)
from medcompress.evaluation.report import (
    BALANCED_ACCURACY,
    GENERATED_HEADER,
    MAIN_COLUMNS,
    MAIN_METRICS,
    MASK_EFFECT,
    MISSING,
    SMALL_RECALL_ROWS,
    arm_labels,
    fmt_ci,
    fmt_value,
    latex_escape,
    lookup_summary,
    main_cells,
    main_label,
    tabular,
)
from medcompress.registry import BUDGET_IDS

NO_C4_SPLIT = "external_test_noC4"
NOT_ESTIMABLE = "not estimable"
COUNT_PREFIX = "polypgen_external:"
COUNTS: tuple[tuple[str, str], ...] = (
    ("images", "Images"),
    ("positives", "Positives"),
    ("negatives", "Negatives"),
    ("small_positives", "Small positives"),
    ("clusters", "Clusters"),
    ("reliance_subset_images", "Subset images"),
    ("reliance_subset_positives", "Subset positives"),
)
"""The committed counts of the frozen set and their column names."""
GROUPS: tuple[tuple[str, str], ...] = (
    ("", "All"),
    ("without_C4", "Without C4"),
    *((f"C{i}", f"C{i}") for i in range(1, 7)),
    ("unknown", "Centre unknown"),
)
"""The registered groups: ``without_C4`` leaves out C4 and the images of unknown centre."""
COMPARISON_METRICS: tuple[tuple[str, str], ...] = (
    ("diff:drop_gap", "drop gap"),
    (f"diff:{SMALL_RECALL_ROWS}", "$\\Delta$ small-finding recall"),
    (f"diff:{MASK_EFFECT}", "$\\Delta$ lesion-mask effect"),
)
"""The rows H1 to H3 are read from, with their names in the table."""


def scored_arms() -> list[tuple[str, str]]:
    """``(arm, budget)`` of every model scored on PolypGen at seed 0, the arms without a budget
    first, then by budget, the variants in the registry's order, as in the main table."""
    from medcompress.external_models import EXTERNAL_MODELS

    runs = [m.run for m in EXTERNAL_MODELS if m.run.seed == 0]
    order = ["", *BUDGET_IDS]
    arms = [(f"{r.exp}:{r.variant}" if r.variant else r.exp, r.budget or "") for r in runs]

    def key(arm: tuple[str, str]) -> tuple[int, int, str, int]:
        exp = arm[0].partition(":")[0]
        number = int("".join(c for c in exp if c.isdigit()))
        return order.index(arm[1]), number, exp, arm_labels(exp).index(arm[0])

    return sorted(arms, key=key)


def external_table(rows: pd.DataFrame, flagged: Collection[tuple[str, str]] = ()) -> str:
    """T6: the main table's columns on PolypGen, one row per model scored at seed 0. ``rows``:
    result rows with their ``split``; only seed 0 of ``external_test`` is read, whatever the
    futility rule says. ``flagged``: as in ``report.main_table``."""
    mine = external_rows(rows)
    if not mine.empty:
        mine = mine[mine["seed"].astype(int) == 0]
    look = lookup_summary(summarise_over_seeds(mine))
    kinds = {"E2": "ref", "E3": "meas."}  # the main table's labels
    return tabular(
        MAIN_COLUMNS,
        [[budget or kinds.get(arm.partition(":")[0], "none"), main_label(arm, budget, flagged),
          *main_cells(look, arm, budget)] for arm, budget in scored_arms()],
    )  # fmt: skip


def groups_table(rows: pd.DataFrame) -> str:
    """The frozen set's committed counts per registered group, and which of the four measures of
    T6 the group cannot give because it lacks a label (reading (b) of the amendment of
    2026-12-18). Counts only: no model's result is in it."""
    counts: Mapping[str, float] = {}
    if not rows.empty:
        mine = rows[rows["metric"].astype(str).str.startswith(COUNT_PREFIX)]
        counts = dict(zip(mine["metric"], mine["value"], strict=True))
    table = []
    for group, label in GROUPS:
        found = {
            name: counts.get(f"{COUNT_PREFIX}{name}" + (f":{group}" if group else ""))
            for name, _ in COUNTS
        }
        lacking = [
            measure
            for measure, needed in (
                ("balanced accuracy", ("positives", "negatives")),
                ("small-finding recall", ("small_positives",)),
                ("lesion-mask effect", ("reliance_subset_positives",)),
            )
            if any(found[n] == 0 for n in needed)
        ]
        known = all(v is not None for v in found.values())
        table.append([label, *(fmt_value(found[n], 0) for n, _ in COUNTS),
                      (", ".join(lacking) or "none") if known else MISSING])  # fmt: skip
    return tabular(["Group", *(label for _, label in COUNTS), "Not estimable"], table)


def _absent(results_root: Path) -> dict[tuple[str, str], str]:
    """``(split, metric)`` -> reason, of the measures ``choices.json`` lists as not estimable:
    the comparison step writes no row for them."""
    out = {}
    for folder, split in COMPARISON_DIRS.items():
        path = Path(results_root) / folder / "choices.json"
        if split in (EXTERNAL_SPLIT, NO_C4_SPLIT) and path.is_file():
            listed = json.loads(path.read_text(encoding="utf-8")).get("not_estimable") or {}
            out.update({(split, metric): reason for metric, reason in listed.items()})
    return out


def no_c4_table(summary: pd.DataFrame, results_root: Path) -> str:
    """The registered comparisons on PolypGen, overall and without C4, side by side: the ``diff:``
    rows H1 to H3 are read from. A value or an interval that is not estimable says so; ``--``
    until the comparison step has run."""
    from medcompress.evaluation.verdicts import load_not_estimable

    splits = (EXTERNAL_SPLIT, NO_C4_SPLIT)
    looks = {
        s: lookup_summary(summary[summary["split"] == s] if "split" in summary else summary[:0])
        for s in splits
    }
    absent = _absent(results_root)
    no_interval = {
        (r["split"], r["experiment"], r["budget"], r["metric"])
        for r in load_not_estimable(results_root).to_dict("records")
    }

    def cell(split: str, name: str, budget: str, metric: str) -> str:
        row = looks[split].get((name, budget, metric))
        if row is None:
            return NOT_ESTIMABLE if (split, metric) in absent else MISSING
        interval = fmt_ci(row)
        if (split, name, budget, metric) in no_interval:
            interval = f"[{NOT_ESTIMABLE}]"
        return f"{fmt_value(row['mean'])} {interval}"

    rows = []
    for metric, label in COMPARISON_METRICS:
        names = sorted({(e, b) for s in splits for e, b, m in looks[s] if m == metric})
        rows += [[latex_escape(name.replace("_vs_", " vs ")), budget or "none", label,
                  *(cell(s, name, budget, metric) for s in splits)]
                 for name, budget in names]  # fmt: skip
    return tabular(["Comparison", "Budget", "Measure", "PolypGen [95\\% CI]",
                    "Without C4 [95\\% CI]"], rows or [[MISSING] * 5])  # fmt: skip


METRIC_WORDS: dict[str, str] = dict(
    zip(MAIN_METRICS, ("accuracy", "balanced accuracy", "small-finding recall",
                       "lesion-mask effect"), strict=True)
)  # fmt: skip


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _centre_cell(found: Mapping[str, Mapping[str, str]], metric: str) -> str:
    """``value [interval]``; the recall, named, where the balanced accuracy has no value."""
    row, word = found.get(metric), ""
    if row is None:
        return MISSING
    if not row["value"]:
        if metric != BALANCED_ACCURACY or RECALL not in found:
            return NOT_ESTIMABLE
        row, word = found[RECALL], "recall "
    numbers = {k: float(row[k]) for k in ("value", "ci_low", "ci_high") if row[k]}
    interval = fmt_ci(numbers)
    if row["status"].startswith(NOT_ESTIMABLE):
        interval = f"[{NOT_ESTIMABLE}]"
    return f"{word}{fmt_value(numbers['value'])} {interval}"


def _group_heading(counts: Mapping[str, str], absent: Mapping[str, str]) -> str:
    """The group's name and counts, and which measures it cannot give, with the reason."""
    name = dict(GROUPS)["unknown" if counts["group"] == "unknown" else counts["group"]]
    text = (f"\\textbf{{{name}}}: {counts['images']} images ({counts['positives']} positive, "
            f"{counts['negatives']} negative), {counts['small_positives']} small positives; "
            f"subset: {counts['subset_images_frozen']} images, {counts['audited_positives']} "
            "positives")  # fmt: skip
    for metric, why in absent.items():
        text += f". Not estimable: {METRIC_WORDS[metric]} ({why})"
        if metric == BALANCED_ACCURACY and counts["positives"] != "0":
            text += ", so its column gives the recall at the same threshold"
    return text


def centres_table(
    results_root: Path,
    seeds: Collection[int],
    name: str,
    flagged_runs: Collection[tuple[str, str, int]] = (),
) -> str:
    """The four metrics per centre with their intervals, one block of rows per group under the
    group's counts, for the runs of ``seeds`` (exploratory; note of 2026-12-25). A ``longtable``
    whose caption is the macro ``\\<name>caption`` of the section that inputs it. One row of
    ``--`` until RC-X2S's comparison session has run. ``flagged_runs``: ``(arm, budget, seed)``
    with the benchmark dagger."""
    from medcompress.external_models import EXTERNAL_MODELS

    root = Path(results_root) / CENTRES_DIR
    look: dict[tuple[str, str, int, str], dict[str, dict[str, str]]] = {}
    for row in _read(root / VALUES_FILE):
        key = (row["experiment"], row["budget"], int(row["seed"]), row["group"])
        look.setdefault(key, {})[row["metric"]] = row
    counts = {row["group"]: row for row in _read(root / GROUPS_FILE)}
    scored = {m.run.context.run_dir("") for m in EXTERNAL_MODELS}
    runs = [(arm, budget, seed) for arm, budget in scored_arms() for seed in sorted(seeds)
            if _run_dir(arm, budget, seed) in scored]  # fmt: skip
    columns = ["Budget", "Arm" if set(seeds) == {0} else "Arm, seed", *MAIN_COLUMNS[3:]]
    head = [" & ".join(columns) + " \\\\", "\\midrule"]
    lines = [GENERATED_HEADER, f"\\begin{{longtable}}{{{'l' * len(columns)}}}",
             f"\\caption{{\\{name}caption}}\\label{{tab:app-{name}}}\\\\",
             "\\toprule", *head, "\\endfirsthead", "\\toprule", *head, "\\endhead",
             "\\bottomrule", "\\endfoot"]  # fmt: skip
    if not look:
        lines.append(" & ".join([MISSING] * len(columns)) + " \\\\")
    for i, group in enumerate(CENTRE_GROUPS if look else ()):
        blocks = [look.get((*run, group), {}) for run in runs]
        first = {m: blocks[0][m] for m in MAIN_METRICS if m in blocks[0]}
        absent = {m: r["status"].partition(": ")[2] for m, r in first.items() if not r["value"]}
        heading = _group_heading(counts[group], absent)
        lines += ["\\midrule"] * bool(i)
        lines.append(f"\\multicolumn{{{len(columns)}}}{{p{{0.95\\linewidth}}}}{{{heading}}} \\\\*")
        for (arm, budget, seed), found in zip(runs, blocks, strict=True):
            mark = {(arm, budget)} if (arm, budget, seed) in flagged_runs else ()
            label = main_label(arm, budget, mark) + ("" if set(seeds) == {0} else f", {seed}")
            lines.append(" & ".join([budget or "none", label,
                                     *(_centre_cell(found, m) for m in MAIN_METRICS)])
                         + " \\\\")  # fmt: skip
    return "\n".join([*lines, "\\end{longtable}", ""])


def _run_dir(arm: str, budget: str, seed: int) -> Path:
    from medcompress.config import RunContext

    experiment, _, variant = arm.partition(":")
    run = RunContext(experiment, seed=seed, budget=budget or None, variant=variant or None)
    return run.run_dir("")


def write_external_tables(
    rows: pd.DataFrame,
    summary: pd.DataFrame,
    results_root: Path,
    tables_dir: Path,
    flagged: Collection[tuple[str, str]] = (),
    flagged_runs: Collection[tuple[str, str, int]] = (),
) -> list[Path]:
    """Write T6 and the appendix tables of PolypGen to ``tables_dir``; return the paths."""
    tables = {
        "external.tex": external_table(rows, flagged),
        "appendix_polypgen_groups.tex": groups_table(rows),
        "appendix_polypgen_no_c4.tex": no_c4_table(summary, results_root),
        "appendix_polypgen_centres.tex": centres_table(
            results_root, {0}, "polypgencentres", flagged_runs
        ),
        "appendix_polypgen_centres_seeds.tex": centres_table(
            results_root, {1, 2}, "polypgencentresseeds", flagged_runs
        ),
    }
    written = []
    for name, text in tables.items():
        path = Path(tables_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written
