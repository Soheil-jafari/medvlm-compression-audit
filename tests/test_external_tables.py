"""The paper's PolypGen tables (synthetic rows; the committed tree by name only)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from medcompress.evaluation import external_tables as et
from medcompress.evaluation.aggregate import (
    load_results,
    paper_rows,
    primary_rows,
    seed0_rows,
    summarise_over_seeds,
)
from medcompress.evaluation.report import BENCHMARK_FLAG, MAIN_METRICS, MISSING, main_table
from medcompress.external_models import EXTERNAL_MODELS
from medcompress.utils.io import append_results

REPO = Path(__file__).resolve().parents[1]


def _cells(table: str) -> dict[tuple[str, str], list[str]]:
    """``(arm, budget column)`` -> the cells after them, without the dagger."""
    lines = [line[:-3].split(" & ") for line in table.splitlines() if line.endswith(" \\\\")]
    return {(c[1].replace(BENCHMARK_FLAG, "").replace("\\_", "_"), c[0]): c[2:]
            for c in lines[1:]}  # fmt: skip


def _write(root: Path, file: str, shift: float) -> dict[tuple[str, str, int], list[float]]:
    """Every external model's four metrics in ``file``, a different value per run and metric."""
    out = {}
    for i, model in enumerate(EXTERNAL_MODELS):
        run = model.run
        label = f"{run.exp}:{run.variant}" if run.variant else run.exp
        values = [round(0.1 + 0.02 * i + 0.003 * k + shift, 3) for k in range(len(MAIN_METRICS))]
        append_results(
            [{"experiment": label, "budget": run.budget or "", "seed": run.seed, "metric": m,
              "value": v, "ci_low": v - 0.01, "ci_high": v + 0.01}
             for m, v in zip(MAIN_METRICS, values, strict=True)],
            run.context.run_dir(root) / file,
        )  # fmt: skip
        out[(label, run.budget or "", run.seed)] = values
    return out


def test_t6_shows_every_scored_arm_at_seed_0_beside_the_main_table(tmp_path: Path) -> None:
    """Decision of 2026-12-25: the main table's columns and formats, read from the external rows
    at seed 0; no futility file is here, so seeds 1 and 2 are left out by the table itself."""
    values = _write(tmp_path / "results", "metrics_external.csv", 0.0)
    rows = paper_rows(load_results(tmp_path / "results"))
    assert set(rows.loc[rows["experiment"] == "E2", "seed"]) == {0, 1, 2}
    cells = _cells(et.external_table(rows, {("E7", "B1")}))
    kinds = {"E2": "ref", "E3": "meas."}
    wanted = {
        (arm, budget or kinds.get(arm.partition(":")[0], "none")): v
        for (arm, budget, seed), v in values.items()
        if seed == 0
    }
    assert len(wanted) == 22 and set(cells) == set(wanted)
    for arm, v in wanted.items():
        assert cells[arm] == ["1 (expl.)", *(f"{x:.3f}" for x in v)], arm
    text = et.external_table(rows, {("E7", "B1")})
    assert text.count(BENCHMARK_FLAG) == 1 and f"B1 & E7{BENCHMARK_FLAG} &" in text
    # the same numbers as internal rows: the main table prints the same cells, in its order
    _write(tmp_path / "internal", "metrics_test.csv", 0.0)
    internal = seed0_rows(paper_rows(load_results(tmp_path / "internal")))
    main = _cells(main_table(primary_rows(summarise_over_seeds(internal))))
    shared = [a for a in cells if a in main]
    assert ("E2", "ref") in shared and ("E8", "B2") in shared and len(shared) == 14
    assert {a: main[a] for a in shared} == {a: cells[a] for a in shared}
    assert shared == [a for a in main if a in cells]
    assert et.external_table(rows).splitlines()[4] == main_table(
        summarise_over_seeds(internal)).splitlines()[4]  # fmt: skip


def test_t6_has_a_value_for_every_scored_arm_of_the_committed_results() -> None:
    """On the committed files, by name only: a failure lists arms and metrics, never a value."""
    rows = paper_rows(load_results(REPO / "results"))
    cells = _cells(et.external_table(rows))
    assert len(cells) == len(et.scored_arms()) == 22
    empty = [(arm, metric) for arm, found in cells.items()
             for metric, cell in zip(("seeds", *MAIN_METRICS), found, strict=True)
             if cell == MISSING]  # fmt: skip
    assert empty == []


def test_the_groups_table_names_what_a_group_without_a_label_cannot_give() -> None:
    rows = pd.DataFrame(
        [{"experiment": "DATA", "budget": "", "seed": 0, "split": "", "value": 0.0 if zero else 7.0,
          "metric": f"polypgen_external:{name}" + (f":{group}" if group else "")}
         for group, _ in et.GROUPS if group != "C5"
         for name, _ in et.COUNTS
         for zero in [(group, name) in {("C3", "negatives"), ("C6", "small_positives"),
                                        ("C6", "reliance_subset_positives")}]]
    )  # fmt: skip
    lines = {line.split(" & ")[0]: line for line in et.groups_table(rows).splitlines()}
    assert lines["All"] == "All & 7 & 7 & 7 & 7 & 7 & 7 & 7 & none \\\\"
    assert lines["C3"].endswith("& balanced accuracy \\\\")
    assert lines["C6"].endswith("& small-finding recall, lesion-mask effect \\\\")
    assert lines["C5"] == "C5" + " & --" * 8 + " \\\\"  # no counts: nothing is claimed
    assert "Centre unknown" in lines and "Without C4" in lines
    assert et.groups_table(rows[:0]).count(MISSING) == 8 * len(et.GROUPS)


@pytest.mark.parametrize("negatives_unknown", [False, True])
def test_the_table_without_c4_reads_the_comparison_step_and_says_not_estimable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, negatives_unknown: bool
) -> None:
    """The comparison step's own files on synthetic outcomes, for a set without C4 that has
    negatives and for one that has none (reading (b) of the amendment of 2026-12-18)."""
    from test_polypgen_external import _external_tree

    from medcompress.evaluation import compare_stage as cs

    config = _external_tree(tmp_path, negatives_unknown=negatives_unknown)
    results = Path(config["paths"]["results_root"])
    empty = summarise_over_seeds(paper_rows(load_results(results)))
    assert " & ".join([MISSING] * 5) in et.no_c4_table(empty, results)  # not run yet
    monkeypatch.setattr(cs, "require_external_arms", lambda output_root: [])
    cs.run_comparisons(config, n_resamples=60, external=True)
    cs.run_comparisons(config, n_resamples=60, external_no_c4=True)
    summary = summarise_over_seeds(paper_rows(load_results(results)))
    lines = [line[:-3].split(" & ") for line in et.no_c4_table(summary, results).splitlines()
             if line.endswith(" \\\\")][1:]  # fmt: skip
    gaps = [c for c in lines if c[2] == "drop gap"]
    small = [c for c in lines if "small-finding" in c[2]]
    assert gaps and small and any("lesion-mask" in c[2] for c in lines)
    assert MISSING not in {cell for c in lines for cell in c}
    assert all(c[3][0] in "-0123456789" for c in lines)  # overall: every value is there
    assert {c[4] == et.NOT_ESTIMABLE for c in gaps} == {negatives_unknown}
    assert all(c[4] != et.NOT_ESTIMABLE for c in small)  # recall needs positives only


def test_an_interval_that_is_not_estimable_keeps_its_value(tmp_path: Path) -> None:
    folder = tmp_path / "comparisons_external_noC4" / "E7_vs_best_seed0" / "B2"
    row = {"experiment": "E7_vs_best_seed0", "budget": "B2", "seed": 0,
           "metric": "diff:small_finding_recall"}  # fmt: skip
    append_results([{**row, "value": 0.123}], folder / "comparison.csv")
    (folder / "comparison_intervals.json").write_text(
        json.dumps({"intervals": [{**row, "interval": "not estimable: 200 of 10000 draws"}]})
    )
    summary = summarise_over_seeds(load_results(tmp_path))
    table = et.no_c4_table(summary, tmp_path)
    assert "E7 vs best\\_seed0 & B2 & $\\Delta$ small-finding recall & -- & " \
           "0.123 [not estimable] \\\\" in table  # fmt: skip
