"""Generated LaTeX tables and number macros (synthetic results)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from medcompress.evaluation.aggregate import load_results, summarise_over_seeds
from medcompress.evaluation.report import (
    GENERATED_HEADER,
    MISSING,
    ablation_table,
    fmt_mean_sd,
    macro_name,
    main_table,
    numbers_tex,
    primary_table,
)
from medcompress.evaluation.statistics import aggregate_results
from medcompress.utils.io import append_results


def _tree(root: Path) -> None:
    for seed, value in enumerate([0.70, 0.72, 0.74]):
        append_results(
            [
                {
                    "experiment": "E7",
                    "budget": "B2",
                    "seed": seed,
                    "metric": "op_small_finding_recall",
                    "value": value,
                }
            ],
            root / "E7" / "B2" / f"seed{seed}" / "metrics.csv",
        )
    append_results(
        [
            {
                "experiment": "E7_vs_best",
                "budget": "B2",
                "seed": 0,
                "metric": "diff:small_finding_recall",
                "value": 0.05,
                "ci_low": 0.01,
                "ci_high": 0.09,
            },
            {
                "experiment": "E7_vs_best",
                "budget": "B2",
                "seed": 0,
                "metric": "p_holm:small_finding_recall",
                "value": 0.012,
            },
        ],
        root / "comparisons" / "E7_vs_best" / "B2" / "comparison.csv",
    )


def test_empty_results_give_placeholder_tables() -> None:
    empty = pd.DataFrame(
        columns=["experiment", "budget", "metric", "mean", "sd", "ci_low", "ci_high"]
    )
    text = main_table(empty)
    assert text.startswith(GENERATED_HEADER) and MISSING in text and "\\toprule" in text


def test_tables_contain_generated_numbers(tmp_path: Path) -> None:
    _tree(tmp_path / "results")
    summary = summarise_over_seeds(load_results(tmp_path / "results"))
    assert "0.720 $\\pm$ 0.020" in main_table(summary)
    primary = primary_table(summary)
    assert "0.050 [0.010, 0.090]" in primary and "0.012" in primary
    macros = numbers_tex(summary)
    assert "\\newcommand{\\resESevenBTwoOpSmallFindingRecall}{0.720}" in macros
    assert "\\newcommand{\\resESevenVsBestBTwoDiffSmallFindingRecallLow}{0.010}" in macros


def test_arms_identical_to_e7_show_e7_only_without_runs_of_their_own(tmp_path: Path) -> None:
    _tree(tmp_path / "results")
    summary = summarise_over_seeds(load_results(tmp_path / "results"))
    lines = ablation_table(summary).splitlines()
    reused = next(line for line in lines if line.startswith("A4:n128"))
    assert "(= E7)" in reused and "0.720 $\\pm$ 0.020" in reused
    assert "(= E7)" not in next(line for line in lines if line.startswith("A4:n64"))
    append_results(
        [{"experiment": "A4:n128", "budget": "B2", "seed": 0,
          "metric": "op_small_finding_recall", "value": 0.5}],
        tmp_path / "results" / "A4" / "n128" / "B2" / "seed0" / "metrics.csv",
    )  # fmt: skip
    summary = summarise_over_seeds(load_results(tmp_path / "results"))
    own = next(r for r in ablation_table(summary).splitlines() if r.startswith("A4:n128"))
    assert "(= E7)" not in own and "0.500" in own


def test_the_ablation_table_marks_a_flagged_arm_with_the_dagger(tmp_path: Path) -> None:
    from medcompress.evaluation.report import BENCHMARK_FLAG

    _tree(tmp_path / "results")
    summary = summarise_over_seeds(load_results(tmp_path / "results"))
    assert BENCHMARK_FLAG not in ablation_table(summary)  # nothing flagged, no dagger
    lines = ablation_table(summary, {("A4:n64", "B2"), ("A4:n128", "B2")}).splitlines()
    assert next(r for r in lines if r.startswith("A4:n64")).startswith(f"A4:n64{BENCHMARK_FLAG}")
    reused = next(r for r in lines if r.startswith("A4:n128"))
    assert BENCHMARK_FLAG not in reused  # E7's numbers shown: E7's own flag, not the arm's


def test_the_heads_and_channels_ablation_is_labelled_a_near_repeat_of_e7(tmp_path: Path) -> None:
    from medcompress.evaluation.report import BENCHMARK_FLAG, NEAR_REPEATS_OF_E7

    _tree(tmp_path / "results")
    summary = summarise_over_seeds(load_results(tmp_path / "results"))
    assert "nearly repeats E7" not in ablation_table(summary)  # no run of its own yet
    append_results(
        [{"experiment": "A6:heads_channels", "budget": "B2", "seed": 0,
          "metric": "op_small_finding_recall", "value": 0.5}],
        tmp_path / "results" / "A6" / "heads_channels" / "B2" / "seed0" / "metrics.csv",
    )  # fmt: skip
    summary = summarise_over_seeds(load_results(tmp_path / "results"))
    lines = ablation_table(summary, {("A6:heads_channels", "B2")}).splitlines()
    row = next(r for r in lines if r.startswith("A6:heads"))
    assert row.startswith(f"A6:heads\\_channels{BENCHMARK_FLAG} (nearly repeats E7)")
    assert NEAR_REPEATS_OF_E7 == {"A6:heads_channels": "(nearly repeats E7)"}
    assert "nearly repeats" not in next(r for r in lines if r.startswith("A6:layers"))


def test_fmt_and_macro_names() -> None:
    assert fmt_mean_sd({"mean": 0.5, "sd": float("nan")}) == "0.500"
    assert fmt_mean_sd(None) == MISSING
    assert (
        macro_name("E5:taylor", "B2", "op_small_finding_recall")
        == "resEFiveTaylorBTwoOpSmallFindingRecall"
    )


def _test_split_copy(root: Path) -> None:
    """Move the E7 rows to ``metrics_test.csv`` and put different validation rows in their place."""
    for seed in range(3):
        run = root / "E7" / "B2" / f"seed{seed}"
        (run / "metrics.csv").rename(run / "metrics_test.csv")
        append_results(
            [
                {
                    "experiment": "E7",
                    "budget": "B2",
                    "seed": seed,
                    "metric": "op_small_finding_recall",
                    "value": 0.111,
                }
            ],
            run / "metrics.csv",
        )


def test_aggregate_results_end_to_end(tmp_path: Path) -> None:
    _tree(tmp_path / "results")
    _test_split_copy(tmp_path / "results")
    written = aggregate_results(
        tmp_path / "results",
        tmp_path / "summary",
        tables_dir=tmp_path / "tables",
        figures_dir=tmp_path / "figures",
        verdicts_path=tmp_path / "VERDICTS.md",
    )
    names = {p.name for p in written}
    assert {"by_arm.csv", "main.tex", "primary.tex", "ablations.tex", "numbers.tex"} <= names
    main = (tmp_path / "tables" / "main.tex").read_text()
    # the paper reads the test split only; the validation rows never reach it
    assert "0.720" in main and "0.111" not in main
    assert "0.111" not in (tmp_path / "tables" / "numbers.tex").read_text()
    by_arm = pd.read_csv(tmp_path / "summary" / "by_arm.csv", keep_default_na=False)
    e7 = by_arm[(by_arm["experiment"] == "E7") & (by_arm["metric"] == "op_small_finding_recall")]
    assert sorted(zip(e7["split"], e7["mean"].round(3), strict=True)) == [
        ("test", 0.72),
        ("val", 0.111),
    ]
    assert (tmp_path / "figures" / "budget_curves.pdf").read_bytes().startswith(b"%PDF")
    assert "## H3: pending" in (tmp_path / "VERDICTS.md").read_text()


def test_the_sensitivity_analyses_get_their_own_macros_and_stay_out_of_the_tables(
    tmp_path: Path,
) -> None:
    from medcompress.evaluation.aggregate import classify_path

    root = tmp_path / "results"
    _tree(root)
    _test_split_copy(root)
    for seed in range(3):  # the unfiltered test (D02 amendment 6): its own run file
        append_results(
            [{"experiment": "E7", "budget": "B2", "seed": seed,
              "metric": "op_small_finding_recall", "value": 0.555}],
            root / "E7" / "B2" / f"seed{seed}" / "metrics_test_unfiltered.csv",
        )  # fmt: skip
    for folder, value in (("comparisons_unfiltered", 0.333), ("comparisons_strict", 0.444)):
        append_results(
            [{"experiment": "E7_vs_best", "budget": "B2", "seed": 0,
              "metric": "diff:small_finding_recall", "value": value}],
            root / folder / "E7_vs_best" / "B2" / "comparison.csv",
        )  # fmt: skip
    found = classify_path(root / "E7" / "B2" / "seed0" / "metrics_test_unfiltered.csv", root)
    assert found is not None and found.split == "test_unfiltered" and found.seed == 0
    found = classify_path(root / "comparisons_unfiltered" / "E7_vs_best" / "B2" / "comparison.csv",
                          root)  # fmt: skip
    assert found is not None and found.kind == "comparison" and found.split == "test_unfiltered"
    aggregate_results(
        root, tmp_path / "summary", tables_dir=tmp_path / "tables",
        figures_dir=tmp_path / "figures", verdicts_path=tmp_path / "VERDICTS.md",
    )  # fmt: skip
    numbers = (tmp_path / "tables" / "numbers.tex").read_text()
    assert "\\newcommand{\\resESevenBTwoOpSmallFindingRecall}{0.720}" in numbers  # primary
    assert "\\newcommand{\\resTestUnfilteredESevenBTwoOpSmallFindingRecall}{0.555}" in numbers
    assert (
        "\\newcommand{\\resTestUnfilteredESevenVsBestBTwoDiffSmallFindingRecall}{0.333}" in numbers
    )
    assert "\\newcommand{\\resStrictTestESevenVsBestBTwoDiffSmallFindingRecall}{0.444}" in numbers
    for table in ("main.tex", "primary.tex"):  # the primary tables read the primary rows only
        text = (tmp_path / "tables" / table).read_text()
        assert "0.555" not in text and "0.333" not in text and "0.444" not in text
    assert "0.050" in (tmp_path / "tables" / "primary.tex").read_text()


def test_after_the_futility_stop_the_paper_reads_seed_0_and_the_seeds_have_their_own_table(
    tmp_path: Path,
) -> None:
    """Item 1 of the amendment of 2026-12-13, applied on 2026-12-17: one reference row (seed 0)
    beside the seed-0 arms; the 3-seed rows only in ``appendix_seeds.tex``."""
    from medcompress.evaluation.report import BENCHMARK_FLAG

    results = tmp_path / "results"

    def row(experiment: str, metric: str, value: float, seed: int = 0, **ci: float) -> dict:
        return {"experiment": experiment, "budget": "", "seed": seed, "metric": metric,
                "value": value, **ci}  # fmt: skip

    for seed, value in enumerate([0.70, 0.81, 0.83]):
        append_results(
            [row("E2", "op_small_finding_recall", value, seed)],
            results / "E2" / "nobudget" / f"seed{seed}" / "metrics_test.csv",
        )
    for seed, peak in ((0, 1.02), (1, 1.04)):  # only seed 1's benchmark is above target x 1.03
        append_results(
            [row("E7", m, v, seed) | {"budget": "B2"}
             for m, v in (("budget_target", 1.0), ("peak_memory_bytes", peak))],
            results / "E7" / "B2" / f"seed{seed}" / "efficiency.csv",
        )  # fmt: skip
    stop = results / "seed_plan" / "comparator_B2.json"
    stop.parent.mkdir()

    def written(stopped: bool) -> dict[str, str]:
        stop.write_text(f'{{"futility_stop": {str(stopped).lower()}}}')
        out = tmp_path / f"out{stopped}"
        aggregate_results(results, out / "summary", tables_dir=out / "tables",
                          figures_dir=out / "figures", verdicts_path=out / "V.md")  # fmt: skip
        return {p.name: p.read_text(encoding="utf-8") for p in out.rglob("*.*")
                if p.suffix in (".tex", ".csv")}  # fmt: skip

    before, after = written(False), written(True)
    assert "0.780 $\\pm$" in before["main.tex"]  # the confirmatory plan: 3-seed means
    assert "ref & E2 & 1 (expl.) & -- & -- & 0.700 & --" in after["main.tex"]
    assert "{0.700}" in after["numbers.tex"] and "0.780" not in after["numbers.tex"]
    assert f"E7{BENCHMARK_FLAG}" in before["main.tex"]
    assert BENCHMARK_FLAG not in after["main.tex"]  # seed 1's dagger is not seed 0's
    assert f"E7 @B2{BENCHMARK_FLAG}" in after["appendix_seeds.tex"]  # 3 seeds hold seed 1's
    assert after["all_rows.csv"] == before["all_rows.csv"]  # the summary files keep every seed
    assert after["by_arm.csv"] == before["by_arm.csv"]
    assert "E2 & -- & -- & -- & --" in after["appendix_seeds.tex"]  # until stage 09 wrote them
    name = "E2_vs_own_seeds"
    append_results([row(name, "three_seed:ece", 0.21, ci_low=0.11, ci_high=0.31),
                    row(name, "seed_mean:ece", 0.22), row(name, "seed_sd:ece", 0.04)],
                   results / "comparisons" / name / "nobudget" / "comparison.csv")  # fmt: skip
    table = written(True)["appendix_seeds.tex"]
    assert "E2 & ece & 0.210 & [0.110, 0.310] & 0.220 $\\pm$ 0.040" in table
    assert "E7 @B2$^\\dagger$ & -- & -- & -- & --" in table and "E5:magnitude @B2 & --" in table


def test_the_external_seed_rows_never_reach_what_the_paper_reads(tmp_path: Path) -> None:
    """PolypGen's rows of E2 seeds 1 and 2 (amendment of 2026-12-13, item 1; 2026-12-24): the
    summary files keep every seed, each seed's row labelled in ``all_rows.csv`` and their mean
    marked with its number of seeds in ``by_arm.csv``; the tables, ``numbers.tex``, the verdicts
    and the seed table are the same files as with seed 0 alone, for 2 seeds and for 3."""
    results = tmp_path / "results"
    stop = results / "seed_plan" / "comparator_B2.json"
    stop.parent.mkdir(parents=True)
    stop.write_text('{"futility_stop": true}')

    def add(seed: int, value: float) -> None:
        for file, shift in (("metrics_external.csv", 0.0), ("metrics_test.csv", 0.1)):
            append_results(
                [{"experiment": "E2", "budget": "", "seed": seed, "metric": metric,
                  "value": value + shift, "ci_low": value + shift - 0.05,
                  "ci_high": value + shift + 0.05}
                 for metric in ("op_small_finding_recall", "lesion_mask_effect")],
                results / "E2" / "nobudget" / f"seed{seed}" / file,
            )  # fmt: skip

    def written(name: str) -> dict[str, str]:
        out = tmp_path / name
        aggregate_results(results, out / "summary", tables_dir=out / "tables",
                          figures_dir=out / "figures", verdicts_path=out / "V.md")  # fmt: skip
        return {p.name: p.read_text(encoding="utf-8") for p in out.rglob("*.*")
                if p.suffix in (".tex", ".csv", ".md")}  # fmt: skip

    add(0, 0.600)
    alone = written("one")
    macro = "\\newcommand{\\resExternalTestETwoOpSmallFindingRecall}{0.600}"
    assert macro in alone["numbers.tex"]
    for seed, value, n in ((1, 0.700, 2), (2, 0.830, 3)):
        add(seed, value)
        now = written(f"seeds{n}")
        # compute_table counts every run's GPU time; everything else the paper reads is seed 0's
        same = [f for f in alone if not f.endswith(".csv") and f != "appendix_compute.tex"]
        assert {"main.tex", "primary.tex", "numbers.tex", "V.md", "appendix_seeds.tex"} <= set(same)
        assert [f for f in same if now[f] != alone[f]] == []
        assert "E2 & -- & -- & -- & --" in now["appendix_seeds.tex"]  # until stage 09 has 3 seeds
        rows = pd.read_csv(tmp_path / f"seeds{n}" / "summary" / "all_rows.csv")
        mine = rows[(rows["split"] == "external_test") & (rows["metric"] == "lesion_mask_effect")]
        assert sorted(mine["seed"]) == list(range(n))
        assert float(mine.loc[mine["seed"] == 0, "value"].iloc[0]) == 0.600
        arms = pd.read_csv(tmp_path / f"seeds{n}" / "summary" / "by_arm.csv")
        arms = arms[arms["split"] == "external_test"]
        assert set(arms["n_seeds"]) == {n} and set(arms["tier"]) == {f"{n} seeds"}
