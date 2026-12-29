"""The paper (``paper/tmlr/``) and the first draft (``paper/old/``) against the committed results.

The paper: most of its numbers are macros that its build scripts write; the few counts and weights
typed in the text must equal the committed files.

The first draft takes every result from generated files, never by hand
(``docs/FINAL_GOAL.md`` section 4):
* results-bearing sections contain no decimal numbers or percentages (other than the
  95% CI level) outside comments; numbers come from ``paper/tables/numbers.tex``;
* every ``\\input{tables/...}`` and ``\\includegraphics{figures/...}`` target exists;
* the committed tables and verdicts match what the aggregation step produces now.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest
import yaml

from medcompress.evaluation.statistics import aggregate_results

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "paper"
TMLR = PAPER / "tmlr"
OLD = PAPER / "old"  # its tables and figures stay in paper/, where the code writes them
RESULT_SECTIONS = ("00_abstract.tex", "05_results.tex", "06_discussion.tex", "07_conclusion.tex")
NUMBER = re.compile(r"(?<![\w\\])\d+\.\d+|\d+(\.\d+)?\s*\\%")
ALLOWED = ("95\\%",)


def _strip_comments(text: str) -> str:
    return "\n".join(re.split(r"(?<!\\)%", line)[0] for line in text.splitlines())


@pytest.mark.parametrize("name", RESULT_SECTIONS)
def test_no_hand_typed_numbers(name: str) -> None:
    text = _strip_comments((OLD / "sections" / name).read_text(encoding="utf-8"))
    for allowed in ALLOWED:
        text = text.replace(allowed, "")
    text = re.sub(r"\[[^\]]*\]", "", text)  # layout options such as width=0.48\linewidth
    found = [m.group(0) for m in NUMBER.finditer(text)]
    assert not found, f"{name} has hand-typed numbers {found}; use numbers.tex macros"


def test_inputs_and_figures_exist() -> None:
    for tex in [OLD / "main.tex", *sorted((OLD / "sections").glob("*.tex"))]:
        text = _strip_comments(tex.read_text(encoding="utf-8"))
        for target in re.findall(r"\\input\{(tables/[^}]+)\}", text):
            assert (PAPER / f"{target}.tex").is_file() or (PAPER / target).is_file(), target
        for target in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            assert (PAPER / target).is_file(), target


def test_committed_generated_files_are_current(tmp_path: Path) -> None:
    aggregate_results(
        REPO / "results",
        tmp_path / "summary",
        tables_dir=tmp_path / "tables",
        figures_dir=tmp_path / "figures",
        verdicts_path=tmp_path / "VERDICTS.md",
    )
    for fresh in sorted((tmp_path / "tables").glob("*.tex")):
        committed = PAPER / "tables" / fresh.name
        assert (
            committed.read_text() == fresh.read_text()
        ), f"{committed} is stale: run python scripts/08_aggregate_results.py"
    assert (REPO / "docs" / "results" / "VERDICTS.md").read_text() == (
        tmp_path / "VERDICTS.md"
    ).read_text()
    for name in ("all_rows.csv", "by_arm.csv"):
        assert (REPO / "results" / "summary" / name).read_text() == (
            tmp_path / "summary" / name
        ).read_text()


GENERIC = ("E5/magnitude", "E5/activation", "E5/taylor", "E6")  # the non-random generic arms, B2
PRUNED = (*GENERIC, "E5R", "E7", "E7U")
WORDS = {"four": 4, "seven": 7}


def _typed(section: str, pattern: str) -> tuple[str, ...]:
    """The numbers typed in the paper's text at ``pattern``, which must occur exactly once."""
    text = _strip_comments((TMLR / "sections" / section).read_text(encoding="utf-8"))
    found = re.findall(pattern, " ".join(text.split()))
    assert len(found) == 1, f"{section}: {pattern!r} occurs {len(found)} times; update this test"
    return found[0]


def _found(arm: str, test: str, recall: str, total: str) -> tuple[int, int]:
    """``(polyps found, polyps)`` of a pruned model at B2, seed 0, from its committed rows."""
    with (REPO / "results" / arm / "B2" / "seed0" / test).open(encoding="utf-8", newline="") as f:
        value = {row["metric"]: row["value"] for row in csv.DictReader(f)}
    n = float(value[total])
    count = float(value[recall]) * n
    assert count == pytest.approx(round(count), abs=1e-6), (arm, test, recall)
    return round(count), round(n)


def test_typed_internal_counts_equal_the_results() -> None:
    small = {
        arm: _found(arm, "metrics_test.csv", "op_small_finding_recall", "n_stratum:0")
        for arm in PRUNED
    }
    tie = _typed("04_results.tex", r"the two tied exactly, at (\d+) of (\d+)\.")
    assert small["E7"] == small["E5/magnitude"] == tuple(map(int, tie))
    many, of, found, total = _typed(
        "04_results.tex",
        r"(\w+) of the (\w+) pruned models, ours and magnitude among them, "
        r"all scored (\d+) of (\d+)",
    )
    assert WORDS[of] == len(PRUNED)
    assert list(small.values()).count((int(found), int(total))) == WORDS[many.lower()]
    assert (int(found), int(total)) == small["E7"]


def test_typed_validation_counts_equal_the_results() -> None:
    small = _typed("03_design.tex", r"all found (\d+) of (\d+) small validation polyps")
    for arm in ("E7", *GENERIC):
        counts = _found(arm, "metrics.csv", "op_small_finding_recall", "n_stratum:0")
        assert counts == tuple(map(int, small)), arm
    total, magnitude, ours = map(
        int,
        _typed(
            "03_design.tex",
            r"all (\d+) polyps with a mask, went to magnitude pruning by (\d+) to (\d+)",
        ),
    )
    recall = ("metrics.csv", "op_mask_positive_recall", "n_mask_positives")
    assert _found("E5/magnitude", *recall) == (magnitude, total)
    assert _found("E7", *recall) == (ours, total)


def test_typed_finding_weights_equal_the_yaml() -> None:
    config = REPO / "configs" / "preregistration" / "finding_weights.yaml"
    findings = yaml.safe_load(config.read_text(encoding="utf-8"))["findings"]
    weights = tuple(f"{row['final_weight']:.1f}" for row in findings)
    pattern = r"weights came out nearly equal \(([\d.]+), ([\d.]+) and ([\d.]+)\)"
    assert _typed("04_results.tex", pattern) == weights
