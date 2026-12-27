"""Hypothesis verdicts (H1-H4) from comparison rows, written to ``docs/results/VERDICTS.md``.

The decision rules below are the agent's proposal for the pre-registration
(``docs/preregistration.md`` section 6); they change only by a logged decision.
Every verdict is "supported", "not supported", "inconclusive", "pending" (no
evidence rows yet), "not estimable: <reason>" (a value the verdict needs is not estimable, by the
rule for undefined bootstrap draws; research lead, 2026-12-20) or "exploratory" (rows from
seed-0-only arms: reported, no confirmatory claim; seed plan of 2026-11-08,
``medcompress.seed_plan``), and lists the rows it used.

"Not estimable" is read from the records beside the comparison rows
(``comparison_intervals.json``): a not-estimable p-value writes no row, and a not-estimable
interval leaves its row without ``ci_low`` and ``ci_high``. "Pending" means waiting for data;
nothing more comes for a value that is not estimable, so it is never "pending". A verdict the
estimable rows already decide by its rule ("not supported" from an interval at or below 0) does not
need the missing value and keeps that verdict.

Evidence rows (written by the comparison step, ``evaluation/compare_stage``):

* H1: ``<arm>_vs_E2`` with ``diff:drop_gap`` = relative drop in small-finding
  recall minus relative drop in accuracy (positive = hidden damage larger), for the 3-seed arms
  of the main tier (E7 and the comparator at B2). After a futility stop there are none: the verdict
  is then exploratory and lists the seed-0 rows of those two arms at B2 (:data:`H1_SEED0_ROWS`;
  pre-registration section 10, note of 2026-12-27), pending while one of the two is absent. The
  ``_seed0`` rows of the other arms and every ``_3seed`` row are never read here.
* H2: ``best_pruning_vs_E3:w8`` with ``diff:small_finding_recall`` at matched
  memory (negative = pruning harms small findings more); ``best_pruning_vs_E3:w8_seed0`` when a
  side has seed 0 only (E3 ``w8`` by the plan): exploratory.
* H3: ``E7_vs_best`` at B2 with ``diff:`` and ``p_holm:`` rows for
  ``small_finding_recall`` and ``lesion_mask_effect``; ``E7_vs_best_seed0`` after a futility
  stop: exploratory.
* H4: ``accuracy_vs_clinical`` with ``tau:small_finding_recall`` (and optionally
  ``tau:ece``): Kendall's tau between rankings, with a bootstrap CI. Exploratory since
  2026-11-08 (seed 0 of every compressed arm): reported, never a confirmatory verdict.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from medcompress.registry import PRIMARY_BUDGET

BLOCKED_COLUMNS: tuple[str, ...] = ("experiment", "budget", "split", "metric", "reason")
"""The not-estimable comparison values (:func:`load_not_estimable`)."""

ALPHA = 0.05
SUPPORTED = "supported"
NOT_SUPPORTED = "not supported"
INCONCLUSIVE = "inconclusive"
PENDING = "pending"
NOT_ESTIMABLE = "not estimable"
"""A verdict that needs a value that is not estimable: ``"not estimable: <reason>"`` (research
lead, 2026-12-20, before RC-C1 has run)."""
PARTLY_SUPPORTED = "partly supported"
"""Supported on one of the two co-primary tests only (2026-11-08)."""
EXPLORATORY = "exploratory"
"""Rows from seed-0-only arms: reported with their intervals, no confirmatory claim."""
SEED0_SUFFIX = "_seed0"
PRUNING_ARMS: tuple[str, ...] = ("E5", "E6", "E7")
H1_SEED0_ROWS: tuple[str, ...] = ("E7_vs_E2_seed0", "E5:magnitude_vs_E2_seed0")
"""The arms of H1's statement at seed 0 (E7 and the comparator, E5 magnitude), at B2: what H1 lists
after the futility stop (note of 2026-12-27, before the analysis freeze)."""


def combine_tests(internal: str, external: str) -> str:
    """The verdict of a hypothesis over the two co-primary tests (D02 amendment 7; decided
    2026-11-08): **supported** only if supported on both the internal filtered test and the
    external test (intersection-union, no alpha split); **partly supported** if supported on
    one; otherwise **not supported** if not supported on both, **pending** if either is
    pending, **not estimable** (naming the test) if either is not estimable (2026-12-20), else
    inconclusive. Exploratory stays exploratory. Reported per test either way."""
    pair = {internal, external}
    if EXPLORATORY in pair:
        return EXPLORATORY
    if internal == SUPPORTED and external == SUPPORTED:
        return SUPPORTED
    if SUPPORTED in pair:
        return PARTLY_SUPPORTED
    if PENDING in pair:
        return PENDING
    for test, verdict in (("internal", internal), ("external", external)):
        if verdict.startswith(NOT_ESTIMABLE):  # nothing more will come (2026-12-20)
            return f"{verdict} ({test} test)"
    if internal == NOT_SUPPORTED and external == NOT_SUPPORTED:
        return NOT_SUPPORTED
    return INCONCLUSIVE


@dataclass(frozen=True)
class Verdict:
    """One hypothesis decision with its evidence."""

    hypothesis: str
    statement: str
    verdict: str
    evidence: tuple[str, ...]
    rule: str


def _rows(
    summary: pd.DataFrame, experiment_suffix: str | None = None, **match: str
) -> pd.DataFrame:
    if summary.empty:
        return summary
    data = summary
    for column, value in match.items():
        data = data[data[column].fillna("") == value]
    if experiment_suffix is not None:
        data = data[data["experiment"].str.endswith(experiment_suffix)]
    return data


def _why(status: str) -> str:
    """A record's status without its leading "not estimable: "."""
    return str(status).removeprefix(NOT_ESTIMABLE).lstrip(": ")


def not_estimable(reason: str) -> str:
    """The verdict label for a needed value that is not estimable."""
    reason = _why(reason)
    return f"{NOT_ESTIMABLE}: {reason}" if reason else NOT_ESTIMABLE


def _blocked(blocked: pd.DataFrame | None, experiment_suffix: str | None = None,
             **match: str) -> pd.DataFrame:  # fmt: skip
    """The not-estimable values a verdict reads (``blocked``: :data:`BLOCKED_COLUMNS`)."""
    if blocked is None or blocked.empty:
        return pd.DataFrame(columns=list(BLOCKED_COLUMNS))
    return _rows(blocked, experiment_suffix, **match)


def load_not_estimable(results_root: Path) -> pd.DataFrame:
    """Every comparison value whose record says "not estimable" (:data:`BLOCKED_COLUMNS`), from
    the ``comparison_intervals.json`` files of the comparison folders
    (``aggregate.COMPARISON_DIRS``, the split as there); the status is the record's ``interval``
    or ``p_value`` entry."""
    import json

    from medcompress.evaluation.aggregate import COMPARISON_DIRS

    out = []
    for folder, split in COMPARISON_DIRS.items():
        for path in sorted((Path(results_root) / folder).rglob("comparison_intervals.json")):
            for record in json.loads(path.read_text(encoding="utf-8"))["intervals"]:
                status = str(record.get("interval", record.get("p_value", "reported")))
                if status.startswith(NOT_ESTIMABLE):
                    out.append({"experiment": str(record["experiment"]),
                                "budget": str(record.get("budget") or ""), "split": split,
                                "metric": str(record["metric"]), "reason": status})  # fmt: skip
    return pd.DataFrame(out, columns=list(BLOCKED_COLUMNS))


def _describe(row: pd.Series) -> str:
    ci = ""
    if not (math.isnan(row["ci_low"]) or math.isnan(row["ci_high"])):
        ci = f" [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
    budget = f" @{row['budget']}" if row["budget"] else ""
    return f"{row['experiment']}{budget} {row['metric']} = {row['mean']:.3f}{ci}"


def _pruning_arms(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:  # H1 is about the pruning arms of the main tier (E3 w8 has 3 seeds for H2)
        return rows
    arm = rows["experiment"].str.rsplit("_vs_", n=1).str[0].str.split(":").str[0]
    return rows[arm.isin(PRUNING_ARMS)]


def _h1_seed0(summary: pd.DataFrame, blocked: pd.DataFrame | None, statement: str,
              rule: str) -> Verdict:  # fmt: skip
    """H1 without a confirmatory row (note of 2026-12-27): exploratory, with the seed-0 rows of
    :data:`H1_SEED0_ROWS`; pending while one is absent (a missing input is never hidden); not
    estimable if one's interval is not estimable. Never a confirmatory verdict."""
    evidence, reasons, absent = [], [], False
    for name in H1_SEED0_ROWS:
        match = {"experiment": name, "budget": PRIMARY_BUDGET, "metric": "diff:drop_gap"}
        row, missing = _rows(summary, **match), _blocked(blocked, **match)
        absent = absent or (row.empty and missing.empty)
        evidence += [_describe(r) for _, r in row.iterrows()]
        reasons += [f"{name}, {_why(r)}" for r in missing["reason"]]
    verdict = PENDING if absent else not_estimable("; ".join(reasons)) if reasons else EXPLORATORY
    return Verdict("H1", statement, verdict, tuple(evidence), rule)


def verdict_h1(summary: pd.DataFrame, blocked: pd.DataFrame | None = None) -> Verdict:
    """H1: hidden damage exceeds headline damage for every compression family."""
    rows = _pruning_arms(_rows(summary, "_vs_E2", metric="diff:drop_gap"))  # the 3-seed tier
    missing = _pruning_arms(_blocked(blocked, "_vs_E2", metric="diff:drop_gap"))
    rule = (
        "supported if every 3-seed arm's CI is above 0; not supported if any CI is below 0; "
        "exploratory after a futility stop (E7 and the comparator at B2, seed 0 only)"
    )
    statement = (
        "Damage to small findings exceeds damage to accuracy, for the pruning arms of the "
        "main tier (E7 and the comparator at B2)."
    )
    if rows.empty and missing.empty:  # no confirmatory row: seed 0 only, or nothing yet
        return _h1_seed0(summary, blocked, statement, rule)
    lows, highs = rows["ci_low"], rows["ci_high"]
    if not missing.empty:  # "supported" needs every arm's interval (2026-12-20)
        decided = (highs < 0).any()  # "not supported" needs no other arm
        verdict = NOT_SUPPORTED if decided else not_estimable(missing.iloc[0]["reason"])
    elif (lows > 0).all():
        verdict = SUPPORTED
    elif (highs < 0).any():
        verdict = NOT_SUPPORTED
    else:
        verdict = INCONCLUSIVE
    return Verdict("H1", statement, verdict, tuple(_describe(r) for _, r in rows.iterrows()), rule)


def verdict_h2(summary: pd.DataFrame, blocked: pd.DataFrame | None = None) -> Verdict:
    """H2: structured pruning harms small findings more than 8-bit quantization."""
    rows = _rows(summary, experiment="best_pruning_vs_E3:w8", metric="diff:small_finding_recall")
    missing = _blocked(blocked, experiment="best_pruning_vs_E3:w8",
                       metric="diff:small_finding_recall")  # fmt: skip
    rule = (
        "supported if the CI of (pruning - W8) is below 0; not supported if above 0; "
        "exploratory if a side has seed 0 only"
    )
    statement = "Structured pruning harms small-finding recall more than 8-bit quantization."
    if not missing.empty:  # its one interval is not estimable (2026-12-20)
        evidence = tuple(_describe(r) for _, r in rows.iterrows())
        return Verdict("H2", statement, not_estimable(missing.iloc[0]["reason"]), evidence, rule)
    if rows.empty:
        seed0 = _rows(summary, experiment="best_pruning_vs_E3:w8" + SEED0_SUFFIX,
                      metric="diff:small_finding_recall")  # fmt: skip
        if not seed0.empty:
            return Verdict("H2", statement, EXPLORATORY, (_describe(seed0.iloc[0]),), rule)
        return Verdict("H2", statement, PENDING, (), rule)
    row = rows.iloc[0]
    if row["ci_high"] < 0:
        verdict = SUPPORTED
    elif row["ci_low"] > 0:
        verdict = NOT_SUPPORTED
    else:
        verdict = INCONCLUSIVE
    return Verdict("H2", statement, verdict, (_describe(row),), rule)


def verdict_h3(summary: pd.DataFrame, blocked: pd.DataFrame | None = None) -> Verdict:
    """H3 (primary): E7 beats the best of E5/E6 at B2 on both primary endpoints."""
    rule = (
        "supported if both differences are > 0 with Holm-adjusted p < 0.05; not supported "
        "if either CI is entirely <= 0; otherwise inconclusive; exploratory after a futility "
        "stop (seed 0 only)"
    )
    statement = (
        "At B2, the clinical criterion gives higher small-finding recall and a larger "
        "lesion-mask effect than the best generic criterion."
    )
    evidence = []
    diffs, ps, reasons = [], [], []
    for metric in ("small_finding_recall", "lesion_mask_effect"):
        diff = _rows(
            summary, experiment="E7_vs_best", budget=PRIMARY_BUDGET, metric=f"diff:{metric}"
        )
        holm = _rows(
            summary, experiment="E7_vs_best", budget=PRIMARY_BUDGET, metric=f"p_holm:{metric}"
        )
        reason = None
        for name in (f"diff:{metric}", f"p:{metric}", f"p_holm:{metric}"):  # the cause first
            missing = _blocked(blocked, experiment="E7_vs_best", budget=PRIMARY_BUDGET,
                               metric=name)  # fmt: skip
            if not missing.empty:
                reason = f"{name}, {_why(missing.iloc[0]['reason'])}"
                break
        if (diff.empty or holm.empty) and reason is None:  # waiting for data
            seed0 = _rows(summary, experiment="E7_vs_best" + SEED0_SUFFIX,
                          budget=PRIMARY_BUDGET)  # fmt: skip
            if not seed0.empty and not evidence:
                described = tuple(_describe(r) for _, r in seed0.iterrows()
                                  if str(r["metric"]).startswith("diff:"))  # fmt: skip
                return Verdict("H3", statement, EXPLORATORY, described, rule)
            return Verdict("H3", statement, PENDING, tuple(evidence), rule)
        if reason is not None:
            reasons.append(reason)
        if not diff.empty:
            diffs.append(diff.iloc[0])
            evidence.append(_describe(diff.iloc[0]))
        if not holm.empty:
            ps.append(float(holm.iloc[0]["mean"]))
            evidence.append(_describe(holm.iloc[0]))
    if reasons:  # a value it needs is not estimable: nothing more will come (2026-12-20)
        decided = any(d["ci_high"] <= 0 for d in diffs)  # "not supported" needs no other value
        verdict = NOT_SUPPORTED if decided else not_estimable("; ".join(reasons))
    elif all(d["mean"] > 0 for d in diffs) and all(p < ALPHA for p in ps):
        verdict = SUPPORTED
    elif any(d["ci_high"] <= 0 for d in diffs):
        verdict = NOT_SUPPORTED
    else:
        verdict = INCONCLUSIVE
    return Verdict("H3", statement, verdict, tuple(evidence), rule)


def verdict_h4(summary: pd.DataFrame) -> Verdict:
    """H4: ranking by accuracy differs from ranking by clinical metrics."""
    rows = _rows(summary, experiment="accuracy_vs_clinical")
    rows = rows[rows["metric"].str.startswith("tau:")] if not rows.empty else rows
    rule = (
        "exploratory since 2026-11-08 (seed 0 of every compressed arm): the taus and their "
        "image-bootstrap CIs are reported, with no confirmatory claim"
    )
    statement = (
        "Ranking compressed arms by accuracy gives a different order than by clinical metrics."
    )
    if rows.empty:
        return Verdict("H4", statement, PENDING, (), rule)
    evidence = tuple(_describe(r) for _, r in rows.iterrows())
    return Verdict("H4", statement, EXPLORATORY, evidence, rule)


def all_verdicts(summary: pd.DataFrame, blocked: pd.DataFrame | None = None) -> list[Verdict]:
    """Return the verdicts for H1-H4. ``blocked``: the not-estimable values of the same test
    (:func:`load_not_estimable`)."""
    return [verdict_h1(summary, blocked), verdict_h2(summary, blocked),
            verdict_h3(summary, blocked), verdict_h4(summary)]  # fmt: skip


def verdicts_markdown(verdicts: list[Verdict], external: Sequence[Verdict] | None = None) -> str:
    """Return ``VERDICTS.md`` text. ``external``: the verdicts on PolypGen; when given, a table
    per test and the two combined (:func:`combine_tests`) follow the internal ones."""
    lines = [
        "# Hypothesis verdicts",
        "",
        "Generated by `scripts/08_aggregate_results.py` from `results/`. Do not edit.",
        "Rules: `src/medcompress/evaluation/verdicts.py` (to be frozen in the pre-registration).",
        "",
        "| Hypothesis | Statement | Verdict | Rule |",
        "|---|---|---|---|",
    ]
    for v in verdicts:
        lines.append(f"| {v.hypothesis} | {v.statement} | **{v.verdict}** | {v.rule} |")
    lines.append("")
    for v in verdicts:
        lines.append(f"## {v.hypothesis}: {v.verdict}")
        lines.append("")
        lines += [f"- {e}" for e in v.evidence] or ["- no evidence rows yet"]
        lines.append("")
    if external:
        lines += external_markdown(verdicts, external)
    return "\n".join(lines)


def external_markdown(internal: Sequence[Verdict], external: Sequence[Verdict]) -> list[str]:
    """The external test's verdicts and the combined ones (D02 amendment 7: supported only if
    supported on both co-primary tests); the internal verdicts above are the internal test's."""
    lines = [
        "# The external test (PolypGen) and the two tests combined",
        "",
        "Per test, and combined by `combine_tests` (D02 amendment 7). PolypGen scores the 28",
        "models whose weights were saved (amendment of 2026-12-13, item 3).",
        "",
        "| Hypothesis | Internal | External | Combined |",
        "|---|---|---|---|",
    ]
    for i, e in zip(internal, external, strict=True):
        combined = combine_tests(i.verdict, e.verdict)
        lines.append(f"| {i.hypothesis} | {i.verdict} | {e.verdict} | **{combined}** |")
    lines.append("")
    for e in external:
        lines.append(f"## {e.hypothesis} on the external test: {e.verdict}")
        lines.append("")
        lines += [f"- {x}" for x in e.evidence] or ["- no evidence rows yet"]
        lines.append("")
    return lines


def write_verdicts(
    summary: pd.DataFrame, path: Path, external: pd.DataFrame | None = None,
    blocked: pd.DataFrame | None = None,
) -> Path:  # fmt: skip
    """Write ``VERDICTS.md`` to ``path`` and return it. ``external``: PolypGen's summary rows;
    with none, the file is the internal test's alone. ``blocked``: :func:`load_not_estimable`
    (the internal test's are those of split ``""``, the external test's of ``external_test``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocked = blocked if blocked is not None else pd.DataFrame(columns=list(BLOCKED_COLUMNS))
    inside = blocked[blocked["split"] == ""]
    beyond = blocked[blocked["split"] == "external_test"]
    outside = None
    if (external is not None and not external.empty) or not beyond.empty:
        rows = external if external is not None and not external.empty else summary.iloc[0:0]
        outside = all_verdicts(rows, beyond)
    path.write_text(verdicts_markdown(all_verdicts(summary, inside), outside), encoding="utf-8")
    return path
