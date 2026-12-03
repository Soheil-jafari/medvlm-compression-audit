#!/usr/bin/env python
"""The training split's answer patterns for the native-format readout (CPU, no model).

Note of 2026-11-25 (docs/decisions/native_readout_2026-11-25.md) and its check of 2026-11-29:
the native parser is checked against training answers only, never against an evaluation output.

1. **All finding questions** (the first check; it stopped at 44.9 % unparsed): the training
   questions that name a finding or abnormalities, as before.
2. **Presence questions** (2026-11-29; ``native_readout.presence_question``): the one-part yes/no
   training questions that ask whether polyp, oesophagitis (either spelling) or ulcerative
   colitis is present, not about removal. It prints how many questions each condition removes,
   the count per finding, the question classes, and, under the recorded parser and under the
   candidate (``parse_native_candidate``): the coverage, each candidate rule's matches, the
   leading two-word patterns and the leading four-word patterns of what stays unparsed.
3. **Generic presence questions** (a separate stratum): one-part yes/no presence questions about
   abnormalities in general (the label rule's wording), reported beside 2, never mixed in.

The 5 % rule applies to set 2 under the candidate: at or below 5 %, the candidate (its rules with
matches) can be recorded as a dated addition to the note before the readout is used; above, the
remaining patterns go to the research lead. It passed on 2026-11-29 (0.4 %); the final parser
(``parse_native``, addition of 2026-12-02: the supported rules plus ``presence_of``) is now
reported beside the initial parser and the candidate for sets 2 and 3, with its rule matches and
what it leaves unparsed. Set 1 keeps the initial parser (the first check, unchanged). Writes
phrases and counts only (no sample id) to ``results/exploratory/native_*.csv``.

Example (Kaggle CPU notebook, the shared data attached):
    python scripts/native_answer_patterns.py --data-root "$DATA"
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

UNPARSED_LIMIT = 0.05
MIN_PRESENCE_ANSWERS = 200
"""Below this many presence answers the check stops instead of reading a share (no silent switch
to another set)."""


def _print_report(name: str, report: dict, out: Path, write) -> None:  # noqa: ANN001
    stem = f"native_{name}"
    write(out / f"{stem}_coverage.csv", [{
        "answers": report["answers"],
        **{f"initial_{k}": v for k, v in report["initial"].items()},
        **{f"candidate_{k}": v for k, v in report["candidate"].items()},
        "candidate_unparsed_share": report["candidate_unparsed_share"],
        **{f"final_{k}": v for k, v in report["final"].items()},
        "final_unparsed_share": report["final_unparsed_share"],
    }])  # fmt: skip
    write(out / f"{stem}_rules.csv", report["rules"])
    write(out / f"{stem}_final_rules.csv", report["final_rules"])
    write(out / f"{stem}_final_unparsed_patterns.csv", report["final_unparsed_patterns"])
    write(out / f"{stem}_patterns.csv", report["patterns"])
    write(out / f"{stem}_unparsed_patterns.csv", report["unparsed_patterns"])
    n = report["answers"]
    print(f"\n== {name}: {n} training answers")
    print(f"  initial parser (2026-11-25):  {report['initial']}")
    print(f"  candidate (2026-11-29):       {report['candidate']}; unparsed share "
          f"{report['candidate_unparsed_share']:.3f}")  # fmt: skip
    print("  candidate rules (matches):")
    for row in report["rules"]:
        print(f"    {row['rule']:<16} -> {row['reading']:<3} {row['matches']:>6}")
    print("  leading two-word patterns: answers, and the candidate's readings of the full answers")
    for row in report["patterns"]:
        print(f"    {row['count']:>6}  {row['pattern']!r}: yes {row['yes']}, no {row['no']}, "
              f"unparsed {row['unparsed']}")  # fmt: skip
    print("  unparsed under the candidate, leading four words:")
    for row in report["unparsed_patterns"]:
        print(f"    {row['count']:>6}  {row['pattern']!r}")
    print(f"  FINAL parser (2026-12-02):    {report['final']}; unparsed share "
          f"{report['final_unparsed_share']:.3f}")  # fmt: skip
    print("  final rules (matches):")
    for row in report["final_rules"]:
        print(f"    {row['rule']:<16} -> {row['reading']:<3} {row['matches']:>6}")
    print("  unparsed under the final parser, leading four words:")
    for row in report["final_unparsed_patterns"]:
        print(f"    {row['count']:>6}  {row['pattern']!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "results" / "exploratory")
    args = parser.parse_args(argv)

    from medcompress.cli import resolve_config
    from medcompress.compression.pruning.stage import load_train_samples
    from medcompress.config import load_config
    from medcompress.evaluation.exploratory import _write
    from medcompress.evaluation.native_readout import (
        PRESENCE_CONDITIONS,
        answer_patterns,
        candidate_coverage,
        finding_questions,
        generic_presence_question,
        presence_question,
    )

    namespace = argparse.Namespace(config=None, exp="E2", override=[], data_root=args.data_root,
                                   handoffs=[])  # fmt: skip
    config = resolve_config(namespace)
    domain = load_config(config["components"]["domain"])["domain"]
    names = list((domain.get("finding_names") or {}).values()) or list(domain["findings"])
    train = load_train_samples(config)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. all finding questions (the first check, unchanged)
    answers = [s.answer for s in train if finding_questions(s.question, names)]
    rows, coverage = answer_patterns(answers)
    _write(args.out / "native_answer_patterns.csv", rows)
    _write(args.out / "native_answer_patterns_coverage.csv", [coverage])
    share = coverage["unparsed"] / coverage["answers"] if coverage["answers"] else float("nan")
    print(f"1. training answers to finding questions: {coverage}; unparsed share {share:.3f}")

    # 2. presence questions, with what each condition removes
    removed: Counter[str] = Counter()
    per_finding: Counter[str] = Counter()
    classes: Counter[str] = Counter()
    presence, generic = [], []
    for s in train:
        meta = s.metadata or {}
        finding, failed = presence_question(s.question, meta.get("complexity"))
        if finding is None:
            removed[failed] += 1
            if generic_presence_question(s.question, meta.get("complexity")):
                generic.append(s.answer)
            continue
        per_finding[finding] += 1
        classes["|".join(sorted(map(str, meta.get("question_class") or ()))) or "none"] += 1
        presence.append(s.answer)
    selection = [{"condition": c, "removed": removed.get(c, 0)} for c in PRESENCE_CONDITIONS]
    _write(args.out / "native_presence_selection.csv", selection)
    _write(args.out / "native_presence_findings.csv",
           [{"finding": f, "questions": per_finding.get(f, 0)}
            for f in ("polyp", "oesophagitis", "ulcerative_colitis")])  # fmt: skip
    _write(args.out / "native_presence_classes.csv",
           [{"question_class": c, "count": n} for c, n in classes.most_common()])  # fmt: skip
    print(f"\n2. presence questions: {len(train)} training questions; removed by condition, in "
          "order:")  # fmt: skip
    for row in selection:
        print(f"    {row['condition']:<20} {row['removed']:>7}")
    print(f"  kept {len(presence)}, per finding {dict(sorted(per_finding.items()))} (a zero shows "
          "a spelling the rule misses)")  # fmt: skip
    print("  question classes of the kept questions:")
    for c, n in classes.most_common(15):
        print(f"    {n:>6}  {c}")
    if len(presence) < MIN_PRESENCE_ANSWERS:
        print(f"STOP: only {len(presence)} presence answers (fewer than {MIN_PRESENCE_ANSWERS}): "
              "report to the research lead; no other set is used instead")  # fmt: skip
        return 3
    report = candidate_coverage(presence)
    _print_report("presence", report, args.out, _write)

    # 3. generic presence questions, a separate stratum
    generic_report = candidate_coverage(generic) if generic else None
    if generic_report is not None:
        _print_report("generic_presence", generic_report, args.out, _write)
    else:
        print("\n3. generic presence questions: none")

    share = report["candidate_unparsed_share"]
    supported = [r["rule"] for r in report["rules"] if r["matches"] > 0]
    if share <= UNPARSED_LIMIT:
        print(f"\nPRESENCE SET UNPARSED {share:.1%} <= {UNPARSED_LIMIT:.0%} under the candidate: "
              f"its supported rules ({', '.join(supported)}) can be recorded as the dated "
              "addition to the note of 2026-11-25, before the readout is used")  # fmt: skip
    else:
        print(f"\nPRESENCE SET UNPARSED {share:.1%} > {UNPARSED_LIMIT:.0%} under the candidate: "
              "report the remaining patterns (above) to the research lead; the readout stays "
              "blocked")  # fmt: skip
    generic_share = (f"{generic_report['final_unparsed_share']:.1%} of {generic_report['answers']}"
                     if generic_report is not None else "no answers")  # fmt: skip
    print(f"FINAL PARSER (addition of 2026-12-02): presence set unparsed "
          f"{report['final_unparsed_share']:.1%} of {report['answers']}; generic presence set "
          f"unparsed {generic_share}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
