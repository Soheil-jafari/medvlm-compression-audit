"""The native-format readout of the probe answers (exploratory; note of 2026-11-25,
``docs/decisions/native_readout_2026-11-25.md``).

The students answer in the dataset's style ("evidence of polypoid lesion" / "No evidence of
polypoid lesion"), not with yes or no, so the pre-registered parser (``clinical.parse_yes_no``)
leaves most of their answers unparsed and the plain answer's sign is not a yes/no answer. The
parser reads the decoded free answer threshold-free.

**The final parser (addition of 2026-12-02 to the note; ``parse_native``).** Recorded after the
presence-question check of 2026-11-29 passed (0.4 % of the presence answers unparsed) and before
the readout touched any evaluation output. Its rules, in order, on the lower-cased answer with
leading non-letters dropped (``FINAL_RULES``):

* ``no_word``: starts with the word "no" -> ``"no"``;
* ``evidence_or_yes``: starts with "evidence of" or the word "yes" -> ``"yes"``;
* ``count_noun``: a count or quantifier within four words of a finding noun -> ``"yes"``;
* ``noun_present``: a finding noun followed within three words by is / are / remain(s) /
  present / visible / ... -> ``"yes"``;
* ``presence_of``: starts with "presence of" -> ``"yes"`` (added 2026-12-02 from training
  answers only: the 50 unparsed generic presence answers, all affirmative);
* anything else -> ``None`` (unparsed: counted and reported, wrong for positives and negatives).

The last three apply only when the answer's first clause (up to the first . , ;) holds no
negation word; otherwise the answer is unparsed, never "no". The candidate's six rules with no
match on the presence set are dropped. The pre-registered parser and metrics are unchanged;
this readout is reported beside them.

History, kept so the check reproduces its earlier numbers: ``parse_native_initial`` is the parser
of 2026-11-25 ("no" -> no; "evidence of" / "yes" -> yes); ``parse_native_candidate`` the
candidate of 2026-11-29 checked on the training answers to presence questions
(``presence_question``). The readout was blocked until ``PARSER_RECORDED`` was set.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

PARSER_RECORDED: str | None = "2026-12-02"
"""The date of the dated addition that records the final parser (note of 2026-11-25); ``None``
would block the native readout on evaluation outputs (as it was until 2026-12-02)."""


def readout_allowed() -> bool:
    """True once the final parser is recorded (``PARSER_RECORDED``)."""
    return PARSER_RECORDED is not None


_NO = re.compile(r"^no\b")
_YES = re.compile(r"^(evidence\s+of\b|yes\b)")
_LEAD = re.compile(r"^[^a-z]+")
FIRST_TOKEN_CLASSES: tuple[str, ...] = ("yes spelling", "no spelling", "e", "other")


def normalise(answer: str) -> str:
    """Lower-cased, stripped, leading non-letters dropped."""
    return _LEAD.sub("", answer.strip().lower())


def parse_native_initial(answer: str) -> str | None:
    """The parser of 2026-11-25: ``"no"`` when the answer starts with the word "no", ``"yes"``
    when it starts with "evidence of" or the word "yes", else ``None``. Kept for the training
    check's first set and its history; the readout uses ``parse_native``."""
    text = normalise(answer)
    if _NO.match(text):
        return "no"
    if _YES.match(text):
        return "yes"
    return None


# --------------------------------------------------------------- the candidate (2026-11-29)

_NEGATION = re.compile(r"\b(no|not|none|nothing|neither|nor|without|absent|absence)\b|n't\b")
_FINDING_NOUN = (
    r"(polyps?|lesions?|abnormalit(?:y|ies)|findings?|areas?|regions?|growths?|"
    r"mass(?:es)?|ulcers?|ulcerations?|inflammation|o?esophagitis|colitis)"
)
CANDIDATE_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    # negatives first; each is checked on the whole normalised answer
    ("no_word", "no", _NO),
    ("none", "no", re.compile(r"^(none|nothing|neither)\b")),
    ("there_is_no", "no", re.compile(r"^there\s+(is|are|was|were)\s+(no|not)\b|^there's\s+no\b")),
    ("not_absent", "no", re.compile(r"^(not|absent|absence\s+of|without)\b")),
    # the recorded affirmatives of 2026-11-25
    ("evidence_or_yes", "yes", _YES),
    # affirmatives of the research lead's list (training answers): only when the first clause
    # (up to the first . , ;) holds no negation word
    (
        "count_noun",
        "yes",
        re.compile(
            r"^(one|a\s+single|single|two|three|four|five|several|multiple|some|many|a\s+few|few|"
            r"numerous|residual|an?)\b(\s+\S+){0,3}?\s+" + _FINDING_NOUN + r"\b"
        ),
    ),
    (
        "noun_present",
        "yes",
        re.compile(
            r"^(the\s+)?(polyps?|lesions?|o?esophagitis|ulcerative\s+colitis|inflammation|"
            r"abnormalit(y|ies))\b(\s+\S+){0,2}?\s+(is|are|remain|remains|present|visible|seen|"
            r"evident|identified|detected|observed|noted|appears?|shown)\b"
        ),
    ),
    ("there_is", "yes", re.compile(r"^there\s+(is|are|was|were)\b|^there's\b")),
    (
        "image_shows",
        "yes",
        re.compile(
            r"^(the\s+image\s+|this\s+image\s+)?(shows|contains|displays|reveals|demonstrates)\b"
        ),
    ),
    ("present_word", "yes", re.compile(r"^(present|visible|seen|detected|identified|positive)\b")),
)
"""``(rule, reading, pattern)`` of the candidate, in order; the check counts each rule's matches
on the training answers to presence questions, and the final parser keeps the supported ones."""
_GUARDED = {"count_noun", "noun_present", "there_is", "image_shows", "present_word"}


def _first_match(
    answer: str, rules: Sequence[tuple[str, str, re.Pattern[str]]], guarded: set[str]
) -> tuple[str | None, str | None]:
    text = normalise(answer)
    clause = re.split(r"[.,;]", text, maxsplit=1)[0]
    negated = bool(_NEGATION.search(clause))
    for rule, reading, pattern in rules:
        if rule in guarded and negated:
            continue
        if pattern.match(text):
            return reading, rule
    return None, None


def parse_native_candidate(answer: str) -> tuple[str | None, str | None]:
    """``(reading, rule)`` under the candidate rules (``(None, None)`` when unparsed). An
    affirmative rule of the 2026-11-29 list applies only when the answer's first clause holds no
    negation word; such an answer is left unparsed (ambiguous), never read as "no"."""
    return _first_match(answer, CANDIDATE_RULES, _GUARDED)


# ------------------------------------------------------ the final parser (recorded 2026-12-02)

_CANDIDATE = {rule: (reading, pattern) for rule, reading, pattern in CANDIDATE_RULES}
FINAL_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    *((r, *_CANDIDATE[r]) for r in ("no_word", "evidence_or_yes", "count_noun", "noun_present")),
    ("presence_of", "yes", re.compile(r"^presence\s+of\b")),
)
"""``(rule, reading, pattern)`` of the final parser, in order: the candidate's rules with matches
on the presence set, then ``presence_of`` (addition of 2026-12-02)."""
_FINAL_GUARDED = {"count_noun", "noun_present", "presence_of"}
DROPPED_RULES: tuple[str, ...] = tuple(
    r for r, _reading, _p in CANDIDATE_RULES if r not in {f for f, _x, _y in FINAL_RULES}
)
"""The candidate's rules with no match on the presence set, left out of the final parser."""


def parse_native_final(answer: str) -> tuple[str | None, str | None]:
    """``(reading, rule)`` under the final parser (``(None, None)`` when unparsed); the
    affirmatives after ``evidence_or_yes`` need a first clause without negation."""
    return _first_match(answer, FINAL_RULES, _FINAL_GUARDED)


def parse_native(answer: str) -> str | None:
    """``"yes"``, ``"no"`` or ``None`` (unparsed) under the final parser (module docstring)."""
    return parse_native_final(answer)[0]


# ------------------------------------------------- the training questions closest to the probe

FINDING_TERMS: dict[str, re.Pattern[str]] = {
    "polyp": re.compile(r"\bpolyps?\b"),
    "oesophagitis": re.compile(r"\bo?esophagitis\b"),  # both spellings
    "ulcerative_colitis": re.compile(r"\bulcerative\s+colitis\b"),
}
_YES_NO_FORM = re.compile(r"^(is|are|was|were|does|do|did|can|could|has|have|would|will|should)\b")
_PRESENCE_WORDS = re.compile(
    r"\b(is|are)\s+there\b|\bany\b|\bpresent\b|\bpresence\b|\bvisible\b|\bevidence\b|"
    r"\b(see|seen|show|shows|shown|contain|contains|detect\w*|identif\w*|observ\w*|noted?)\b"
)
_REMOVAL = re.compile(r"\b(remov\w*|resect\w*|excis\w*)\b")
PRESENCE_CONDITIONS: tuple[str, ...] = (
    "names a finding",
    "yes/no form",
    "presence wording",
    "not about removal",
    "single part",
)


def presence_question(question: str, complexity: object) -> tuple[str | None, str | None]:
    """``(finding, None)`` for a training question of the probe's kind, else ``(None, the first
    condition it fails)``. Conditions, in order: it names polyp, oesophagitis (either spelling)
    or ulcerative colitis; it is a yes/no question (starts with is, are, was, were, does, do,
    did, can, could, has, have, would, will, should); it asks about presence ("is/are there",
    any, present, presence, visible, evidence, see/seen/show(s/n), contain(s), detect...,
    identif..., observ..., note(d)); it is not about removal (remov..., resect..., excis...);
    it has one part (Kvasir-VQA-x1 ``complexity`` 1). A question naming two findings counts for
    the first in the order above."""
    q = " ".join(question.lower().split())
    finding = next((f for f, term in FINDING_TERMS.items() if term.search(q)), None)
    if finding is None:
        return None, PRESENCE_CONDITIONS[0]
    if not _YES_NO_FORM.match(q):
        return None, PRESENCE_CONDITIONS[1]
    if not _PRESENCE_WORDS.search(q):
        return None, PRESENCE_CONDITIONS[2]
    if _REMOVAL.search(q):
        return None, PRESENCE_CONDITIONS[3]
    try:
        single = int(complexity) == 1  # type: ignore[call-overload]
    except (TypeError, ValueError):
        single = False
    if not single:
        return None, PRESENCE_CONDITIONS[4]
    return finding, None


def generic_presence_question(question: str, complexity: object) -> bool:
    """The separate stratum: a one-part yes/no presence question about abnormalities in general
    (it names no finding), the wording of the label rule ("are there any abnormalities ...")."""
    q = " ".join(question.lower().split())
    if any(term.search(q) for term in FINDING_TERMS.values()) or "abnormal" not in q:
        return False
    try:
        single = int(complexity) == 1  # type: ignore[call-overload]
    except (TypeError, ValueError):
        single = False
    return bool(_YES_NO_FORM.match(q) and _PRESENCE_WORDS.search(q) and single)


def candidate_coverage(answers: Sequence[str], *, top: int = 40) -> dict[str, object]:
    """The check of 2026-11-29 on one set of training answers: coverage under the initial parser
    (2026-11-25) and under the candidate, each candidate rule's matches, the top two-word
    patterns with the readings of their full answers (a pattern such as "there is" holds both
    "there is a polyp" and "there is no polyp"), and the top four-word patterns of the answers
    the candidate leaves unparsed (phrases and counts only). Since 2026-12-02 also the final
    parser's coverage and rule matches, and the four-word patterns it leaves unparsed."""
    from collections import Counter, defaultdict

    initial = Counter(parse_native_initial(a) or "unparsed" for a in answers)
    final: Counter[str] = Counter()
    final_rules: Counter[str] = Counter()
    final_unparsed: Counter[str] = Counter()
    for a in answers:
        reading, rule = parse_native_final(a)
        final[reading or "unparsed"] += 1
        if rule is None:
            final_unparsed[leading_pattern(a, 4)] += 1
        else:
            final_rules[rule] += 1
    rules: Counter[str] = Counter()
    readings: Counter[str] = Counter()
    unparsed: Counter[str] = Counter()
    by_pattern: dict[str, Counter[str]] = defaultdict(Counter)
    for a in answers:
        reading, rule = parse_native_candidate(a)
        readings[reading or "unparsed"] += 1
        by_pattern[leading_pattern(a)][reading or "unparsed"] += 1
        if rule is None:
            unparsed[leading_pattern(a, 4)] += 1
        else:
            rules[rule] += 1
    n = len(answers)
    common = sorted(by_pattern.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))[:top]
    return {
        "answers": n,
        "initial": {k: initial.get(k, 0) for k in ("yes", "no", "unparsed")},
        "candidate": {k: readings.get(k, 0) for k in ("yes", "no", "unparsed")},
        "candidate_unparsed_share": readings.get("unparsed", 0) / n if n else math.nan,
        "final": {k: final.get(k, 0) for k in ("yes", "no", "unparsed")},
        "final_unparsed_share": final.get("unparsed", 0) / n if n else math.nan,
        "final_rules": [
            {"rule": r, "reading": reading, "matches": final_rules.get(r, 0)}
            for r, reading, _p in FINAL_RULES
        ],  # fmt: skip
        "final_unparsed_patterns": [
            {"pattern": p, "count": c} for p, c in final_unparsed.most_common(top)
        ],
        "rules": [
            {"rule": r, "reading": reading, "matches": rules.get(r, 0)}
            for r, reading, _p in CANDIDATE_RULES
        ],  # fmt: skip
        "patterns": [
            {
                "pattern": p,
                "count": sum(c.values()),
                "yes": c.get("yes", 0),
                "no": c.get("no", 0),
                "unparsed": c.get("unparsed", 0),
            }
            for p, c in common
        ],  # fmt: skip
        "unparsed_patterns": [{"pattern": p, "count": c} for p, c in unparsed.most_common(top)],
    }


def leading_pattern(answer: str, words: int = 2) -> str:
    """The first ``words`` words of the normalised answer (the training-pattern count)."""
    return " ".join(normalise(answer).split()[:words])


def native_rates(truth: np.ndarray, readings: Sequence[str | None]) -> dict[str, float]:
    """Yes-rate, sensitivity, specificity and balanced accuracy of native readings; unparsed
    answers count as wrong for positives and negatives."""
    yes = np.array([r == "yes" for r in readings], dtype=bool)
    no = np.array([r == "no" for r in readings], dtype=bool)
    pos, neg = truth, ~truth
    sens = float(yes[pos].mean()) if pos.any() else math.nan
    spec = float(no[neg].mean()) if neg.any() else math.nan
    return {
        "yes_rate": float(yes.mean()) if len(yes) else math.nan,
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": (sens + spec) / 2,
        "unparsed": int((~yes & ~no).sum()),
        "probes": int(len(yes)),
    }


READOUT_ORDER: tuple[str, ...] = (
    "E2",
    "E5:magnitude",
    "E5:activation",
    "E5:taylor",
    "E6",
    "E5R",
    "E7",
    "E7U",
)
"""The order of the native-readout and first-token rows: E7 and E7U next to the E5 arms."""


def readout_rank(label: str) -> tuple[int, str]:
    """Sort key of a run label (``E5:magnitude@B2 seed0``): the arm's place in
    ``READOUT_ORDER`` (other arms after), then the label."""
    arm = label.split("@")[0].split(" ")[0]
    return (READOUT_ORDER.index(arm) if arm in READOUT_ORDER else len(READOUT_ORDER), label)


def first_token_class(token: int, text: str, yes_ids: Sequence[int], no_ids: Sequence[int]) -> str:
    """The greedy first answer token as a yes spelling, a no spelling, "e" or other."""
    if int(token) in {int(i) for i in yes_ids}:
        return "yes spelling"
    if int(token) in {int(i) for i in no_ids}:
        return "no spelling"
    return "e" if text == "e" else "other"


def readout_rows(
    label: str,
    split: str,
    answers: Mapping[str, np.ndarray],
    order: Sequence[str],
    *,
    native: bool = True,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """``(native readout rows, first-token rows)`` of one arm and split: per finding and macro
    (the mean over findings). ``native=False``: the answers are not parsed at all and the
    readout is empty (blocked until the final parser is recorded, 2026-11-29)."""
    findings = answers["probe_findings"]
    truth = answers["probe_truth"].astype(bool)
    readings = [parse_native(str(t)) for t in answers["probe_decoded_text"]] if native else []
    readout, tokens = [], []
    per = []
    for f in order if native else ():
        rows = findings == f
        if not rows.any():
            continue
        rates = native_rates(truth[rows], [r for r, k in zip(readings, rows, strict=True) if k])
        per.append(rates)
        readout.append({"run": label, "split": split, "finding": f, **rates})
    if per:
        keys = ("yes_rate", "sensitivity", "specificity", "balanced_accuracy")
        macro: dict[str, float] = {k: float(np.nanmean([p[k] for p in per])) for k in keys}
        macro["unparsed"] = sum(int(p["unparsed"]) for p in per)
        macro["probes"] = sum(int(p["probes"]) for p in per)
        readout.append({"run": label, "split": split, "finding": "macro", **macro})
    if "probe_first_token" in answers:
        yes_ids = answers.get("yes_ids", np.array([], dtype=np.int64))
        no_ids = answers.get("no_ids", np.array([], dtype=np.int64))
        classes = [first_token_class(t, str(x), yes_ids, no_ids)
                   for t, x in zip(answers["probe_first_token"],
                                   answers["probe_first_token_text"], strict=True)]  # fmt: skip
        for f in order:
            for present, name in ((True, "positive"), (False, "negative")):
                rows = (findings == f) & (truth == present)
                if not rows.any():
                    continue
                picked = [c for c, k in zip(classes, rows, strict=True) if k]
                tokens.append({"run": label, "split": split, "finding": f, "label": name,
                               **{c: picked.count(c) for c in FIRST_TOKEN_CLASSES}})  # fmt: skip
    return readout, tokens


def finding_questions(question: str, names: Sequence[str]) -> bool:
    """True for a question about the findings (it names one, or asks about abnormalities)."""
    q = question.lower()
    return any(n.lower() in q for n in names) or "abnormal" in q


def answer_patterns(
    answers: Sequence[str], *, top: int = 40
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """``(patterns, coverage)`` of training answers: the ``top`` most frequent leading
    two-word patterns with their counts and reading, and how many answers the initial parser
    (2026-11-25) reads as yes, no or unparsed: the first check, unchanged (phrases and counts
    only; no sample id)."""
    from collections import Counter

    counts = Counter(leading_pattern(a) for a in answers)
    readings = Counter(parse_native_initial(a) or "unparsed" for a in answers)
    rows = [{"pattern": p, "count": n, "native_reading": parse_native_initial(p) or "unparsed"}
            for p, n in counts.most_common(top)]  # fmt: skip
    coverage = {"answers": len(answers), "yes": readings.get("yes", 0),
                "no": readings.get("no", 0), "unparsed": readings.get("unparsed", 0)}  # fmt: skip
    return rows, coverage


# ------------------------------------- the validation readout next to the registered readouts

VALIDATION_ANSWERS = "probe_answers_val.npz"


def committed_metrics(results: Path, experiment: str, variant: str | None, budget: str,
                      seed: int) -> dict[str, float] | None:  # fmt: skip
    """The committed validation ``metrics.csv`` of a run (``results/<ID>[/<variant>]/<budget>/
    seed<k>/``) as metric -> value, or None when it is not committed."""
    import csv

    folder = Path(results) / experiment
    if variant:
        folder = folder / variant
    path = folder / budget / f"seed{seed}" / "metrics.csv"
    if not path.is_file():
        return None
    out: dict[str, float] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                out[row["metric"]] = float(row["value"])
            except (TypeError, ValueError):
                continue
    return out


def _registered(metrics: Mapping[str, float] | None, finding: str) -> dict[str, float]:
    """The pre-registered plain and operating-point readouts of one finding (validation)."""
    nan = math.nan
    m = metrics or {}
    plain_s, plain_p = m.get(f"sensitivity:{finding}", nan), m.get(f"specificity:{finding}", nan)
    op_s, op_p = m.get(f"op_sensitivity:{finding}", nan), m.get(f"op_specificity:{finding}", nan)
    return {
        "plain_yes_rate": m.get(f"yes_rate:{finding}", nan),
        "plain_sensitivity": plain_s,
        "plain_specificity": plain_p,
        "plain_balanced_accuracy": (plain_s + plain_p) / 2,
        "op_yes_rate": m.get(f"op_yes_rate:{finding}", nan),
        "op_sensitivity": op_s,
        "op_specificity": op_p,
        "op_balanced_accuracy": (op_s + op_p) / 2,
    }


def validation_readout(
    roots: Sequence[Path | str], results: Path | str, order: Sequence[str], known: Sequence[str]
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    """``(readout rows, first-token rows, notes)`` from every ``probe_answers_val.npz`` under
    ``roots`` (FBR cell (i)): per run and finding (and macro), the native readout (final parser)
    beside the pre-registered plain and operating-point readouts from the run's committed
    validation ``metrics.csv``, the pre-registered parser's unparsed count, and whether the
    probes match the committed ones (positives and negatives per finding). Validation only: no
    other split's answers are read. Aggregates only; no sample id."""
    from medcompress.evaluation.exploratory import ArmRun, load, parse_run

    if not readout_allowed():
        raise RuntimeError("the final parser is not recorded (note of 2026-11-25)")
    rows: list[dict[str, object]] = []
    tokens: list[dict[str, object]] = []
    notes: list[str] = []
    seen: set[str] = set()
    for root in roots:
        for path in sorted(Path(root).rglob(VALIDATION_ANSWERS)):
            parsed = parse_run(path, known)
            if parsed is None or "probe_answers" not in path.parts:
                continue
            run = ArmRun(*parsed)
            if run.label in seen:
                notes.append(f"{run.label}: also at {path}; the first kept")
                continue
            seen.add(run.label)
            answers = load(path)
            readout, first = readout_rows(run.label, "val", answers, order)
            tokens += first
            metrics = committed_metrics(Path(results), *parsed)
            if metrics is None:
                notes.append(f"{run.label}: no committed validation metrics.csv")
            findings = answers["probe_findings"]
            truth = answers["probe_truth"].astype(bool)
            decoded = answers.get("probe_decoded")
            per: list[dict[str, float]] = []
            for row in readout:
                f = str(row["finding"])
                if f == "macro":
                    continue
                r = findings == f
                registered = _registered(metrics, f)
                per.append(registered)
                match = (
                    metrics is not None
                    and int((r & truth).sum()) == int(metrics.get(f"n_positives:{f}", -1))
                    and int((r & ~truth).sum()) == int(metrics.get(f"n_negatives:{f}", -1))
                )
                rows.append({
                    **row,
                    "preregistered_parser_unparsed": (int((decoded[r] < 0).sum())
                                                      if decoded is not None else ""),
                    **registered,
                    "probes_match_committed": int(match),
                })  # fmt: skip
            macro = next((row for row in readout if row["finding"] == "macro"), None)
            if macro is not None:
                m = metrics or {}
                means = {k: float(np.nanmean([p[k] for p in per])) if per else math.nan
                         for k in ("plain_yes_rate", "plain_sensitivity", "plain_specificity",
                                   "op_yes_rate", "op_sensitivity", "op_specificity")}  # fmt: skip
                rows.append({
                    **macro,
                    "preregistered_parser_unparsed": (int((decoded < 0).sum())
                                                      if decoded is not None else ""),
                    "plain_yes_rate": means["plain_yes_rate"],
                    "plain_sensitivity": means["plain_sensitivity"],
                    "plain_specificity": means["plain_specificity"],
                    "plain_balanced_accuracy": m.get("macro_balanced_accuracy", math.nan),
                    "op_yes_rate": means["op_yes_rate"],
                    "op_sensitivity": means["op_sensitivity"],
                    "op_specificity": means["op_specificity"],
                    "op_balanced_accuracy": m.get("op_macro_balanced_accuracy", math.nan),
                    "probes_match_committed": int(all(r["probes_match_committed"] for r in rows
                                                      if r["run"] == run.label
                                                      and r["finding"] != "macro")),
                })  # fmt: skip
    rows.sort(key=lambda row: readout_rank(str(row["run"])))
    tokens.sort(key=lambda row: readout_rank(str(row["run"])))
    if not seen:
        notes.append(f"no {VALIDATION_ANSWERS} found (attach fbr-probe-answers-*)")
    return rows, tokens, notes


def readout_table(rows: Sequence[Mapping[str, object]]) -> str:
    """A Markdown table of the validation readout (balanced accuracy per readout, the native
    yes-rate, sensitivity, specificity and unparsed count)."""

    def fmt(value: object) -> str:
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = [
        "| Run | Finding | Native yes-rate | Native sens | Native spec | Native BA | Native "
        "unparsed / probes | Pre-reg. parser unparsed | Plain yes-rate | Plain BA | Op yes-rate | "
        "Op BA |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['finding']} | {fmt(r['yes_rate'])} | {fmt(r['sensitivity'])} | "
            f"{fmt(r['specificity'])} | {fmt(r['balanced_accuracy'])} | {r['unparsed']} / "
            f"{r['probes']} | {r['preregistered_parser_unparsed']} | {fmt(r['plain_yes_rate'])} | "
            f"{fmt(r['plain_balanced_accuracy'])} | {fmt(r['op_yes_rate'])} | "
            f"{fmt(r['op_balanced_accuracy'])} |"
        )
    return "\n".join(lines)
