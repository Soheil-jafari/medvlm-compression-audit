"""The native-format readout (note of 2026-11-25): the parser, the rates, the first-token table,
the training-pattern count, and the exploratory analysis's tables."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from medcompress.evaluation import native_readout as nr


def test_the_native_parser_reads_the_datasets_answer_style() -> None:
    assert nr.parse_native("No evidence of polypoid lesion") == "no"
    assert nr.parse_native("no") == "no" and nr.parse_native("  No.") == "no"
    assert nr.parse_native("evidence of ulcerative colitis") == "yes"
    assert nr.parse_native("Evidence  of oesophagitis present") == "yes"
    assert nr.parse_native("Yes, a polyp") == "yes"
    assert nr.parse_native("normal mucosa") is None  # "no" must be a whole word
    assert nr.parse_native("evidently fine") is None and nr.parse_native("") is None
    assert nr.parse_native("! evidence of polyp") == "yes"  # leading non-letters dropped
    from medcompress.evaluation.clinical import parse_yes_no

    assert parse_yes_no("evidence of polypoid lesion") is None  # the pre-registered one: unparsed
    assert nr.leading_pattern("No evidence of polypoid lesion") == "no evidence"


def test_rates_unparsed_answers_are_wrong_both_ways() -> None:
    truth = np.array([True, True, False, False])
    rates = nr.native_rates(truth, ["yes", None, "no", None])
    assert (rates["sensitivity"], rates["specificity"], rates["unparsed"]) == (0.5, 0.5, 2)
    assert rates["yes_rate"] == 0.25


def test_the_first_token_table_and_the_readout_rows() -> None:
    answers = {
        "probe_findings": np.array(["polyp"] * 4),
        "probe_truth": np.array([True, True, False, False]),
        "probe_decoded_text": np.array(["evidence of polypoid lesion", "!", "No evidence", "no"]),
        "probe_first_token": np.array([68, 0, 2753, 2152]),
        "probe_first_token_text": np.array(["e", "!", "No", "no"]),
        "yes_ids": np.array([9454, 9693]),
        "no_ids": np.array([2753, 2152]),
    }
    readout, tokens = nr.readout_rows("E2 seed0", "val", answers, ["polyp"])
    assert readout[0]["sensitivity"] == 0.5 and readout[0]["specificity"] == 1.0
    assert readout[-1]["finding"] == "macro" and readout[-1]["unparsed"] == 1
    positive = next(t for t in tokens if t["label"] == "positive")
    negative = next(t for t in tokens if t["label"] == "negative")
    assert (positive["e"], positive["other"], positive["yes spelling"]) == (1, 1, 0)
    assert negative["no spelling"] == 2


def test_the_training_patterns_are_counted_without_ids() -> None:
    answers = ["evidence of polypoid lesion"] * 3 + ["No evidence of oesophagitis"] * 2 + ["none"]
    rows, coverage = nr.answer_patterns(answers)
    assert rows[0] == {"pattern": "evidence of", "count": 3, "native_reading": "yes"}
    assert coverage == {"answers": 6, "yes": 3, "no": 2, "unparsed": 1}
    assert nr.finding_questions("Is there a polyp?", ["polyp"])
    assert nr.finding_questions("Are there any abnormalities in the image?", ["polyp"])
    assert not nr.finding_questions("What color is it?", ["polyp"])


def test_the_exploratory_analysis_writes_the_native_tables(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Blocked until the final parser is recorded (2026-11-29): only the first-token table, in
    the readout order; once recorded, the readout too."""
    from medcompress.evaluation import exploratory as ex
    from medcompress.registry import REGISTRY

    folder = tmp_path / "in" / "fbr" / "probe_answers" / "E5" / "magnitude" / "B2" / "seed0"
    folder.mkdir(parents=True)
    np.savez_compressed(
        folder / "probe_answers_val.npz",
        probe_findings=np.array(["polyp", "polyp"]), probe_truth=np.array([True, False]),
        probe_decoded_text=np.array(["evidence of polyp", "No evidence"]),
        probe_first_token=np.array([68, 2753]), probe_first_token_text=np.array(["e", "No"]),
        yes_ids=np.array([9693]), no_ids=np.array([2753]),
    )  # fmt: skip

    def run(out: Path) -> None:
        ex.run_all([tmp_path / "in"], out, order=["polyp"], size_thresholds=[0.01],
                   mask_findings=["polyp"], n_bins=15, known=list(REGISTRY), draws=5,
                   resamples=10)  # fmt: skip

    assert nr.PARSER_RECORDED is None and not nr.readout_allowed()

    def never(answer: str) -> str:
        raise AssertionError("the native parser ran while the readout is blocked")

    monkeypatch.setattr(nr, "parse_native", never)
    run(tmp_path / "blocked")
    monkeypatch.undo()
    assert (tmp_path / "blocked" / "first_tokens.csv").is_file()
    readout = tmp_path / "blocked" / "native_readout.csv"
    assert not readout.is_file() or not list(csv.DictReader(readout.open()))
    monkeypatch.setattr(nr, "PARSER_RECORDED", "2099-01-01")  # as after the dated addition
    run(tmp_path / "out")
    with (tmp_path / "out" / "native_readout.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["run"] for r in rows} == {"E5:magnitude@B2 seed0"}
    assert float(next(r for r in rows if r["finding"] == "macro")["balanced_accuracy"]) == 1.0


def test_e7_and_e7u_sit_next_to_the_e5_arms() -> None:
    labels = [
        "E7U@B2 seed0",
        "E2 seed0",
        "E7@B2 seed0",
        "E5:taylor@B2 seed0",
        "E6@B2 seed0",
        "E5R@B2 seed0",
        "E5:magnitude@B2 seed0",
        "E5:activation@B2 seed0",
        "A1@B2 seed0",
    ]
    ordered = sorted(labels, key=nr.readout_rank)
    assert ordered == ["E2 seed0", "E5:magnitude@B2 seed0", "E5:activation@B2 seed0",
                       "E5:taylor@B2 seed0", "E6@B2 seed0", "E5R@B2 seed0", "E7@B2 seed0",
                       "E7U@B2 seed0", "A1@B2 seed0"]  # fmt: skip


def test_the_presence_questions_are_selected_by_the_written_rule() -> None:
    """2026-11-29: the training questions closest to the probe template."""
    pq = nr.presence_question
    assert pq("Is there a polyp in the image?", 1) == ("polyp", None)
    assert pq("Are any signs of esophagitis visible?", 1) == ("oesophagitis", None)
    assert pq("Does the image show ulcerative colitis?", 1) == ("ulcerative_colitis", None)
    assert pq("Is oesophagitis present?", "1") == ("oesophagitis", None)
    assert pq("How many polyps are there?", 1) == (None, "yes/no form")
    assert pq("Is the polyp pedunculated?", 1) == (None, "presence wording")
    assert pq("Have all polyps been removed?", 1) == (None, "presence wording")
    assert pq("Are there any polyps left after removal?", 1) == (None, "not about removal")
    assert pq("Is there a polyp and what color is it?", 2) == (None, "single part")
    assert pq("Is there a polyp?", None) == (None, "single part")
    assert pq("Are there any abnormalities in the image?", 1) == (None, "names a finding")
    assert nr.generic_presence_question("Are there any abnormalities in the image?", 1)
    assert not nr.generic_presence_question("Is there a polyp?", 1)


def test_the_candidate_parser_and_its_coverage() -> None:
    """The candidate rules (training answers only); an affirmative of the 2026-11-29 list
    needs a first clause without negation."""
    c = nr.parse_native_candidate
    assert c("No evidence of polyp") == ("no", "no_word")
    assert c("There is no polyp visible") == ("no", "there_is_no")
    assert c("None") == ("no", "none")
    assert c("evidence of oesophagitis") == ("yes", "evidence_or_yes")
    assert c("One polyp is visible") == ("yes", "count_noun")
    assert c("A single polyp measuring 5mm") == ("yes", "count_noun")
    assert c("Multiple polyps, pink") == ("yes", "count_noun")
    assert c("Residual polyps are seen") == ("yes", "count_noun")
    assert c("Polyps remain in the image") == ("yes", "noun_present")
    assert c("Oesophagitis is present") == ("yes", "noun_present")
    assert c("There is a polyp") == ("yes", "there_is")
    assert c("The image shows ulcerative colitis") == ("yes", "image_shows")
    assert c("One polyp is not visible") == (None, None)  # negated first clause: ambiguous
    assert c("Two distinct colors") == (None, None)
    assert c("Pink, red, and white") == (None, None)
    assert nr.parse_native("One polyp is visible") is None  # the recorded parser is unchanged
    there = nr.candidate_coverage(["There is a polyp", "There is no polyp", "There is pink"])
    assert there["patterns"] == [{"pattern": "there is", "count": 3, "yes": 2, "no": 1,
                                  "unparsed": 0}]  # fmt: skip
    report = nr.candidate_coverage(["One polyp is visible", "No polyp", "Pink and red"])
    assert report["recorded"] == {"yes": 0, "no": 1, "unparsed": 2}
    assert report["candidate"] == {"yes": 1, "no": 1, "unparsed": 1}
    assert report["candidate_unparsed_share"] == 1 / 3
    assert {r["rule"]: r["matches"] for r in report["rules"]}["count_noun"] == 1
    assert report["unparsed_patterns"] == [{"pattern": "pink and red", "count": 1}]


def test_the_pattern_script_reports_the_presence_set(tmp_path: Path, monkeypatch, capsys) -> None:  # noqa: ANN001
    """The CPU check of 2026-11-29 on fake training rows: what each condition removes, the
    presence set's coverage, the separate generic stratum, the 5 % line; no sample id written."""
    import importlib.util

    from medcompress import cli
    from medcompress.compression.pruning import stage
    from medcompress.data.base import VQASample

    def sample(i: int, question: str, answer: str, complexity: int = 1) -> VQASample:
        return VQASample(
            f"id{i}",
            "kvasir_vqa_x1",
            f"img/{i}.jpg",
            question,
            answer,
            metadata={"complexity": complexity, "question_class": ("polyp_count",)},
        )

    rows = [
        sample(i, "Is there a polyp in the image?", "One polyp is visible" if i % 2 else "No polyp")
        for i in range(190)
    ]
    rows += [sample(200 + i, "Is oesophagitis present?", "Pink and red mucosa") for i in range(15)]
    rows += [sample(300 + i, "How many polyps are there?", "Two polyps") for i in range(5)]
    rows += [
        sample(400 + i, "Are there any abnormalities in the image?", "Evidence of polyp")
        for i in range(3)
    ]
    monkeypatch.setattr(
        cli, "resolve_config", lambda ns: {"components": {"domain": "domain/endoscopy.yaml"}}
    )
    monkeypatch.setattr(stage, "load_train_samples", lambda config: rows)
    spec = importlib.util.spec_from_file_location(
        "nap", Path(__file__).resolve().parents[1] / "scripts" / "native_answer_patterns.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    assert module.main(["--data-root", str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "yes/no form" in out and "kept 205" in out
    assert "PRESENCE SET UNPARSED 7.3% > 5%" in out
    assert "== generic_presence: 3 training answers" in out
    with (tmp_path / "out" / "native_presence_findings.csv").open() as handle:
        found = {r["finding"]: int(r["questions"]) for r in csv.DictReader(handle)}
    assert found == {"polyp": 190, "oesophagitis": 15, "ulcerative_colitis": 0}
    written = " ".join(f.read_text() for f in (tmp_path / "out").glob("*.csv"))
    assert "id1" not in written and "img/" not in written
