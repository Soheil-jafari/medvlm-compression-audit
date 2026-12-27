"""PolypGen by centre (exploratory; note of 2026-12-25), on synthetic outcomes only."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from test_compare_stage import _config

from medcompress.config import ConfigError
from medcompress.evaluation import compare_stage as cs
from medcompress.evaluation import external_tables as et
from medcompress.evaluation import polypgen_centres as pc
from medcompress.evaluation.aggregate import classify_path, iter_result_files
from medcompress.evaluation.image_reliance import MaskAuditResult
from medcompress.evaluation.probe_suites import (
    ProbeOutcomes,
    clinical_metrics,
    small_finding_metrics,
)
from medcompress.evaluation.report import (
    ACCURACY,
    BALANCED_ACCURACY,
    MAIN_METRICS,
    MASK_EFFECT,
    MISSING,
    SMALL_RECALL,
)
from medcompress.external_models import EXTERNAL_MODELS, external_plan
from medcompress.inputs import InputNotFound
from medcompress.utils.io import append_results

N = 420
PATTERN = ("C1", "C2", "C3", "C4", "C5", "C6", "unknown")


def _base() -> dict[str, np.ndarray]:
    """Seven groups of 60 images: C3 has positives only, C1 one negative, C2 no small positive,
    C4 no positive in the reliance subset; C5, C6 and unknown are sequences of 5 frames."""
    rng = np.random.default_rng(3)
    centres = np.array([PATTERN[i % 7] for i in range(N)])
    truth = rng.random(N) < 0.55
    truth[centres == "C3"] = True
    truth[centres == "C1"] = True
    truth[np.flatnonzero(centres == "C1")[7]] = False
    area = np.where(truth, np.where(rng.random(N) < 0.4, 0.005, 0.2), np.nan)
    area[truth & (centres == "C2")] = 0.2
    clusters = np.array([
        f"seq{c}{i // 7 // 5}" if c in ("C5", "C6", "unknown") else f"single{i}"
        for i, c in enumerate(centres)
    ])  # fmt: skip
    audited = np.flatnonzero(truth & (centres != "C4") & (np.arange(N) % 3 != 0))
    ids = np.array([f"pg-{i:04d}" for i in range(N)])
    polyp = np.full(N, "polyp")
    return {
        "probe_sample_ids": ids, "probe_findings": polyp, "probe_truth": truth,
        "probe_area": area, "probe_has_mask": truth, "probe_clusters": clusters,
        "probe_centres": centres, "audit_sample_ids": ids[audited],
        "audit_findings": polyp[audited], "audit_clusters": clusters[audited],
        "audit_centres": centres[audited],
    }  # fmt: skip


def _model(base: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(100 + seed)
    margin = np.where(base["probe_truth"], 0.8, -0.8) + rng.normal(0, 1, N)
    n = len(base["audit_centres"])
    return base | {
        "probe_yes": margin > 0, "probe_margin": margin, "probe_yes_op": margin > 0.4,
        "audit_original_yes": np.ones(n, dtype=bool), "audit_lesion_flip": rng.random(n) < 0.4,
        "audit_random_flip": rng.random(n) < 0.1,
    }  # fmt: skip


def _outcomes(arrays: dict[str, np.ndarray], rows: np.ndarray, yes: str) -> ProbeOutcomes:
    return ProbeOutcomes(
        sample_ids=tuple(arrays["probe_sample_ids"][rows]),
        findings=tuple(arrays["probe_findings"][rows]), truth=arrays["probe_truth"][rows],
        yes=arrays[yes][rows], margin=arrays["probe_margin"][rows],
        area=arrays["probe_area"][rows], has_mask=arrays["probe_has_mask"][rows],
        clusters=arrays["probe_clusters"][rows],
    )  # fmt: skip


def _score(arrays: dict, group: str, q1: float, draws: int = 300) -> dict[str, dict]:
    ready = pc.aligned(arrays, None, "m")
    rows = pc.GroupScorer(ready, group, q1, draws, 0).score(ready, 0.05)
    return {r["metric"]: r for r in rows}


def _same(row: dict, value: float, low: float, high: float, undefined: int) -> None:
    assert row["value"] == value and row["undefined_draws"] == undefined
    if np.isnan(low):
        assert row["ci_low"] is None and row["status"].startswith("not estimable")
    else:
        assert row["ci_low"] == min(low, value) and row["ci_high"] == max(high, value)


@pytest.mark.parametrize("group", pc.CENTRE_GROUPS)
def test_a_groups_values_and_intervals_are_the_evaluations_own_on_its_rows(
    group: str, tmp_path: Path
) -> None:
    """The same numbers, to the last bit, as the evaluation's functions give on the group alone,
    with the draws of its bootstrap and the count of undefined draws."""
    thresholds = cs._settings(_config(tmp_path), external=True).thresholds
    arrays = _model(_base(), 1)
    found = _score(arrays, group, thresholds[0])
    rows = pc.in_group(arrays["probe_centres"], group)
    options = {"n_resamples": 300, "alpha": 0.05, "seed": 0}
    plain = {m.name: m for m in clinical_metrics(_outcomes(arrays, rows, "probe_yes"),
                                                 ["polyp"], **options)}  # fmt: skip
    m = plain["overall_accuracy"]
    _same(found[ACCURACY], m.value, m.ci_low, m.ci_high, m.undefined_draws)
    at = _outcomes(arrays, rows, "probe_yes_op")
    if group != "C3":
        m = {x.name: x for x in clinical_metrics(at, ["polyp"], **options)}[
            "macro_balanced_accuracy"
        ]
        _same(found[BALANCED_ACCURACY], m.value, m.ci_low, m.ci_high, m.undefined_draws)
        assert pc.RECALL not in found
    if group != "C2":
        m = {x.name: x for x in small_finding_metrics(at, thresholds, ["polyp"], **options)}[
            "small_finding_recall"
        ]
        _same(found[SMALL_RECALL], m.value, m.ci_low, m.ci_high, m.undefined_draws)
    if group != "C4":
        kept = pc.in_group(arrays["audit_centres"], group)
        zeros = np.zeros(int(kept.sum()))
        s = MaskAuditResult(
            tuple(arrays["audit_sample_ids"][kept]), tuple(arrays["audit_findings"][kept]),
            arrays["audit_original_yes"][kept], arrays["audit_lesion_flip"][kept],
            arrays["audit_random_flip"][kept], zeros, zeros, zeros,
            clusters=arrays["audit_clusters"][kept],
        ).summary(n_resamples=300, seed=0)  # fmt: skip
        _same(found[MASK_EFFECT], s[MASK_EFFECT], s[f"{MASK_EFFECT}_ci_low"],
              s[f"{MASK_EFFECT}_ci_high"], int(s[f"{MASK_EFFECT}_ci_undefined_draws"]))  # fmt: skip


def test_a_measure_without_its_labels_has_a_reason_and_no_value(tmp_path: Path) -> None:
    """Reading (b) of the amendment of 2026-12-18: C3 has no negatives, so its balanced accuracy
    is not estimable and its recall, small-polyp recall included, is still reported."""
    q1 = cs._settings(_config(tmp_path), external=True).thresholds[0]
    arrays = _model(_base(), 2)
    c3 = _score(arrays, "C3", q1)
    assert c3[BALANCED_ACCURACY]["value"] is None and "ci_low" not in c3[BALANCED_ACCURACY]
    assert c3[BALANCED_ACCURACY]["status"] == "not estimable: no negatives"
    rows = arrays["probe_centres"] == "C3"
    assert c3[pc.RECALL]["value"] == arrays["probe_yes_op"][rows].mean()
    assert c3[pc.RECALL]["ci_low"] <= c3[pc.RECALL]["value"] <= c3[pc.RECALL]["ci_high"]
    assert c3[SMALL_RECALL]["value"] is not None and c3[MASK_EFFECT]["value"] is not None
    assert c3[ACCURACY]["value"] == arrays["probe_yes"][rows].mean()  # itself a recall
    assert _score(arrays, "C2", q1)[SMALL_RECALL]["status"] == "not estimable: no small positives"
    c4 = _score(arrays, "C4", q1)[MASK_EFFECT]
    assert c4["value"] is None and "no positives in the image-reliance subset" in c4["status"]
    negatives = arrays | {"probe_truth": np.zeros(N, dtype=bool)}
    c5 = _score(negatives, "C5", q1)
    assert c5[BALANCED_ACCURACY]["status"] == "not estimable: no positives"
    assert pc.RECALL not in c5


@pytest.mark.parametrize(("negatives", "reported"), [(3, False), (6, True)])
def test_few_negatives_keep_the_value_and_may_lose_the_interval(
    tmp_path: Path, negatives: int, reported: bool
) -> None:
    """More than 1% of the draws without a negative (about e^-3 with three single frames, e^-6
    with six): the value stays, the interval is "not estimable" (amendment of 2026-12-18)."""
    q1 = cs._settings(_config(tmp_path), external=True).thresholds[0]
    base = _base()
    c1 = np.flatnonzero(base["probe_centres"] == "C1")
    base["probe_truth"] = base["probe_truth"].copy()
    base["probe_truth"][c1] = True
    base["probe_truth"][c1[:negatives]] = False
    row = _score(_model(base, 3), "C1", q1, draws=4000)[BALANCED_ACCURACY]
    assert row["value"] is not None and row["undefined_draws"] > 0
    assert (row["undefined_draws"] <= 40) is reported
    assert (row["ci_low"] is not None) is reported
    assert row["status"].startswith("reported" if reported else "not estimable: the measure is")


# ----------------------------------------------------------------------------- the stage


def _tree(tmp_path: Path) -> dict:
    """28 models' outcomes, their committed rows, and the frozen set's counts (two more images
    per group than scored)."""
    config = _config(tmp_path)
    config["paths"]["results_root"] = str(tmp_path / "results")
    config["paths"]["output_root"] = str(tmp_path / "out")
    q1 = cs._settings(config, external=True).thresholds[0]
    base = _base()
    for i, model in enumerate(EXTERNAL_MODELS):
        run, arrays = model.run.context, _model(base, i)
        if i % 2:  # another order of the same probes
            order = np.random.default_rng(i).permutation(N)
            arrays |= {k: v[order] for k, v in arrays.items() if k.startswith("probe_")}
        path = run.run_dir(tmp_path / "out") / cs.EXTERNAL_OUTCOMES_FILE
        path.parent.mkdir(parents=True)
        np.savez_compressed(path, **arrays)
        ready = pc.aligned(arrays, None, "m")
        rows = pc.GroupScorer(ready, None, q1, 0, 0).score(ready, 0.05)
        append_results(
            [{"experiment": run.experiment_tag, "budget": run.budget or "", "seed": run.seed,
              "metric": m, "value": v}
             for m, v in [*((r["metric"], r["value"]) for r in rows), (pc.SCORED_IMAGES, N)]],
            run.run_dir(tmp_path / "results") / "metrics_external.csv",
        )  # fmt: skip
    ready = pc.aligned(base, None, "m")
    frozen = []
    for group in pc.CENTRE_GROUPS:
        counts = pc.GroupScorer(ready, group, q1, 0, 0).counts()
        counts["reliance_subset_positives"] = counts.pop("audited_positives")
        counts["reliance_subset_images"] = 40
        frozen += [
            {"experiment": "DATA", "budget": "", "seed": 0,
             "metric": f"polypgen_external:{name}:{group}", "value": n + 2 * bool(n)}
            for name, n in counts.items()
        ]  # fmt: skip
    append_results(frozen, tmp_path / "results" / "data" / "polypgen_external.csv")
    return config


def _rows(config: dict, name: str) -> list[dict[str, str]]:
    path = Path(config["paths"]["results_root"]) / pc.CENTRES_DIR / name
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_stage_writes_every_model_and_group_and_prints_no_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _tree(tmp_path)
    results = Path(config["paths"]["results_root"])
    before = [f.relative for f in iter_result_files(results)]
    written = pc.run_centres(config, n_resamples=50)
    said = capsys.readouterr().out.splitlines()
    assert said[0] == ("whole set: 112 values of 28 models compared with the committed rows, "
                       "largest difference 0")  # fmt: skip
    assert len(said) == 3 and all(line.startswith("wrote ") for line in said[1:])
    values, groups = _rows(config, pc.VALUES_FILE), _rows(config, pc.GROUPS_FILE)
    # four rows per model and group, and the recall beside C3's
    assert len(values) == 28 * (8 * 4 + 1) and [g["group"] for g in groups] == [*pc.CENTRE_GROUPS]
    keys = {(r["experiment"], r["budget"], r["seed"], r["group"], r["metric"]) for r in values}
    assert len(keys) == len(values)
    by = {g["group"]: g for g in groups}
    assert by["C3"]["negatives"] == "0" and by["C1"]["images"] == "60"
    assert by["C1"]["images_frozen"] == "62" and by["C1"]["subset_images_frozen"] == "42"
    assert int(by["without_C4"]["images"]) == 5 * 60  # no C4 and no unknown centre
    # the summaries, macros and verdicts never see these files
    assert [classify_path(p, results) for p in written] == [None, None]
    assert [f.relative for f in iter_result_files(results)] == before
    again = [p.read_bytes() for p in written]
    assert [p.read_bytes() for p in pc.run_centres(config, n_resamples=50)] == again


def test_the_stage_stops_before_it_writes_on_anything_that_does_not_match(tmp_path: Path) -> None:
    config = _tree(tmp_path)
    out, results = (Path(config["paths"][k]) for k in ("output_root", "results_root"))
    target = results / pc.CENTRES_DIR
    path = EXTERNAL_MODELS[5].run.context.run_dir(out) / cs.EXTERNAL_OUTCOMES_FILE
    good = dict(np.load(path))

    def stops(match: str, error: type[Exception] = ConfigError) -> None:
        with pytest.raises(error, match=match):
            pc.run_centres(config, n_resamples=5)
        assert not target.exists()

    def change(**arrays: np.ndarray) -> None:
        np.savez_compressed(path, **(good | arrays))

    change(probe_yes=~good["probe_yes"])
    stops("do not give the committed rows")
    change(probe_truth=~good["probe_truth"])
    stops("probe_truth differs from the first model's")
    change(probe_centres=np.roll(good["probe_centres"], 1))
    stops("probe_centres differs")
    change(probe_sample_ids=np.array([f"x{i}" for i in range(N)]))
    stops("not the same probes")
    np.savez_compressed(path, **{k: v for k, v in good.items() if k != "audit_centres"})
    stops("lack audit_centres")
    fewer = {k: v[1:] if k.startswith("probe_") else v for k, v in good.items()}
    np.savez_compressed(path, **fewer)
    stops("not the same probes")
    rows = EXTERNAL_MODELS[5].run.context.run_dir(results) / "metrics_external.csv"
    kept = rows.read_text(encoding="utf-8")
    assert f"{pc.SCORED_IMAGES},{N}" in kept
    change()
    rows.write_text(kept.replace(f"{pc.SCORED_IMAGES},{N}", f"{pc.SCORED_IMAGES},{N + 1}"))
    stops("not the images its committed rows were scored on")
    rows.write_text(kept, encoding="utf-8")
    path.unlink()
    stops("nothing was computed", InputNotFound)
    change()
    counts = results / "data" / "polypgen_external.csv"
    text = counts.read_text(encoding="utf-8")
    counts.write_text(text.replace("images:C1,62", "images:C1,59"), encoding="utf-8")
    assert counts.read_text(encoding="utf-8") != text
    stops("group C1: more images scored than in the frozen set")
    counts.write_text(text, encoding="utf-8")
    pc.run_centres(config, n_resamples=5)
    assert target.is_dir()


def test_the_session_runs_it_after_the_registered_results_and_then_its_tables(
    tmp_path: Path,
) -> None:
    steps = [s.argv[0] for s in external_plan(["compare"], None, None, tmp_path).steps]
    assert steps == ["scripts/09_compare_arms.py", "scripts/09_compare_arms.py",
                     "scripts/08_aggregate_results.py", "scripts/polypgen_centres.py",
                     "scripts/08_aggregate_results.py"]  # fmt: skip


# ----------------------------------------------------------------------------- the tables


def test_the_tables_show_seed_0_apart_from_the_seeds_and_name_what_is_not_estimable(
    tmp_path: Path,
) -> None:
    config = _tree(tmp_path)
    results = Path(config["paths"]["results_root"])
    pc.run_centres(config, n_resamples=400)
    text = et.centres_table(results, {0}, "polypgencentres", {("E7", "B2", 1)})
    seeds = et.centres_table(results, {1, 2}, "polypgencentresseeds", {("E7", "B2", 1)})
    assert text.startswith("% GENERATED") and "\\caption{\\polypgencentrescaption}" in text
    assert MISSING not in text.split("\\endfoot")[1] and "nan" not in text
    lines = text.split("\\endfoot\n")[1].splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith("\\multicolumn")]
    assert len(heads) == 8 and len([x for x in lines if x.count(" & ") == 5]) == 8 * 22
    c3 = lines[heads[2]]
    assert "\\textbf{C3}: 60 images (60 positive, 0 negative)" in c3 and "subset: 42 images" in c3
    assert ("Not estimable: balanced accuracy (no negatives), so its column gives the recall at "
            "the same threshold") in c3  # fmt: skip
    values = {(r["experiment"], r["budget"], r["seed"], r["group"], r["metric"]): r
              for r in _rows(config, pc.VALUES_FILE)}  # fmt: skip
    e2 = next(x for x in lines[heads[2] :] if x.startswith("none & E2 &")).split(" & ")
    recall = float(values[("E2", "", "0", "C3", pc.RECALL)]["value"])
    assert e2[3].startswith(f"recall {recall:.3f} [")
    # C1's single negative: the value stays, its interval is not estimable
    c1 = next(x for x in lines[heads[0] :] if x.startswith("none & E2 &")).split(" & ")
    shown = float(values[("E2", "", "0", "C1", BALANCED_ACCURACY)]["value"])
    assert c1[3] == f"{shown:.3f} [not estimable]"
    c2 = next(x for x in lines[heads[1] :] if x.startswith("none & E2 &")).split(" & ")
    assert c2[4] == "not estimable" and "small-finding recall (no small positives)" in lines[1 + 23]
    assert "Centre unknown" in text and "Without C4" in text
    # seeds: three arms, seeds 1 and 2, in their own table; the dagger marks its own run
    body = [x for x in seeds.split("\\endfoot\n")[1].splitlines() if x.count(" & ") == 5]
    assert len(body) == 8 * 6 and sum("$^\\dagger$, 1 &" in x for x in body) == 8
    assert "dagger" not in text and ", 1 &" not in text
    assert {x.split(" & ")[1] for x in body} == {
        "E2, 1", "E2, 2", "E5:magnitude, 1", "E5:magnitude, 2", "E7$^\\dagger$, 1", "E7, 2",
    }  # fmt: skip


def test_the_tables_wait_for_the_session_and_the_paper_says_exploratory(tmp_path: Path) -> None:
    for seeds, name in (({0}, "polypgencentres"), ({1, 2}, "polypgencentresseeds")):
        text = et.centres_table(tmp_path, seeds, name)
        assert text.split("\\endfoot\n")[1].splitlines()[0] == " & ".join([MISSING] * 6) + " \\\\"
    paper = Path(__file__).resolve().parents[1] / "paper" / "old"
    appendix = (paper / "sections" / "appendix.tex").read_text(encoding="utf-8")
    for name in ("polypgencentres", "polypgencentresseeds"):
        caption = appendix.split(f"\\newcommand{{\\{name}caption}}{{")[1]
        assert caption.startswith("Exploratory, not pre-registered:")
    assert "\\usepackage{longtable}" in (paper / "main.tex").read_text(encoding="utf-8")
    assert len(MAIN_METRICS) == 4
