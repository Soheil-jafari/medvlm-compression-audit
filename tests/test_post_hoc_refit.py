"""Analysis D (amendment of 2026-12-30) on made-up outcomes: the splits, the two rules, the fixed
readings, the gate against analysis C, and what the part writes and prints."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_fbr_followup_intervals import _config
from test_post_hoc_analysis import _committed, _write_rows

from medcompress.config import ConfigError
from medcompress.data.polypgen import (
    FROZEN_RECORD,
    SET_FIELDS,
    SET_FILE,
    sample_id_of,
    sequence_of,
    set_digest,
)
from medcompress.evaluation import compare_stage as cs
from medcompress.evaluation import post_hoc_analysis as pa
from medcompress.evaluation import post_hoc_refit as pr
from medcompress.evaluation import post_hoc_tables as pt
from medcompress.evaluation.polypgen_centres import committed_values
from medcompress.evaluation.probe_suites import ProbeOutcomes, fit_thresholds
from medcompress.evaluation.report import BALANCED_ACCURACY
from medcompress.evaluation.runner import EXTERNAL_SPLIT
from medcompress.inputs import InputNotFound

REPO = Path(__file__).resolve().parents[1]
SHIPPED_AT = 0.2
"""The polyp threshold of ``test_post_hoc_analysis._committed``."""


def _set_rows(singles: int = 900, folders: int = 6, frames: int = 80) -> list[dict]:
    """A made-up frozen set: single frames, and ``folders`` numbers with a folder of polyps and a
    ``_neg`` folder without one."""
    rng = np.random.default_rng(3)
    paths = [(f"single/C1/f{i}.jpg", rng.random() < 0.7) for i in range(singles)]
    for k in range(1, folders + 1):
        paths += [(f"positive/seq{k}/f{i}.jpg", rng.random() < 0.9) for i in range(frames)]
        paths += [(f"negative/seq{k}_neg/f{i}.jpg", False) for i in range(frames)]
    rows = []
    for path, present in paths:
        sequence = sequence_of(path) or ""
        area = float(rng.uniform(0.001, 0.03)) if present else 0.0
        rows.append({"sample_id": sample_id_of(path), "image": path, "mask": "", "centre": "C1",
                     "sequence": sequence, "area": area, "present": bool(present),
                     "cluster": path.rsplit("/", 1)[0] if sequence else path,
                     "reliance": False})  # fmt: skip
    return rows


def _arrays(rows: list[dict], seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(100 + seed)
    truth = np.array([r["present"] for r in rows])
    margin = np.where(truth, 1.0, -0.6) + rng.normal(size=len(rows)) + 0.1 * (seed % 5)
    ids = np.array([r["sample_id"] for r in rows])
    clusters = np.array([sample_id_of(r["cluster"]) for r in rows])
    audited = np.flatnonzero(truth)[:40]
    return {
        "probe_sample_ids": ids, "probe_findings": np.full(len(rows), "polyp"),
        "probe_truth": truth, "probe_yes": margin > 0, "probe_yes_op": margin > SHIPPED_AT,
        "probe_margin": margin, "probe_has_mask": truth, "probe_clusters": clusters,
        "probe_area": np.where(truth, [r["area"] for r in rows], np.nan),
        "audit_sample_ids": ids[audited], "audit_findings": np.full(len(audited), "polyp"),
        "audit_original_yes": margin[audited] > 0, "audit_clusters": clusters[audited],
        "audit_lesion_flip": rng.random(len(audited)) < 0.4,
        "audit_random_flip": rng.random(len(audited)) < 0.1,
    }  # fmt: skip


def _write_set(folder: Path, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / SET_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(SET_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def _tree(root: Path) -> tuple[dict, Path, list[dict]]:
    """The ten models' outcomes, their committed rows, the frozen set, and C(ii)'s values by C's
    own code."""
    config = _config(root)
    results, inputs = root / "results", root / "inputs"
    config["paths"]["results_root"] = str(results)
    settings = cs._settings(config, external=True)
    rows = _set_rows()
    _write_set(inputs / "set", rows)
    record = results / FROZEN_RECORD
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"digest": set_digest(rows), "images": len(rows)}))
    kept, files = rows[7:], {}  # a few images are dropped before scoring
    for i, source in enumerate(pr.refit_sources()):
        arrays = _arrays(kept, i)
        path = files[source.name] = inputs / f"d{i}" / source.relative(EXTERNAL_SPLIT)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        _write_rows(source.rows(results, EXTERNAL_SPLIT), _committed(arrays, settings))
    test = pa.Test(EXTERNAL_SPLIT, files, settings)
    test.score((pa.MATCHED_RECALL,), 2)
    target = pa.values_path(results, "cautious")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, pa.COLUMNS)
        writer.writeheader()
        writer.writerows(test.value(name, pa.MATCHED_RECALL) for name in test.names)
    return config, inputs, rows


def _data(margin: np.ndarray, neg: np.ndarray, small: np.ndarray | None = None,
          units: np.ndarray | None = None) -> pr.Data:  # fmt: skip
    units = np.array([f"u{i:05d}" for i in range(len(neg))]) if units is None else units
    unit, group = pr.group_units(units, neg)
    return pr.Data(tuple(f"m{i}" for i in range(len(margin))), margin, margin > SHIPPED_AT, neg,
                   ~neg if small is None else small, unit, group)  # fmt: skip


def _made_up(models: int = 3, seed: int = 0, n: int = 3000) -> pr.Data:
    """Single frames and sequences of 2 to 60 frames, with ties in the scores."""
    rng = np.random.default_rng(seed)
    neg = rng.random(n) < 0.55
    margin = np.round(rng.normal(size=(models, n)) + np.where(neg, -0.5, 0.8), 2)
    units = np.array([f"u{i:05d}" for i in range(n)])
    at = n // 3
    while at < n:
        size = int(rng.integers(2, 60))
        units[at : at + size] = f"s{at:05d}"
        at += size
    return _data(margin, neg, ~neg & (rng.random(n) < 0.5), units)


# ------------------------------------------------------------------ the splits


def test_no_unit_is_in_both_halves_and_the_strata_are_halved() -> None:
    data = _made_up()
    sizes = {g: int((data.group == g).sum()) for g in range(4)}
    assert min(sizes.values()) > 0
    extra = {g: [] for g in range(4)}
    for first, half in pr.splits(data, 60):
        a, b = set(data.unit[first].tolist()), set(data.unit[half].tolist())
        assert not a & b and len(a | b) == len(data.group)
        assert sorted([*first.tolist(), *half.tolist()]) == list(range(len(data.neg)))
        for g, size in sizes.items():
            extra[g].append(sum(data.group[u] == g for u in a) - size // 2)
    for g, size in sizes.items():  # chance gives the odd unit to either half
        assert set(extra[g]) == ({0, 1} if size % 2 else {0}), g


def test_the_splits_do_not_depend_on_a_model_and_the_draws_are_nested() -> None:
    one, other = _made_up(2, seed=1), _made_up(2, seed=1)
    other = replace(other, margin=other.margin[::-1] * 3, shipped=~other.shipped)
    for (a, b), (c, d) in zip(pr.splits(one, 5), pr.splits(other, 5), strict=True):
        assert np.array_equal(a, c) and np.array_equal(b, d)
    # every model of one split is given the same images, and a smaller draw is part of a larger
    seen = []
    real = pr.new_thresholds
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pr, "new_thresholds", lambda *a: seen.append(a[1]) or real(*a))
        pr.run_splits(one, 1)
    draws = seen[: len(pr.SIZES)]
    assert [len(d) for d in draws[:-1]] == [64, 128, 256, 512]
    for small, large in zip(draws, draws[1:], strict=False):
        assert np.array_equal(large[: len(small)], small) and len(large) > len(small)


def test_the_new_threshold_does_not_see_the_measuring_half() -> None:
    """Other scores and labels there change the upper reference, never the set thresholds."""
    data = _made_up()
    first, half = next(iter(pr.splits(data, 1)))
    margin, neg = data.margin.copy(), data.neg.copy()
    margin[:, half] = margin[:, half][:, ::-1] + 1.0
    neg[half] = neg[half][::-1]
    changed = replace(data, margin=margin, neg=neg, shipped=margin > SHIPPED_AT)
    for rule in pr.RULES:
        for n in (64, 512, len(first)):
            assert np.array_equal(pr.new_thresholds(data, first[:n], rule),
                                  pr.new_thresholds(changed, first[:n], rule))  # fmt: skip
        assert not np.array_equal(pr.new_thresholds(data, half, rule),
                                  pr.new_thresholds(changed, half, rule))  # fmt: skip


def test_a_pair_of_folders_is_one_unit_and_a_sequence_has_more_than_one_image() -> None:
    clusters = np.array(["a", "b", "b", "c", "c", "d", "e"])
    sequence = {"a": "", "b": "seq1", "c": "seq1", "d": "seq2", "e": ""}
    units = pr.units_of(clusters, sequence)
    assert units.tolist() == ["a", "seq1", "seq1", "seq1", "seq1", "seq2", "e"]
    neg = np.array([True, False, False, True, True, False, False])
    _, group = pr.group_units(units, neg)  # a, e, seq1, seq2: one image left counts as single
    assert group.tolist() == [1, 0, 3, 0]
    with pytest.raises(ConfigError, match="frozen set does not"):
        pr.units_of(np.array(["z"]), sequence)


# ------------------------------------------------------------------ the rules


def test_the_two_rules_are_cs_and_the_registered_one() -> None:
    data = _made_up(4)
    images = next(iter(pr.splits(data, 1)))[0][:256]
    weights = np.zeros((1, len(data.neg)))
    weights[0, images] = 1.0
    match, registered = (pr.new_thresholds(data, images, r) for r in pr.RULES)
    for j in range(4):
        recall, spec = pa.matched_recall(weights, data.margin[j], data.neg, data.small,
                                         ~data.shipped[0])  # fmt: skip
        found = pr.measure(data, images, data.margin[:, images] > match[:, None])[j]
        assert found[0] == pytest.approx(recall[0]) and found[1] == pytest.approx(spec[0])
        n = len(images)
        out = ProbeOutcomes(tuple(map(str, images)), ("polyp",) * n, ~data.neg[images],
                            data.shipped[j, images], data.margin[j, images], np.full(n, np.nan),
                            np.zeros(n, dtype=bool))  # fmt: skip
        assert registered[j] == fit_thresholds(out, ["polyp"])["polyp"]


def test_every_threshold_and_measure_equals_a_count_by_hand() -> None:
    """Image by image, on scores with ties: "yes" is a score above the threshold."""
    data = _made_up(2)
    values, _ = pr.run_splits(data, 3)
    for i, (first, half) in enumerate(pr.splits(data, 3)):
        for (rule, kind, n), found in values.items():
            chosen = half if kind == pr.UPPER else first if n == pr.ALL else first[:n]
            for j in range(2):
                yes = {k: bool(data.shipped[j, k]) for k in half}
                if kind != pr.SHIPPED:
                    negatives = [k for k in chosen if data.neg[k]]
                    scores = sorted(data.margin[j, k] for k in negatives)
                    target = 0.95
                    if rule == pr.MATCH:
                        target = sum(not data.shipped[0, k] for k in negatives) / len(negatives)
                    limit = next(s for s in scores if sum(x <= s for x in scores)
                                 >= target * len(scores) - 1e-9)  # fmt: skip
                    yes = {k: data.margin[j, k] > limit for k in half}
                small = [yes[k] for k in half if data.small[k]]
                neg = [not yes[k] for k in half if data.neg[k]]
                pos = [yes[k] for k in half if not data.neg[k]]
                recall, specificity = sum(small) / len(small), sum(neg) / len(neg)
                balanced = (sum(pos) / len(pos) + specificity) / 2
                assert found[i, j] == pytest.approx([recall, specificity, balanced])


def test_models_with_the_same_scores_differ_by_exactly_zero_e2_too() -> None:
    data = _made_up(1)
    data = replace(data, names=("E2", "copy"), margin=np.repeat(data.margin, 2, axis=0),
                   shipped=np.repeat(data.shipped, 2, axis=0))  # fmt: skip
    values, _ = pr.run_splits(data, 20)
    for key, found in values.items():
        assert np.array_equal(found[:, 0], found[:, 1]), key


def test_a_constant_added_to_the_scores_costs_no_recall_under_the_match_rule() -> None:
    data = _made_up(1)
    margin = np.concatenate([data.margin, data.margin + 5.0])
    data = replace(data, names=("E2", "shifted"), margin=margin, shipped=margin > SHIPPED_AT)
    values, _ = pr.run_splits(data, 20)
    assert (values["", pr.SHIPPED, None][:, 0, 1] > values["", pr.SHIPPED, None][:, 1, 1]).all()
    for (rule, _, _), found in values.items():
        if rule == pr.MATCH:
            assert (found[:, 1, 0] >= found[:, 0, 0]).all()


def test_a_draw_without_a_negative_is_counted_and_left_out() -> None:
    n = 2400
    neg = np.zeros(n, dtype=bool)
    neg[:40] = True  # few enough that some draws of 64 hold none
    margin = np.random.default_rng(0).normal(size=(2, n))
    data = _data(margin, neg)
    values, images = pr.run_splits(data, 80)
    lost = {k: int(np.isnan(v[:, 0, 0]).sum()) for k, v in values.items()}
    assert 0 < lost[pr.MATCH, pr.SET, 64] < 80 and lost[pr.MATCH, pr.SET, pr.ALL] == 0
    assert lost["", pr.SHIPPED, None] == lost[pr.MATCH, pr.UPPER, None] == 0
    rows = pr.refit_rows(data, values, images, {})
    row = next(r for r in rows if (r["kind"], r.get("rule"), r.get("n"), r["metric"])
               == ("value", pr.MATCH, 64, pa.SPECIFICITY))  # fmt: skip
    assert row["undefined_draws"] == lost[pr.MATCH, pr.SET, 64]
    assert row["draws"] == 80 - row["undefined_draws"]
    nothing = replace(data, small=np.zeros(n, dtype=bool))  # no small polyp anywhere
    assert np.isnan(pr.run_splits(nothing, 3)[0]["", pr.SHIPPED, None]).all()


# ------------------------------------------------------------------ the fixed readings


def test_the_smallest_n_passes_with_every_larger_one() -> None:
    assert pr.smallest_n([True] * 5) == 64
    assert pr.smallest_n([True, False, True, True, True]) == 256
    assert pr.smallest_n([False] * 4 + [True]) == pr.ALL
    assert pr.smallest_n([True] * 4 + [False]) is None


@pytest.mark.parametrize(
    ("recall", "specificity", "far", "enough", "reliable"),
    [
        (0.580, 0.80, 0, 1, 1),  # 0.02 below the upper reference: still enough
        (0.579, 0.80, 0, 0, 0),
        (0.90, 0.80, 0, 1, 1),  # above it: one direction only
        (0.90, 0.77, 0, 0, 0),  # a gain that costs specificity
        (0.60, 0.95, 0, 1, 1),
        (0.60, 0.80, 10, 1, 1),  # 10 % of the draws far below: still reliable
        (0.60, 0.80, 11, 1, 0),
    ],
)
def test_the_readings_are_the_entrys(
    recall: float, specificity: float, far: int, enough: int, reliable: int
) -> None:
    names = ("E2", "E7@B2")
    top = np.tile([0.60, 0.80, 0.70], (100, 2, 1))
    mine = top.copy()
    mine[:, 1, :2] = recall, specificity
    mine[:far, 1, 0] = 0.54  # more than 0.05 below 0.60
    values = {(pr.MATCH, pr.SET, n): mine for n in pr.SIZES} | {(pr.MATCH, pr.UPPER, None): top}
    rows = pr.reading_rows(values, names)
    at = {r["metric"]: r["value"] for r in rows if r["kind"] == "reading" and r["n"] == 64}
    assert at == {pr.AVERAGE: enough, pr.RELIABLE: reliable}
    arms = {r["metric"]: r["value"] for r in rows if r["kind"] == "arms"}
    assert arms == {pr.AVERAGE: enough, pr.RELIABLE: reliable}
    share = next(r["value"] for r in rows if r["metric"] == pr.SHARE_RECALL)
    assert share == pytest.approx(far / 100)


def test_each_reading_uses_its_own_reference() -> None:
    """The recall is read against the model's own upper reference, the specificity against E2's
    with its threshold set on the same n images."""
    same_n = np.tile([[0.90, 0.80, 0.85], [0.60, 0.80, 0.70]], (50, 1, 1))
    top = np.tile([[0.30, 0.99, 0.65], [0.60, 0.99, 0.80]], (50, 1, 1))
    for recall, specificity, enough in ((0.60, 0.80, 1), (0.50, 0.80, 0), (0.60, 0.70, 0)):
        mine = same_n.copy()
        mine[:, 1, :2] = recall, specificity
        values = {(pr.MATCH, pr.SET, n): mine for n in pr.SIZES} | {(pr.MATCH, pr.UPPER, None): top}
        rows = pr.reading_rows(values, ("E2", "E7@B2"))
        found = [r["value"] for r in rows if (r["kind"], r["metric"]) == ("reading", pr.AVERAGE)]
        assert found == [enough] * len(pr.SIZES)


# ------------------------------------------------------------------ the part


def test_the_part_reproduces_c_and_writes_names_and_counts_only(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    config, inputs, rows = _tree(tmp_path)
    kwargs = {"part": "refit", "outcomes": [inputs], "n_resamples": 25}
    path = pa.run_part(config, tables_dir=tmp_path / "t", **kwargs)
    said = capsys.readouterr().out
    assert "refit external_test: 10 of 10 models equal their committed rows" in said
    assert "refit: 10 of 10 models give C(ii)'s committed recall" in said
    assert "refit: joined pairs: 6" in said and "refit: sequences with negative: 6" in said
    assert "refit: registered clusters: 905" in said  # 893 single frames kept, 12 folders
    assert all(line.startswith("refit") for line in said.splitlines())
    assert not re.search(r"0\.\d|pg-|seq\d|\.jpg", said)
    with path.open(encoding="utf-8", newline="") as handle:
        found = list(csv.DictReader(handle))
    text = path.read_text(encoding="utf-8")
    table = (tmp_path / "t" / "post_hoc_refit.tex").read_text(encoding="utf-8")
    for written in (text, table):
        assert not re.search(r"pg-|seq\d|\.jpg", written)
    values = [r for r in found if r["kind"] == "value"]
    assert len(values) == 10 * 3 * (1 + 2 * 6)  # models, measures, thresholds
    assert len([r for r in found if r["kind"] == "difference"]) == 9 * 3 * 13
    assert len([r for r in found if r["kind"] == "smallest_n"]) == 9 * 2
    for r in values:
        assert float(r["low"]) <= float(r["value"]) <= float(r["high"]) and r["draws"] == "25"
    assert table.count("\\begin{longtable}") == 3 and "not a confidence interval" in table
    assert "PolypGen holds polyps only" in table and "30 December 2026" in table
    first = path.read_bytes()
    before = table
    pa.run_part(config, tables_dir=tmp_path / "t", **kwargs)
    assert path.read_bytes() == first  # the same splits
    pt.write_table(tmp_path / "results", tmp_path / "again", "refit")
    assert (tmp_path / "again" / "post_hoc_refit.tex").read_text(encoding="utf-8") == before


def test_the_row_order_of_a_file_does_not_matter(tmp_path: Path) -> None:
    config, inputs, _ = _tree(tmp_path)
    kwargs = {"part": "refit", "outcomes": [inputs], "n_resamples": 4}
    first = pa.run_part(config, tables_dir=tmp_path / "t", **kwargs).read_bytes()
    path = next(inputs.rglob(pr.refit_sources()[0].relative(EXTERNAL_SPLIT)))
    arrays = dict(np.load(path))
    order = np.random.default_rng(0).permutation(len(arrays["probe_margin"]))
    np.savez_compressed(path, **{k: v[order] if k.startswith("probe") else v
                                 for k, v in arrays.items()})  # fmt: skip
    assert pa.run_part(config, tables_dir=tmp_path / "t", **kwargs).read_bytes() == first


def test_the_part_stops_before_writing_when_an_input_is_wrong(tmp_path: Path) -> None:
    config, inputs, rows = _tree(tmp_path)
    kwargs = {"part": "refit", "outcomes": [inputs], "tables_dir": tmp_path / "t",
              "n_resamples": 2}  # fmt: skip
    cautious = pa.values_path(tmp_path / "results", "cautious")
    good = cautious.read_text(encoding="utf-8")
    lines = good.splitlines()
    lines[4] = lines[4].replace(",0.", ",0.0", 1)
    cautious.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="does not give C") as stop:
        pa.run_part(config, **kwargs)
    assert not re.search(r"\d\.\d", str(stop.value))
    cautious.write_text(good, encoding="utf-8")
    _write_set(inputs / "set", rows[1:])
    with pytest.raises(ConfigError, match="not the frozen one"):
        pa.run_part(config, **kwargs)
    (inputs / "set" / SET_FILE).unlink()
    with pytest.raises(InputNotFound, match="polypgen-external-set"):
        pa.run_part(config, **kwargs)
    assert not pa.values_path(tmp_path / "results", "refit").exists()


def test_the_models_are_the_entrys_and_their_inputs_are_committed() -> None:
    names = [s.name for s in pr.refit_sources()]
    assert names[0] == "E2" and set(names) == {
        "E2", "E3:w8", "E3:w4", "E5:magnitude@B2", "E5:activation@B2", "E5:taylor@B2", "E5R@B2",
        "E6@B2", "E7@B2", "E7U@B2",
    }  # fmt: skip
    assert len(names) == 10 and len(pr.pruning_arms()) == 7
    assert all(s.post_hoc is None and s.run.seed == 0 for s in pr.refit_sources())
    results = REPO / "results"
    with pa.values_path(results, "cautious").open(encoding="utf-8", newline="") as handle:
        there = {r["model"] for r in csv.DictReader(handle)
                 if (r["test"], r["metric"]) == (EXTERNAL_SPLIT, pa.MATCHED_RECALL)}  # fmt: skip
    assert set(names) <= there
    for source in pr.refit_sources():
        found = committed_values(source.rows(results, EXTERNAL_SPLIT))
        assert {pa.SMALL_RECALL, pa.SPECIFICITY, BALANCED_ACCURACY} <= set(found)
