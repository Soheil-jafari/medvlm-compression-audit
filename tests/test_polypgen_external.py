"""PolypGen part B (RC-X2, decision of 2026-12-13): the frozen set, its scoring as the split
``external_test``, the sequence clusters, the comparisons, the per-test verdicts and the scoring
card RC-X2S. Synthetic images only."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from eval_fixtures import TEMPLATE, eval_config, write_dataset
from PIL import Image
from test_evaluation_runner import Detector

from medcompress.config import ConfigError, RunContext
from medcompress.data import polypgen as pg
from medcompress.utils.io import append_results

REPO = Path(__file__).resolve().parents[1]
SIDE = 48


def _frame(path: Path, mask: Path | None, width: int, seed: int) -> None:
    """A frame with a bright blob of ``width`` pixels (0: none) and, if given, its mask."""
    rng = np.random.default_rng(seed)
    array = rng.integers(20, 120, (SIDE, SIDE, 3), dtype=np.uint8)
    binary = np.zeros((SIDE, SIDE), dtype=np.uint8)
    if width:
        array[10:16, 10 : 10 + width] = 255
        binary[10:16, 10 : 10 + width] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    if mask is not None:
        mask.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(binary).save(mask)


def _tree(root: Path) -> None:
    """Single frames of C1 and C4 (positives and negatives), a 3-frame sequence of C2, a
    negative-only sequence and one unlabelled image."""
    for k in range(4):
        width = 4 + 4 * k if k % 2 == 0 else 0
        _frame(root / "data_C1" / "images_C1" / f"a{k}.png",
               root / "data_C1" / "masks_C1" / f"a{k}_mask.png", width, k)  # fmt: skip
        _frame(root / "data_C4" / "images_C4" / f"b{k}.png",
               root / "data_C4" / "masks_C4" / f"b{k}_mask.png", width, 10 + k)  # fmt: skip
    seq = root / "sequenceData" / "positive" / "seq7"
    for k in range(3):
        _frame(seq / "images_seq7_C2" / f"f{k}.png", seq / "masks_seq7_C2" / f"f{k}_mask.png",
               12, 20 + k)  # fmt: skip
    for k in range(2):
        _frame(root / "sequenceData" / "negativeOnly" / "seq3_neg" / f"n{k}.png", None, 0, 30 + k)
    _frame(root / "data_C5" / "images_C5" / "orphan.png", None, 0, 40)  # unlabelled


def _frozen(tmp_path: Path, removed: set[str] = frozenset()) -> tuple[Path, list[dict]]:
    root = tmp_path / "polypgen"
    _tree(root)
    items = pg.scan(root)
    areas = {i.image: pg.polyp_area(root, i) for i in items if i.labelled}
    return root, pg.freeze_rows(items, areas, removed)


def _config(tmp_path: Path, root: Path, rows: list[dict]) -> dict:
    config = eval_config(tmp_path, split="external_test")
    (tmp_path / "weights.yaml").write_text(
        yaml.safe_dump({"preregistration": {"frozen_on": "2026-11-01"}})
    )
    private = tmp_path / "private_set"
    pg.write_set(private, rows)
    pg.write_record(config["paths"]["results_root"], rows)
    config["paths"]["external_root"] = str(root)
    config["paths"]["external_set"] = str(private)
    return config


def _operating_point(config: dict, run: RunContext, root: Path | None = None) -> None:
    row = {"experiment": run.experiment_tag, "budget": run.budget or "", "seed": run.seed,
           "metric": "op_threshold:polyp", "value": 0.5}  # fmt: skip
    base = Path(root or config["paths"]["results_root"])
    append_results([row], run.run_dir(base) / "metrics.csv")


# ------------------------------------------------------------------ the frozen set


def test_the_frozen_set_has_hashed_ids_clusters_and_no_unlabelled_or_removed_image(
    tmp_path: Path,
) -> None:
    root, rows = _frozen(tmp_path)
    assert len(rows) == 4 + 4 + 3 + 2  # the unlabelled image is left out
    assert all(r["sample_id"].startswith("pg-") and ":" not in r["sample_id"] for r in rows)
    assert all("/" not in r["sample_id"] and ".png" not in r["sample_id"] for r in rows)
    seq = [r for r in rows if r["sequence"]]
    assert len({r["cluster"] for r in seq if r["present"]}) == 1  # one sequence, one cluster
    singles = [r for r in rows if r["centre"] == "C1"]
    assert len({r["cluster"] for r in singles}) == len(singles)  # a single frame: its own
    assert sum(r["present"] for r in rows) == 2 + 2 + 3
    assert all(r["mask"] == "" for r in rows if not r["present"])
    removed = {rows[0]["image"]}
    _, fewer = _frozen(tmp_path / "again", removed)
    assert len(fewer) == len(rows) - 1 and rows[0]["sample_id"] not in {
        r["sample_id"] for r in fewer
    }


def test_the_digest_ignores_the_order_and_sees_any_change(tmp_path: Path) -> None:
    _, rows = _frozen(tmp_path)
    digest = pg.set_digest(rows)
    assert pg.set_digest(list(reversed(rows))) == digest
    changed = [dict(rows[0], present=not rows[0]["present"]), *rows[1:]]
    assert pg.set_digest(changed) != digest
    record = pg.write_record(tmp_path / "results", rows)
    text = record.read_text(encoding="utf-8")
    assert ".png" not in text and "data_C" not in text  # digest and size only
    subset = {"digest": pg.subset_digest(rows), "images": len(rows)}  # 13 <= 1,000: all
    centres = {
        "branch": "no map (item 2)",
        "map": None,
        "unknown_centre": {"images": 2, "clusters": 1},
    }  # seq3_neg (2026-12-18)
    assert json.loads(text) == {
        "digest": digest, "images": len(rows), "positives": 7, "reliance_subset": subset,
        "centres": centres,
    }  # fmt: skip


def test_the_scoring_stops_on_a_set_that_is_not_the_frozen_one(tmp_path: Path) -> None:
    root, rows = _frozen(tmp_path)
    config = _config(tmp_path, root, rows)
    assert len(pg.load_external(config)) == len(rows)
    pg.write_set(config["paths"]["external_set"], rows[1:])  # one image fewer
    with pytest.raises(ConfigError, match="not the frozen one"):
        pg.load_external(config)
    (Path(config["paths"]["results_root"]) / pg.FROZEN_RECORD).unlink()
    with pytest.raises(ConfigError, match="no committed record"):
        pg.load_external(config)
    del config["paths"]["external_set"]
    with pytest.raises(ConfigError, match="paths.external_set"):
        pg.load_external(config)


def test_the_freeze_command_writes_counts_and_the_record_but_keeps_the_set_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, rows = _frozen(tmp_path)
    monkeypatch.setattr(pg, "MAX_UNLABELLED_SHARE", 0.1)  # 1 of 14 here; the rule's test: below
    private, results = tmp_path / "private", tmp_path / "results"
    private.mkdir()
    spec = importlib.util.spec_from_file_location("polypgen_cli", REPO / "scripts" / "polypgen.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    argv = ["freeze", "--root", str(root), "--private-dir", str(private),
            "--results-root", str(results)]  # fmt: skip
    assert cli.main(argv) == 5  # overlap's private list first
    (private / "polypgen_removed.json").write_text(json.dumps([rows[0]["image"]]))
    assert cli.main(argv) == 0  # seq3_neg has no centre: recorded, not a stop (2026-12-18)
    counts = pd.read_csv(results / "data" / "polypgen_external.csv")
    values = dict(zip(counts["metric"], counts["value"], strict=True))
    assert values["polypgen_external:images"] == len(rows) - 1
    assert values["polypgen_external:images:C4"] == 4
    assert values["polypgen_external:images:unknown"] == 2  # seq3_neg's two frames
    # without C4: C4 and the images of unknown centre left out, as the sensitivity analysis
    for name in ("images", "positives", "negatives", "small_positives", "clusters"):
        prefix = f"polypgen_external:{name}:C"
        known = sum(v for k, v in values.items() if k.startswith(prefix) and k[-3:] != ":C4")
        assert values[f"polypgen_external:{name}:without_C4"] == known
    assert values["polypgen_external:images:without_C4"] == len(rows) - 1 - 4 - 2
    assert values["polypgen_external:removed_by_filter"] == 1
    assert values["polypgen_external:unlabelled_left_out"] == 1
    committed = (results / "data" / "polypgen_external.csv").read_text() + (
        results / pg.FROZEN_RECORD
    ).read_text()
    orphan = pg.sample_id_of("data_C5/images_C5/orphan.png")
    record = json.loads((results / pg.FROZEN_RECORD).read_text())
    assert record["unlabelled_left_out"] == {"images": 1, "ids": [orphan], "orphan_masks": 0}
    assert ".png" not in committed  # no file name; the one id: the image left out, hashed
    assert committed.count("pg-") == 1 and orphan in committed
    assert len(pg.read_set(private)) == len(rows) - 1


# ------------------------------------------------------------------ the scoring


def test_the_external_split_scores_polyp_with_its_suites_and_sequence_clusters(
    tmp_path: Path,
) -> None:
    root, rows = _frozen(tmp_path)
    config = _config(tmp_path, root, rows)
    run = RunContext("E2", seed=0)
    from medcompress.evaluation.runner import resolve_settings, run_evaluation

    settings = resolve_settings(config)
    assert settings.findings == ("polyp",)
    assert set(settings.suites) == {"clinical", "small_findings", "image_reliance", "calibration"}
    with pytest.raises(ConfigError, match="validation operating point"):
        run_evaluation(config, run, model=Detector(min_pixels=20))
    _operating_point(config, run)
    run_evaluation(config, run, model=Detector(min_pixels=20))
    folder = run.run_dir(config["paths"]["results_root"])
    table = pd.read_csv(folder / "metrics_external.csv").set_index("metric")["value"]
    assert table["n_probes_scored"] == len(rows)
    assert "exact_match" not in table and "sensitivity:polyp" in table
    assert table["reliance_subset_images"] == len(rows)  # 1,000 or fewer: every image
    assert not (folder / "metrics_test.csv").exists()
    out = np.load(run.run_dir(config["paths"]["output_root"]) / "outcomes_external.npz")
    assert all(s.startswith("pg-") for s in out["probe_sample_ids"])
    by_id = {r["sample_id"]: r for r in rows}
    clusters = [pg.sample_id_of(by_id[s]["cluster"]) for s in out["probe_sample_ids"]]
    assert clusters == list(out["probe_clusters"])  # hashed: no path in the outcomes
    # seq7's 3 frames are one cluster, the negative-only sequence's 2 frames another
    assert len(set(out["probe_clusters"])) == len(rows) - 2 - 1
    for name in out.files:
        if out[name].dtype.kind == "U":
            assert not any("/" in str(v) or ".png" in str(v) for v in out[name]), name
    assert [by_id[s]["centre"] for s in out["audit_sample_ids"]] == list(out["audit_centres"])
    assert len(out["audit_clusters"]) == sum(r["present"] for r in rows)
    # its hand-off, as the card exports it, is PolypGen outcomes for the sharing guard, never
    # PolypGen data (2026-12-20: shared with the authors' accounts only)
    from medcompress.cards import Run
    from medcompress.external_models import handoff_name
    from medcompress.handoffs import handoff_items
    from medcompress.utils import kaggle_dataset as kd
    from medcompress.utils.bundles import export_handoff

    handoff = tmp_path / "handoff"
    export_handoff(config, handoff_items("outcomes", config, run),
                   handoff / handoff_name(Run("E2", 0)), kind="outcomes", meta={})  # fmt: skip
    files = kd.source_files([handoff])
    assert any(f.rel.endswith("outcomes_external.npz") for f in files)
    assert kd.polypgen_kind("e2-s0-external", files) == "outcomes"


class Counting(Detector):
    """The detector, counting the images it is asked to score (the time formula's passes)."""

    def __init__(self, min_pixels: int) -> None:
        super().__init__(min_pixels)
        self.scored = 0

    def score_yes_no(self, images, questions):  # noqa: ANN001, ANN201
        self.scored += len(images)
        return super().score_yes_no(images, questions)


def test_one_model_does_4n_plus_3p_passes_and_every_interval_draws_sequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medcompress.evaluation import statistics
    from medcompress.evaluation.aggregate import validate_results_tree
    from medcompress.evaluation.runner import run_evaluation
    from medcompress.external_models import scoring_seconds

    root, rows = _frozen(tmp_path)
    config = _config(tmp_path, root, rows)
    run = RunContext("E2", seed=0)
    _operating_point(config, run)
    seen: list[object] = []
    original = statistics.resample_indices

    def spy(n, n_resamples, seed, clusters=None):  # noqa: ANN001, ANN202
        seen.append(None if clusters is None else np.asarray(clusters).copy())
        return original(n, n_resamples, seed, clusters)

    monkeypatch.setattr(statistics, "resample_indices", spy)
    model = Counting(min_pixels=20)
    run_evaluation(config, run, model=model)
    n, p = len(rows), sum(r["present"] for r in rows)  # every positive here has a mask
    assert model.scored == n + 3 * n + 3 * p  # every image is in the subset here
    assert scoring_seconds(n, n, p, 1.0) == model.scored
    hashed = {pg.sample_id_of(r["cluster"]) for r in rows}
    assert seen and all(c is not None and set(c.tolist()) <= hashed for c in seen)
    assert any(len(set(c.tolist())) < len(c) for c in seen)  # seq7's frames share a cluster
    assert validate_results_tree(Path(config["paths"]["results_root"])) == []


def test_the_thresholds_and_the_removal_of_h2s_rerun_come_from_its_own_root(
    tmp_path: Path,
) -> None:
    from medcompress.evaluation.runner import thresholds_root, validation_thresholds

    run = RunContext("E5", seed=0, budget="B3", variant="activation")
    config = eval_config(tmp_path)
    _operating_point(config, run)
    rerun = tmp_path / "rerun"
    row = {"experiment": run.experiment_tag, "budget": "B3", "seed": 0,
           "metric": "op_threshold:polyp", "value": 0.25}  # fmt: skip
    append_results([row], run.run_dir(rerun) / "metrics.csv")
    assert validation_thresholds(thresholds_root(config), run, ["polyp"]) == {"polyp": 0.5}
    config["evaluation"]["thresholds_root"] = str(rerun)
    assert validation_thresholds(thresholds_root(config), run, ["polyp"]) == {"polyp": 0.25}


def test_the_drop_list_script_writes_polypgens_list_apart(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("drop", REPO / "scripts" / "make_drop_list.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    header = "split,sample_id,first_non_finite\n"
    student, teacher = tmp_path / "s.csv", tmp_path / "t.csv"
    student.write_text(header + "external_test,pg-aa,block 2\ntest,x:1,block 1\n")
    teacher.write_text(header + "external_test,pg-bb,block 5\n")
    out = tmp_path / "nonfinite_drop_external.csv"
    assert script.main([str(student), str(teacher), "--external", "--out", str(out)]) == 0
    listed = pd.read_csv(out)
    assert list(listed["sample_id"]) == ["pg-aa", "pg-bb"]
    assert set(listed["split"]) == {"external_test"}  # the internal row stays in its own list


def test_polypgen_has_its_own_non_finite_list_and_stops_without_it(tmp_path: Path) -> None:
    from medcompress.data.nonfinite import EXTERNAL_DROP_FILE, drop_for_split

    root, rows = _frozen(tmp_path)
    config = _config(tmp_path, root, rows)
    config["nonfinite_drop"] = {"required": True}
    samples = pg.load_external(config)
    results = Path(config["paths"]["results_root"])
    (results / "data" / "nonfinite_drop.csv").write_text(  # the internal list only
        "split,sample_id,encoder,first_non_finite\n"
    )
    with pytest.raises(ConfigError, match="nonfinite_drop_external"):
        drop_for_split(config, "external_test", samples)
    (results / EXTERNAL_DROP_FILE).write_text("split,sample_id,encoder,first_non_finite\n")
    kept, counts = drop_for_split(config, "external_test", samples)
    assert len(kept) == len(rows) and counts["nonfinite_images_dropped"] == 0
    (results / EXTERNAL_DROP_FILE).write_text(
        "split,sample_id,encoder,first_non_finite\n"
        f"external_test,{rows[0]['sample_id']},student,block 3\n"
    )
    kept, counts = drop_for_split(config, "external_test", samples)
    assert len(kept) == len(rows) - 1 and counts["nonfinite_images_dropped"] == 1


def _script(name: str):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def _checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, near: dict[str, int]) -> tuple:
    """A frozen set, a drop list of its first image, and shared data whose splits hold copies of
    ``near[split]`` frozen images beside an unrelated one. Returns the call and the rows."""
    from types import SimpleNamespace

    from medcompress.data import prepared
    from medcompress.utils import bundles

    root, rows = _frozen(tmp_path)
    config = _config(tmp_path, root, rows)
    results = Path(config["paths"]["results_root"])
    (results / "data" / "nonfinite_drop_external.csv").write_text(
        "split,sample_id,encoder,first_non_finite\n"
        f"external_test,{rows[0]['sample_id']},student,block 31\n"
    )
    shared = tmp_path / "shared"
    splits, k = {}, 0
    for n, name in enumerate(("train", "val", "test")):
        paths = [f"img/{name}.png"]
        (shared / "data" / "img").mkdir(parents=True, exist_ok=True)
        flat = np.tile(np.linspace(0, 255, SIDE, dtype=np.uint8), (SIDE, 1))
        flat = (flat, flat[:, ::-1], np.roll(flat, SIDE // 2, axis=1))[n]
        Image.fromarray(flat).convert("RGB").save(shared / "data" / paths[0])
        for _ in range(near.get(name, 0)):
            paths.append(f"img/{name}_{k}.png")
            Image.open(root / rows[k]["image"]).save(shared / "data" / paths[-1])
            k += 1
        splits[name] = [SimpleNamespace(image_path=p) for p in paths]
    monkeypatch.setattr(bundles, "attach_data", lambda config, path: SimpleNamespace(root=shared))
    monkeypatch.setattr(prepared, "load_prepared", lambda *args, **kwargs: splits)
    argv = ["scoring-checks", "--root", str(root), "--private-dir",
            config["paths"]["external_set"], "--data-root", str(shared),
            "--results-root", str(results)]  # fmt: skip
    return argv, rows, root, results


def test_the_scoring_checks_print_the_counts_after_the_drop_and_no_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, rows, _, _ = _checks(tmp_path, monkeypatch, {"val": 1, "test": 2})
    assert _script("polypgen").main(argv) == 0
    out = capsys.readouterr().out
    n = len(rows)
    assert f"{n} images, digests as committed; 1 on the non-finite list, all in the set" in out
    assert f"  images: {n - 1} ({n})" in out  # the dropped image is a C1 image, rows[0]
    assert rows[0]["centre"] == "C1" and "  images:C4: 4 (4)" in out
    assert "  negatives:unknown: 2 (2)" in out  # seq3_neg has no centre
    assert f"  reliance_subset_images: {n - 1} ({n})" in out
    for name, count in (("train", 0), ("val", 1), ("test", 2), ("val or test", 3)):
        assert f"  {name}: {count} ({100 * count / n:.2f} % of the frozen set)" in out
    assert out.rstrip().endswith("SCORING CHECKS OK")
    assert "pg-" not in out and ".png" not in out and "external_test" not in out
    known = [r for r in rows[1:] if r["centre"] in pg.CENTRES and r["centre"] != "C4"]
    assert f"  images:without_C4: {len(known)} ({len(known) + 1})" in out
    names = ("images", "positives", "negatives", "small_positives", "clusters",
             "reliance_subset_images", "reliance_subset_positives")  # fmt: skip
    for group in ("", ":without_C4", ":C4", ":unknown"):  # all 28 sizes, each once
        for name in names:
            assert len(re.findall(rf"^  {name}{group}: \d+ \(\d+\)$", out, re.M)) == 1


def test_frozen_images_near_training_images_are_reported_and_never_stop_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reading of 2026-12-23: the held-out filter decides what is removed, not dHash alone."""
    argv, rows, _, _ = _checks(tmp_path, monkeypatch, {"train": 2})
    assert _script("polypgen").main(argv) == 0
    captured = capsys.readouterr()
    assert f"  train: 2 ({200 / len(rows):.2f} % of the frozen set)" in captured.out
    assert "STOP" not in captured.out + captured.err
    assert captured.out.rstrip().endswith("SCORING CHECKS OK")


def test_the_scoring_checks_stop_on_a_wrong_list_a_missing_file_or_another_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, rows, root, results = _checks(tmp_path, monkeypatch, {})
    script = _script("polypgen")
    path = results / "data" / "nonfinite_drop_external.csv"
    good = path.read_text()
    path.write_text(good + "external_test,pg-0123456789abcdef,student,block 31\n")
    assert script.main(argv) == 5
    err = capsys.readouterr().err
    assert "1 of the 2 listed ids are not in the frozen set" in err and "pg-" not in err
    path.unlink()
    assert script.main(argv) == 5 and "no committed list" in capsys.readouterr().err
    path.write_text(good)
    (root / rows[1]["image"]).unlink()
    assert script.main(argv) == 5
    err = capsys.readouterr().err
    assert "1 images or masks of the frozen set are not under --root" in err and ".png" not in err
    pg.write_set(argv[4], rows[:-1])
    assert script.main(argv) == 5 and "is not the frozen one" in capsys.readouterr().err


def test_the_audit_in_blocks_gives_the_same_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medcompress.evaluation import image_reliance as ir

    samples = write_dataset(tmp_path)
    kwargs = {"seed": 0, "data_root": tmp_path, "findings": ["polyp", "bleeding"],
              "template": TEMPLATE, "fill": 128}  # fmt: skip
    whole = ir.mask_audit(Detector(min_pixels=20), samples, **{**kwargs, "findings": ["polyp"]})
    reliance = ir.reliance_metrics(Detector(min_pixels=20), samples, **kwargs)
    monkeypatch.setattr(ir, "_CHUNK", 2)
    blocks = ir.mask_audit(Detector(min_pixels=20), samples, **{**kwargs, "findings": ["polyp"]})
    assert ir.reliance_metrics(Detector(min_pixels=20), samples, **kwargs) == reliance
    for name in ("lesion_flip", "random_flip", "lesion_margin_drop", "original_margin"):
        np.testing.assert_array_equal(getattr(whole, name), getattr(blocks, name))
    assert whole.clusters is None  # internal samples carry no cluster: images, as before


def test_a_sequence_is_drawn_whole_by_the_bootstrap() -> None:
    from medcompress.evaluation.probe_suites import ProbeOutcomes
    from medcompress.evaluation.statistics import resample_indices

    clusters = np.array(["C2:seq7"] * 3 + ["C1:a", "C1:b", "C4:c"])
    out = ProbeOutcomes(
        sample_ids=tuple(f"pg-{k}" for k in range(6)), findings=("polyp",) * 6,
        truth=np.ones(6, bool), yes=np.ones(6, bool), margin=np.ones(6), area=np.ones(6),
        has_mask=np.ones(6, bool), clusters=clusters,
    )  # fmt: skip
    np.testing.assert_array_equal(out.cluster_labels, clusters)
    for idx in resample_indices(6, 50, 0, out.cluster_labels):
        counts = np.bincount(idx, minlength=6)
        assert counts[0] == counts[1] == counts[2]  # the three frames of seq7 move together
    plain = ProbeOutcomes(**{**out.__dict__, "clusters": None})
    assert list(plain.cluster_labels) == list(plain.sample_ids)  # the internal tests: images


# ------------------------------------------------------------------ comparisons and verdicts


def _external_tree(tmp_path: Path, negatives_unknown: bool = False) -> dict:
    """The compare-stage tree of ``test_compare_stage``, its outcomes turned into PolypGen's:
    polyp only, with clusters (4 images per sequence) and centres (C4 every fourth sequence).
    ``negatives_unknown``: every image without a polyp is of unknown centre, in a sequence of
    its own (the release by the paper, without the authors' map; amendment of 2026-12-18)."""
    import test_compare_stage as tcs

    from medcompress.evaluation import compare_stage as cs

    config = tcs._config(tmp_path)
    tcs._write_tree(tmp_path, config)
    for path in Path(config["paths"]["output_root"]).rglob(cs.OUTCOMES_FILE):
        arrays = dict(np.load(path))
        keep = arrays["probe_findings"] == "polyp"
        out = {k: v[keep] for k, v in arrays.items() if k.startswith("probe_")}
        out |= {k: v for k, v in arrays.items() if k.startswith("audit_")}
        negative = {str(s) for s, t in zip(out["probe_sample_ids"], out["probe_truth"],
                                           strict=True) if not t}  # fmt: skip
        for prefix in ("probe", "audit"):
            ids = [str(s) for s in out[f"{prefix}_sample_ids"]]
            number = np.array([int(s[1:]) for s in ids])
            centre = [f"C{n // 4 % 4 + 1}" for n in number]  # 4 images a sequence
            clusters = [f"seq{n // 4}" for n in number]
            if negatives_unknown:
                for k, s in enumerate(ids):
                    if s in negative:
                        centre[k], clusters[k] = pg.UNKNOWN_CENTRE, f"neg{number[k]}"
            out[f"{prefix}_clusters"] = np.array(clusters)
            out[f"{prefix}_centres"] = np.array(centre)
        np.savez_compressed(path.with_name(cs.EXTERNAL_OUTCOMES_FILE), **out)
        path.unlink()
    return config


def _with_e0(config: dict) -> None:
    """E0's external outcomes (the flips' reference), from E2 seed 0's with other answers."""
    from medcompress.evaluation import compare_stage as cs

    out = Path(config["paths"]["output_root"])
    arrays = dict(np.load(RunContext("E2", seed=0).run_dir(out) / cs.EXTERNAL_OUTCOMES_FILE))
    rng = np.random.default_rng(7)
    arrays["probe_yes"] = np.where(rng.random(len(arrays["probe_yes"])) < 0.9,
                                   arrays["probe_truth"], ~arrays["probe_truth"])  # fmt: skip
    arrays["probe_yes_op"] = arrays["probe_yes"]
    path = RunContext("E0", seed=0).run_dir(out) / cs.EXTERNAL_OUTCOMES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def test_the_external_comparisons_resample_sequences_and_leave_c4_out_in_their_own_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medcompress.evaluation import compare_stage as cs
    from medcompress.evaluation.aggregate import (
        external_rows,
        load_results,
        paper_rows,
        summarise_over_seeds,
        validate_results_tree,
    )
    from medcompress.evaluation.verdicts import PENDING, all_verdicts

    config = _external_tree(tmp_path)
    _with_e0(config)
    results = Path(config["paths"]["results_root"])
    with pytest.raises(Exception, match="no external outcomes"):  # not all 28 are here
        cs.run_comparisons(config, n_resamples=60, external=True)
    monkeypatch.setattr(cs, "require_external_arms", lambda output_root: ["A2@B2"])
    cs.run_comparisons(config, n_resamples=60, external=True)
    choices = json.loads((results / cs.EXTERNAL_DIR / cs.CHOICES_FILE).read_text())
    assert choices["subset"] == "external test (PolypGen)"
    assert choices["n_images"] == 80 and choices["n_clusters"] < choices["n_images"]
    assert choices["not_scored_externally"]["arms"] == ["A2@B2"]
    assert "arms" in choices["flips"]  # E0 is there: the flips on PolypGen too
    rows = pd.read_csv(next((results / cs.EXTERNAL_DIR).rglob("*.csv")))
    assert len(rows) > 0
    cs.run_comparisons(config, n_resamples=60, external_no_c4=True)
    no_c4 = json.loads((results / cs.EXTERNAL_NO_C4_DIR / cs.CHOICES_FILE).read_text())
    assert no_c4["n_images"] == 60 and no_c4["n_probes"] < choices["n_probes"]
    assert "arms" in no_c4["flips"]
    assert validate_results_tree(results) == []
    summary = summarise_over_seeds(paper_rows(load_results(results)))
    assert set(summary["split"].dropna()) >= {"external_test", "external_test_noC4"}
    verdicts = all_verdicts(external_rows(summary))
    assert PENDING not in [v.verdict for v in verdicts[:3]]  # read from the external rows
    assert not (results / "comparisons").exists()  # the internal folders are untouched
    with pytest.raises(ConfigError, match="one of"):
        cs.run_comparisons(config, external=True, unfiltered=True)


def test_without_the_map_the_analysis_without_c4_leaves_unknown_centres_out_and_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Amendment of 2026-12-18, item 2: images of unknown centre count overall, are left out
    without C4; there the set may have no negative, and every row written is still valid."""
    from medcompress.evaluation import compare_stage as cs
    from medcompress.evaluation.aggregate import (
        external_rows,
        load_results,
        paper_rows,
        summarise_over_seeds,
        validate_results_tree,
    )
    from medcompress.evaluation.verdicts import all_verdicts

    config = _external_tree(tmp_path, negatives_unknown=True)
    _with_e0(config)
    results = Path(config["paths"]["results_root"])
    monkeypatch.setattr(cs, "require_external_arms", lambda output_root: [])
    cs.run_comparisons(config, n_resamples=60, external=True)
    overall = json.loads((results / cs.EXTERNAL_DIR / cs.CHOICES_FILE).read_text())
    assert overall["n_images"] == 80  # every image counts overall
    cs.run_comparisons(config, n_resamples=60, external_no_c4=True)
    no_c4 = json.loads((results / cs.EXTERNAL_NO_C4_DIR / cs.CHOICES_FILE).read_text())
    left = no_c4["images_left_out"]
    assert left["unknown centre"] > 0 and left["C4"] > 0
    assert no_c4["n_images"] == 80 - left["C4"] - left["unknown centre"]
    assert no_c4["n_negatives"] == 0  # positives only: the cost the amendment states
    assert "unknown centre" in no_c4["subset"]
    assert validate_results_tree(results) == []  # no non-finite row anywhere
    # reading (b), confirmed 2026-12-17: "not estimable" with its reason, never a gap or a zero
    headline = cs.headline_metric(config)
    assert headline in cs.BOTH_LABELS
    missing = no_c4["not_estimable"]
    assert missing[headline].startswith("not estimable: no negative image in this subset")
    assert "needs both labels" in missing[headline]
    assert missing["diff:drop_gap"].startswith("not estimable")
    assert cs.SMALL not in missing  # recall needs positives only: still reported
    assert "not_estimable" not in overall  # the overall external test has its negatives
    rows = pd.concat([pd.read_csv(p) for p in (results / cs.EXTERNAL_NO_C4_DIR).rglob("*.csv")])
    names = set(rows["metric"])
    for metric in missing:  # no row at all: neither a value computed on one label nor a zero
        assert not any(n == metric or n.endswith(f":{metric}") for n in names), metric
    assert f"diff:{cs.SMALL}" in names  # small-polyp recall is still compared
    summary = summarise_over_seeds(paper_rows(load_results(results)))
    assert "external_test_noC4" in set(summary["split"].dropna())
    all_verdicts(external_rows(summary))  # the verdicts read the overall rows as before


def test_the_reliance_subset_gives_unknown_centres_their_own_stratum() -> None:
    sizes = {("C1", True): 600, ("C2", True): 600, (pg.UNKNOWN_CENTRE, False): 800}
    rows = _rows(sizes)
    subset = pg.reliance_subset(rows)
    unknown = {r["sample_id"] for r in rows if r["centre"] == pg.UNKNOWN_CENTRE}
    assert len(subset & unknown) == 400  # in proportion: 800 of 2,000
    assert all(not r["present"] for r in rows if r["sample_id"] in subset & unknown)


def test_external_rows_stay_out_of_the_internal_tables_and_get_their_own_verdicts(
    tmp_path: Path,
) -> None:
    from medcompress.evaluation.aggregate import (
        classify_path,
        external_rows,
        primary_rows,
    )
    from medcompress.evaluation.report import numbers_tex
    from medcompress.evaluation.verdicts import all_verdicts, verdicts_markdown, write_verdicts

    root = tmp_path / "results"
    run_file = root / "E2" / "nobudget" / "seed0" / "metrics_external.csv"
    assert classify_path(run_file, root).split == "external_test"
    compared = root / "comparisons_external" / "E7_vs_E2" / "B2" / "comparison.csv"
    assert classify_path(compared, root).split == "external_test"
    no_c4 = root / "comparisons_external_noC4" / "E7_vs_E2" / "B2" / "comparison.csv"
    assert classify_path(no_c4, root).split == "external_test_noC4"
    summary = pd.DataFrame(
        [{"experiment": "E2", "budget": "", "split": split, "metric": "sensitivity:polyp",
          "mean": 0.5, "sd": float("nan"), "ci_low": 0.4, "ci_high": 0.6}
         for split in ("test", "test_unfiltered", "external_test", "external_test_noC4")]
    )  # fmt: skip
    assert list(primary_rows(summary)["split"]) == ["test"]
    assert list(external_rows(summary)["split"]) == ["external_test"]
    assert "resExternalTestETwoSensitivityPolyp" in numbers_tex(summary)
    internal = all_verdicts(primary_rows(summary))
    assert verdicts_markdown(internal) == verdicts_markdown(internal, None)
    text = verdicts_markdown(internal, all_verdicts(external_rows(summary)))
    assert "| Hypothesis | Internal | External | Combined |" in text
    path = write_verdicts(primary_rows(summary), tmp_path / "V.md", external=summary.iloc[0:0])
    assert path.read_text(encoding="utf-8") == verdicts_markdown(internal)


# ------------------------------------------------------------------ the scoring card


def _repo(tmp_path: Path, identical: bool, removal_identical: bool) -> Path:
    from medcompress import external_models as em

    path = tmp_path / em.RERUN_CHECK
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"identical": identical,
                                "removal_json_identical": removal_identical}))  # fmt: skip
    return tmp_path


def test_the_card_scores_exactly_the_28_models_one_per_session(tmp_path: Path) -> None:
    from medcompress import external_models as em
    from medcompress.cards import CardError

    assert len(em.EXTERNAL_MODELS) == 28 and len({m.key for m in em.EXTERNAL_MODELS}) == 28
    names = {em.handoff_name(m.run) for m in em.EXTERNAL_MODELS}
    assert len(names) == 28 and "E5_seed0_activation_B3_external_outcomes" in names
    repo = _repo(tmp_path, identical=True, removal_identical=True)
    images, frozen = Path("/in/polypgen"), Path("/in/frozen")
    for model in em.EXTERNAL_MODELS:
        plan = em.external_plan([model.key], images, frozen, repo)
        (step,) = plan.steps
        assert "evaluation.split=external_test" in step.argv
        assert step.skip_if_tested == (model.run, "external_test")
        assert plan.needs == model.needs and plan.handoffs[0].kind == "outcomes"
        assert plan.gpus == (2 if model.run.exp in ("E0", "E9") else 1)
    by_key = {m.key: m for m in em.EXTERNAL_MODELS}
    labels = [n.label for n in by_key["E8-B2-s0"].needs]
    assert labels == ["E2 seed0 adapter", "E7 B2 seed0 pruned", "E8 B2 seed0 quantized"]
    assert [n.kind for n in by_key["E7-B2-s2"].needs] == ["adapter", "pruned"]
    assert by_key["E7-B2-s2"].needs[0].run == em.Run("E2", 2)
    for bad in (None, [], ["E5-activation-B1-s0"], ["E2-s0", "E7-B2-s0"]):
        with pytest.raises(CardError):
            em.external_plan(bad, images, frozen, repo)
    with pytest.raises(CardError, match="--external-set"):
        em.external_plan(["E2-s0"], images, None, repo)
    compare = em.external_plan([em.COMPARE], None, None, repo)
    assert compare.gpus == 0 and any("--external-no-c4" in s.argv for s in compare.steps)


@pytest.mark.parametrize(
    ("identical", "removal_identical", "expected"),
    [(True, True, []),
     (False, True, ["evaluation.thresholds_root"]),
     (False, False, ["evaluation.thresholds_root", "evaluation.removal_root"])],
)  # fmt: skip
def test_h2s_arm_reads_the_reruns_thresholds_and_removal_only_if_its_rows_differ(
    tmp_path: Path, identical: bool, removal_identical: bool, expected: list[str]
) -> None:
    from medcompress import external_models as em

    repo = _repo(tmp_path, identical, removal_identical)
    plan = em.external_plan(["E5-activation-B3-s0"], Path("/i"), Path("/f"), repo)
    keys = [a.split("=", 1)[0] for a in plan.steps[0].argv if "_root=" in a and "paths." not in a]
    assert keys == expected
    for arg in plan.steps[0].argv:
        if arg.startswith(("evaluation.thresholds_root", "evaluation.removal_root")):
            assert arg.endswith((tmp_path / em.RERUN_ROOT).as_posix())


def test_h2s_arm_waits_for_its_committed_reproduction_check(tmp_path: Path) -> None:
    from medcompress import external_models as em
    from medcompress.cards import CardError

    with pytest.raises(CardError, match="reproduction check"):
        em.external_plan(["E5-activation-B3-s0"], Path("/i"), Path("/f"), tmp_path)
    assert em.external_plan(["E2-s0"], Path("/i"), Path("/f"), tmp_path).steps  # others run


def test_the_card_builds_through_the_runner_and_has_its_card_file() -> None:
    from medcompress.cards import RUNNABLE_CARDS, build_plan, card_file, card_status

    assert "RC-X2S" in RUNNABLE_CARDS
    plan = build_plan("RC-X2S", only=["E2-s1"], external_images=Path("/i"),
                      external_set=Path("/f"))  # fmt: skip
    assert plan.card == "RC-X2S" and plan.handoffs[0].name == "E2_seed1_external_outcomes"
    assert card_status(card_file("RC-X2S", REPO / "docs" / "runs")) in ("blocked", "ready")


def test_the_time_is_a_function_of_the_image_counts() -> None:
    from medcompress.external_models import scoring_seconds

    assert scoring_seconds(5000, 1000, 0) == pytest.approx(0.414 * 8000)
    assert scoring_seconds(5000, 1000, 600, load_seconds=120) == pytest.approx(
        0.414 * (5000 + 3000 + 1800) + 120
    )


# ------------------------------------------------------------------ the cap (2026-12-14)


def _rows(n_per: dict[tuple[str, bool], int]) -> list[dict]:
    rows = []
    for (centre, present), count in n_per.items():
        for k in range(count):
            image = f"data_{centre}/{int(present)}/{k}.png"
            rows.append({"sample_id": pg.sample_id_of(image), "centre": centre,
                         "present": present})  # fmt: skip
    return rows


def test_the_reliance_subset_is_capped_stratified_and_fixed() -> None:
    sizes = {("C1", True): 900, ("C1", False): 600, ("C2", True): 1100, ("C3", False): 397,
             ("C4", True): 3}  # fmt: skip
    rows = _rows(sizes)
    subset = pg.reliance_subset(rows)
    assert len(subset) == pg.RELIANCE_MAX == 1000
    total = sum(sizes.values())
    for key, count in sizes.items():
        ids = {r["sample_id"] for r in rows if (r["centre"], r["present"]) == key}
        share = 1000 * count / total
        assert int(share) <= len(ids & subset) <= int(share) + 1, key  # in proportion
    assert pg.reliance_subset(list(reversed(rows))) == subset  # the order does not matter
    assert pg.reliance_subset(rows, seed=1) != subset  # the seed is what fixes it
    small = _rows({("C1", True): 4, ("C2", False): 3})
    assert pg.reliance_subset(small) == {r["sample_id"] for r in small}  # 1,000 or fewer: all


def test_a_capped_model_scores_every_image_once_and_the_subset_three_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medcompress.evaluation import statistics
    from medcompress.evaluation.runner import run_evaluation
    from medcompress.external_models import scoring_seconds

    monkeypatch.setattr(pg, "RELIANCE_MAX", 6)
    root, rows = _frozen(tmp_path)
    in_subset = [r for r in rows if r["reliance"]]
    assert len(in_subset) == 6
    assert {r["present"] for r in in_subset} == {True, False}  # both labels: pairs exist
    config = _config(tmp_path, root, rows)
    run = RunContext("E2", seed=0)
    _operating_point(config, run)
    seen: list[np.ndarray] = []
    original = statistics.resample_indices

    def spy(n, n_resamples, seed, clusters=None):  # noqa: ANN001, ANN202
        seen.append(np.asarray(clusters))
        return original(n, n_resamples, seed, clusters)

    monkeypatch.setattr(statistics, "resample_indices", spy)
    model = Counting(min_pixels=20)
    run_evaluation(config, run, model=model)
    n, s = len(rows), len(in_subset)
    p_s = sum(r["present"] for r in in_subset)  # every positive here has a mask
    assert model.scored == n + 3 * s + 3 * p_s == scoring_seconds(n, s, p_s, 1.0)
    out = np.load(run.run_dir(config["paths"]["output_root"]) / "outcomes_external.npz")
    assert len(out["probe_sample_ids"]) == n  # the probe pass: every image
    subset_ids = {r["sample_id"] for r in in_subset}
    assert set(out["audit_sample_ids"]) == {r["sample_id"] for r in in_subset if r["present"]}
    assert set(out["audit_sample_ids"]) <= subset_ids
    folder = run.run_dir(config["paths"]["results_root"])
    table = pd.read_csv(folder / "metrics_external.csv").set_index("metric")["value"]
    assert table["reliance_subset_images"] == s and table["n_probes_scored"] == n
    assert table["n_probes_blank"] == s  # the reliance passes report the subset's size
    subset_clusters = {pg.sample_id_of(r["cluster"]) for r in in_subset}
    assert any(set(c.tolist()) <= subset_clusters and len(c) < n for c in seen)


def test_the_scoring_stops_on_a_subset_that_is_not_the_frozen_one(tmp_path: Path) -> None:
    root, rows = _frozen(tmp_path)
    config = _config(tmp_path, root, rows)
    changed = [dict(rows[0], reliance=not rows[0]["reliance"]), *rows[1:]]
    pg.write_set(config["paths"]["external_set"], changed)
    with pytest.raises(ConfigError, match="image-reliance subset"):
        pg.load_external(config)


def test_an_image_near_several_of_ours_counts_once_and_an_empty_split_stops() -> None:
    frozen = {"pg-a": "0" * 16, "pg-b": "f" * 16}
    far = {"x.png": "00000000ffffffff"}
    ours = {"train": far, "val": {"v1.png": "0" * 16, "v2.png": "0" * 15 + "1"},
            "test": {"t1.png": "0" * 15 + "3"}}  # fmt: skip
    # one frozen image, two of ours in val and one in test: 1 everywhere, not 2 or 3
    assert pg.near_counts(frozen, ours, 4) == {"train": 0, "val": 1, "test": 1, "val or test": 1}
    # two frozen images near one of ours: 2
    twins = {"pg-a": "0" * 16, "pg-b": "0" * 15 + "1"}
    assert pg.near_counts(twins, {**ours, "val": far}, 4)["test"] == 2
    for broken in ({**ours, "train": {}}, {"val": far, "test": far}):
        with pytest.raises(ValueError, match="no images to compare in: train"):
            pg.near_counts(frozen, broken, 4)


def test_the_scoring_checks_read_shared_data_as_rc_d1_writes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real manifest, folders and split names; and the pinned split is required."""
    from test_bundles import _shared_data

    from medcompress.data import prepared
    from medcompress.utils import bundles

    with monkeypatch.context() as stand_ins:
        argv, _, _, _ = _checks(tmp_path, stand_ins, {})
    shared = tmp_path / "rc_d1"
    _shared_data(shared)
    bundles.write_bundle_manifest(shared, kind=bundles.DATA_KIND, meta={})
    argv[argv.index("--data-root") + 1] = str(shared)
    script = _script("polypgen")
    assert script.main(argv) == 5  # not the split the config pins
    assert "split fingerprint" in capsys.readouterr().err
    monkeypatch.setattr(prepared, "pinned_split_sha256", lambda dataset: None)
    code = script.main(argv)
    out = capsys.readouterr().out
    found = re.search(r"^our images: train (\d+), val (\d+), test (\d+)$", out, re.M)
    assert found is not None and all(int(n) > 0 for n in found.groups())
    assert code == 0 and "val or test:" in out
