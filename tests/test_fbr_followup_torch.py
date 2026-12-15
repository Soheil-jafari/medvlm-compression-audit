"""The FBR follow-up on the tiny model: the whole run of the E2 reference (the recipe, the
adapter saved and reloaded, the validation pass, the hand-off, both tests with the validation
thresholds), the merged-model fallback, the tests-only path, the smoke and the rebuild check."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchvision")
pytest.importorskip("tokenizers")
pytest.importorskip("peft")

import tiny_vlm  # noqa: E402
import yaml  # noqa: E402
from eval_fixtures import write_dataset  # noqa: E402
from kd_fixtures import teacher_records  # noqa: E402

from medcompress.compression import fbr  # noqa: E402
from medcompress.compression import fbr_followup as fu  # noqa: E402
from medcompress.config import ConfigError, RunContext  # noqa: E402

E2 = RunContext("E2", seed=0)


def _setup(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], Path]:
    """The tiny config with the recipe's batch, the test splits unlocked, the data, the teacher
    cache and E2 replaced by the tiny fixtures, and E2's margin cache for the schedule."""
    from test_fbr_torch import _with_answers
    from test_recovery import _config

    from medcompress.compression import fbr_stage, recovery
    from medcompress.compression.pruning import stage as pruning_stage
    from medcompress.evaluation import runner
    from medcompress.models import teacher_cache

    samples = write_dataset(root)
    config = _config(root)
    config["recovery"] = {
        **config["recovery"],
        "batch_size": 1,
        "grad_accumulation": 14,
        "steps": 2,
        "data_subset": 6,
    }  # 10 ordinary + 2 x 2 probes
    config["paths"]["output_root"] = str(root / "outputs")
    config["paths"]["checkpoint_root"] = str(root / "checkpoints")
    (root / "weights.yaml").write_text(
        yaml.safe_dump({"preregistration": {"frozen_on": "2026-11-08"}})
    )
    records = teacher_records(samples, root)
    monkeypatch.setattr(pruning_stage, "load_train_samples", lambda cfg: samples)
    monkeypatch.setattr(
        teacher_cache, "load_pinned_teacher_cache", lambda cfg, folder: iter(records.values())
    )
    monkeypatch.setattr(runner, "split_samples", lambda cfg, settings: (samples, {}))
    monkeypatch.setattr(
        recovery, "_student_factory", lambda cfg, run: lambda: tiny_vlm.tiny_wrapper(seed=0)
    )
    schedule = fbr_stage._schedule(config, samples, steps=2)[0]
    keys = set(schedule.unique_keys())
    probes = [p for u in schedule.updates for p in u if p.key in keys]
    margins, _first = fbr.score_margins(tiny_vlm.tiny_wrapper(seed=0), probes, root)
    _with_answers(config)
    words = tiny_vlm.tiny_processor().tokenizer.convert_tokens_to_ids
    cache = {
        "schedule_fingerprint": schedule.fingerprint(),
        "steps": 2,
        "margins": margins,
        "yes_target_id": int(words("yes")),
        "no_target_id": int(words("no")),
    }
    margins_file = root / "fbr_e2_margins.json"
    margins_file.write_text(json.dumps(cache))
    return config, margins_file


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_reference_trains_reloads_hands_off_and_scores_each_test_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, margins_file = _setup(tmp_path, monkeypatch)
    out, handoff = tmp_path / "rows", tmp_path / "handoff"
    folder = fu.run_followup(config, E2, margins_file=margins_file, out=out, handoff_root=handoff)
    assert folder == out / "E2"
    training = json.loads((folder / "training.json").read_text())
    assert training["margin_coefficient"] == 0.0 and training["training"]["steps"] == 2
    assert training["reload_check"]["ok"] and training["reload_check"]["model"] == "adapter"
    assert training["start_model"]["units"] == 0  # the reference: no rebuild
    assert set(training["tests"]) == {"test", "test_unfiltered"}
    for split in ("val", "test", "test_unfiltered"):
        rows = _rows(fu.rows_path(out, "E2", split))
        assert rows and {r["experiment"] for r in rows} == {"sampling_only:E2"}
    # both tests use the thresholds fitted on all of validation, unchanged
    settings_findings = sorted(
        {
            r["metric"].split(":", 1)[1]
            for r in _rows(fu.rows_path(out, "E2", "val"))
            if r["metric"].startswith("op_threshold:")
        }
    )
    fitted = fu.thresholds_from_rows(fu.rows_path(out, "E2", "val"), settings_findings)
    arrays = fu.arrays_dir(config, "E2")
    for split in ("test", "test_unfiltered"):
        saved = np.load(arrays / fu.OUTCOMES_FILES[split])
        for finding, threshold in zip(
            saved["probe_findings"], saved["probe_op_threshold"], strict=True
        ):
            assert threshold == pytest.approx(fitted[str(finding)])
        used = fu.thresholds_from_rows(fu.rows_path(out, "E2", split), settings_findings)
        assert used == pytest.approx(fitted)  # the validation thresholds, not re-fitted
    # the model hand-off (exported before the tests) and the tests' outcomes
    model = json.loads((handoff / "FBRF_E2_seed0_model" / "bundle_manifest.json").read_text())
    assert model["kind"] == "adapter"
    files = {f["path"] for f in model["files"]}
    assert any(p.endswith("adapter/adapter_config.json") for p in files)
    assert any(p.endswith(fu.RELOAD_FILE) for p in files)
    assert any(p.endswith("val/outcomes.npz") for p in files)
    assert not any("merged" in p for p in files)
    tests = json.loads((handoff / "FBRF_E2_seed0_tests" / "bundle_manifest.json").read_text())
    assert tests["kind"] == "outcomes" and len(tests["files"]) == 2
    assert not (fu.model_dir(config, "E2").parent / "merged_scratch").exists()
    with pytest.raises(ConfigError, match="already has rows"):
        fu.run_followup(config, E2, margins_file=margins_file, out=out, handoff_root=handoff)
    # a test it did not reach is scored from the model folder, with the same thresholds
    fu.rows_path(out, "E2", "test_unfiltered").unlink()
    before = _rows(fu.rows_path(out, "E2", "test"))
    fu.run_followup_tests(config, E2, out=out, handoff_root=tmp_path / "handoff2")
    assert _rows(fu.rows_path(out, "E2", "test")) == before  # not scored again
    assert _rows(fu.rows_path(out, "E2", "test_unfiltered"))
    record = json.loads((folder / "training.json").read_text())
    assert record["tests_only"][0]["reload_check"]["ok"]
    assert list(record["tests_only"][0]["tests"]) == ["test_unfiltered"]
    with pytest.raises(ConfigError, match="nothing to score"):
        fu.run_followup_tests(config, E2, out=out, handoff_root=tmp_path / "handoff3")


def test_an_adapter_that_does_not_reproduce_the_margins_falls_back_to_the_merged_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, margins_file = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(
        fu, "load_with_adapter", lambda cfg, run, adapter: tiny_vlm.tiny_wrapper(seed=1)
    )  # other weights
    out, handoff = tmp_path / "rows", tmp_path / "handoff"
    fu.run_followup(config, E2, margins_file=margins_file, out=out, handoff_root=handoff)
    training = json.loads((out / "E2" / "training.json").read_text())
    check = training["reload_check"]
    assert check["model"] == "merged" and not check["ok"] and check["fallback"]["ok"]
    manifest = json.loads((handoff / "FBRF_E2_seed0_model" / "bundle_manifest.json").read_text())
    assert manifest["kind"] == "pruned"
    assert any("merged/model.safetensors" in f["path"] for f in manifest["files"])
    assert (fu.model_dir(config, "E2") / "merged" / "pruning_manifest.json").is_file()


def test_the_smoke_reports_both_peaks_and_writes_no_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, margins_file = _setup(tmp_path, monkeypatch)
    out = tmp_path / "rows"
    target = fu.run_followup_smoke(config, E2, margins_file=margins_file, out=out, updates=1)
    smoke = json.loads(target.read_text())
    assert smoke["updates"] == 1 and smoke["reload_check"]["ok"]
    assert {"training_peak_gpu_bytes", "reload_peak_gpu_bytes", "gpu_total_bytes"} <= set(smoke)
    assert smoke["merged_bytes"] > 0
    assert [p.name for p in (out / "E2").iterdir()] == ["smoke.json"]  # no rows, no hand-off
    assert not (fu.model_dir(config, "E2").parent / "smoke").exists()


def test_the_rebuild_check_rebuilds_from_removal_json_and_stops_on_a_wrong_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_recovery import _config, _factory

    from medcompress.compression import recovery
    from medcompress.compression.pruning.apply import remove_units
    from medcompress.compression.pruning.units import UnitType, enumerate_units
    from medcompress.compression.recovery import removal_by_layer
    from medcompress.evaluation.efficiency import count_parameters

    write_dataset(tmp_path)
    config = _config(tmp_path)
    monkeypatch.setattr(recovery, "_student_factory", lambda cfg, run: _factory)
    run = RunContext("E6", seed=0, budget="B2")
    model = _factory()
    units = enumerate_units(model, [UnitType("decoder_layer")], mlp_channel_group_size=16)
    chosen = units[1:2]  # one whole layer, as E6 removes
    sizes = {
        i: sum(p.numel() for p in layer.parameters())
        for i, layer in enumerate(model.module.model.language_model.layers)
    }
    remove_units(model, chosen)
    run_dir = run.run_dir(config["paths"]["results_root"])
    run_dir.mkdir(parents=True)
    (run_dir / "removal.json").write_text(json.dumps({"units": [u.unit_id for u in chosen]}))
    with (run_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "budget", "seed", "metric", "value", "ci_low", "ci_high"])
        writer.writerow(["E6", "B2", 0, "parameters_after", count_parameters(model), "", ""])
    with (run_dir / "removal_by_layer.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["layer_index", "layer_params", "removed_params", "share_of_removed", "share_of_layer"]
        )
        writer.writerows(removal_by_layer(sizes, chosen))
    info = fu.rebuild_check(config, run)
    assert info["parameters_after"] == count_parameters(model) == info["committed_parameters_after"]
    with (run_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "budget", "seed", "metric", "value", "ci_low", "ci_high"])
        writer.writerow(["E6", "B2", 0, "parameters_after", count_parameters(model) + 1, "", ""])
    with pytest.raises(ValueError, match="committed run has"):
        fu.rebuild_check(config, run)
    with pytest.raises(ConfigError, match="not rebuilt"):
        fu.rebuild_check(config, E2)


def test_a_pruned_arms_merged_model_is_saved_and_loaded_back_onto_e2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_recovery import _config, _factory

    from medcompress.compression import recovery
    from medcompress.compression.pruning.units import UnitType, enumerate_units

    write_dataset(tmp_path)
    config = _config(tmp_path)
    monkeypatch.setattr(recovery, "_student_factory", lambda cfg, run: _factory)
    run = RunContext("E5", seed=0, budget="B2", variant="magnitude")
    units = enumerate_units(_factory(), [UnitType("mlp_channel_group")], mlp_channel_group_size=16)
    run_dir = run.run_dir(config["paths"]["results_root"])
    run_dir.mkdir(parents=True)
    chosen = list({u.layer_index: u for u in units}.values())[:3]  # one group per layer
    (run_dir / "removal.json").write_text(json.dumps({"units": [u.unit_id for u in chosen]}))
    model, info = fu.start_model(config, run)
    assert info["units"] == 3
    with torch.no_grad():  # weights a recovery would have changed
        for p in model.module.parameters():
            p.add_(0.01)
    fu.save_merged(config, run, model, tmp_path / "merged")
    loaded = fu.load_merged(config, run, tmp_path / "merged")
    a, b = model.module.state_dict(), loaded.module.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ------------------------------------------- every arm after training (F8, 2026-12-14)


def _arm_with_real_units(config: dict[str, Any], run: RunContext) -> list[Any]:
    """The arm's real unit settings (``configs/experiments/<arm>.yaml``: E6 removes whole layers
    only, so it has no channel-group size; the others' group of 128 becomes 16, the tiny
    model's MLP being narrower than 128) in the tiny config, and a committed-style removal of
    the tiny model written as the rebuild reads it: a whole layer for E6, one unit of each
    other type in layer 1 for the others."""
    from medcompress.compression.pruning.units import UnitType, enumerate_units
    from medcompress.compression.recovery import read_prune_settings, removal_by_layer
    from medcompress.config import load_config
    from medcompress.evaluation.efficiency import count_parameters

    units_config = dict(load_config(f"experiments/{run.experiment_id}.yaml")["pruning"]["units"])
    if "mlp_channel_group" in units_config["types"]:
        units_config["mlp_channel_group_size"] = 16
    config["pruning"]["units"] = units_config
    scoring = read_prune_settings(config, run, need_protocol=False).scoring
    model = tiny_vlm.tiny_wrapper(seed=0)
    units = enumerate_units(model, [UnitType(t) for t in scoring.unit_types],
                            mlp_channel_group_size=scoring.mlp_channel_group_size)  # fmt: skip
    if run.experiment_id == "E6":
        chosen = [u for u in units if u.layer_index == 1]
    else:
        inner = [u for u in units if u.layer_index == 1 and u.unit_type.value != "decoder_layer"]
        chosen = list({u.unit_type: u for u in inner}.values())
    sizes = {i: sum(p.numel() for p in layer.parameters())
             for i, layer in enumerate(model.module.model.language_model.layers)}  # fmt: skip
    from medcompress.compression.pruning.apply import remove_units

    remove_units(model, chosen)
    run_dir = run.run_dir(config["paths"]["results_root"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "removal.json").write_text(json.dumps({"units": [u.unit_id for u in chosen]}))
    with (run_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "budget", "seed", "metric", "value", "ci_low", "ci_high"])
        writer.writerow([run.experiment_id, "B2", 0, "parameters_after",
                         count_parameters(model), "", ""])  # fmt: skip
    with (run_dir / "removal_by_layer.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["layer_index", "layer_params", "removed_params", "share_of_removed", "share_of_layer"]
        )
        writer.writerows(removal_by_layer(sizes, chosen))
    return chosen


ARM_RUNS = [RunContext(exp, seed=0, budget="B2", variant=variant)
            for exp, variants in fu.ARMS.items() for variant in variants]  # fmt: skip


@pytest.mark.parametrize("run", ARM_RUNS, ids=lambda r: r.experiment_tag)
def test_every_follow_up_arm_saves_and_loads_back_its_merged_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: RunContext
) -> None:
    """The post-training save of every one of the 7 arms with its real unit settings (F8's
    crash: E6's channel-group size is None); the manifest records an integer group size."""
    from test_recovery import _config

    from medcompress.compression import recovery

    write_dataset(tmp_path)
    config = _config(tmp_path)
    monkeypatch.setattr(
        recovery, "_student_factory", lambda cfg, r: lambda: tiny_vlm.tiny_wrapper(seed=0)
    )
    chosen = _arm_with_real_units(config, run)
    model, info = fu.start_model(config, run)
    assert info["units"] == len(chosen) >= 1
    assert info["parameters_after"] == info["committed_parameters_after"]
    with torch.no_grad():
        for p in model.module.parameters():
            p.add_(0.01)
    fu.save_merged(config, run, model, tmp_path / "merged")
    manifest = json.loads((tmp_path / "merged" / "pruning_manifest.json").read_text())
    assert isinstance(manifest["mlp_channel_group_size"], int)
    if run.experiment_id == "E6":
        assert manifest["mlp_channel_group_size"] == recovery.NO_CHANNEL_GROUPS
    loaded = fu.load_merged(config, run, tmp_path / "merged")
    a, b = model.module.state_dict(), loaded.module.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_e6_runs_the_whole_follow_up_after_training_with_both_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F8's path end to end on the tiny model with E6's real unit settings (whole layers): the
    recipe, the adapter saved and the merged model saved, the reload check, the hand-off and
    both tests; then the merged-model fallback and the tests-only path from it."""
    config, margins_file = _setup(tmp_path, monkeypatch)
    e6 = RunContext("E6", seed=0, budget="B2")
    chosen = _arm_with_real_units(config, e6)
    out, handoff = tmp_path / "rows", tmp_path / "handoff"
    folder = fu.run_followup(config, e6, margins_file=margins_file, out=out, handoff_root=handoff)
    training = json.loads((folder / "training.json").read_text())
    assert training["start_model"]["units"] == len(chosen) == 1
    assert training["reload_check"]["ok"] and training["reload_check"]["model"] == "adapter"
    assert set(training["tests"]) == {"test", "test_unfiltered"}
    for split in ("val", "test", "test_unfiltered"):
        assert _rows(fu.rows_path(out, "E6", split))
    assert (handoff / "FBRF_E6_seed0_model" / "bundle_manifest.json").is_file()
    # the fallback: the adapter does not reproduce the margins, so the merged model is used
    monkeypatch.setattr(
        fu, "load_with_adapter", lambda cfg, run, adapter: tiny_vlm.tiny_wrapper(seed=1)
    )
    out2, handoff2 = tmp_path / "rows2", tmp_path / "handoff2"
    fu.run_followup(config, e6, margins_file=margins_file, out=out2, handoff_root=handoff2)
    check = json.loads((out2 / "E6" / "training.json").read_text())["reload_check"]
    assert check["model"] == "merged" and check["fallback"]["ok"]
    merged = fu.model_dir(config, "E6") / "merged" / "pruning_manifest.json"
    assert json.loads(merged.read_text())["mlp_channel_group_size"] > 0
    # a test it did not reach, scored from the saved merged model
    fu.rows_path(out2, "E6", "test_unfiltered").unlink()
    fu.run_followup_tests(config, e6, out=out2, handoff_root=tmp_path / "handoff3")
    assert _rows(fu.rows_path(out2, "E6", "test_unfiltered"))
