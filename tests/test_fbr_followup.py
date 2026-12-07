"""The FBR follow-up (pre-registration section 10, confirmation of 2026-12-07), without a model:
the arms it runs, the recovery section the E2 reference borrows, the reload comparison, the
validation thresholds the tests reuse, and the rows files the aggregator leaves alone."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from medcompress.compression import fbr_followup as fu
from medcompress.config import ConfigError, RunContext, experiment_config_path, load_config

REPO = Path(__file__).resolve().parents[1]


def test_the_seven_arms_share_e5s_recovery_section_which_the_reference_trains_with() -> None:
    reference = load_config(experiment_config_path(fu.REFERENCE_CONFIG))["recovery"]
    assert reference  # section 15.2: E5's recovery section
    for arm in fu.ARMS:
        assert load_config(experiment_config_path(arm))["recovery"] == reference, arm
    assert len([v for vs in fu.ARMS.values() for v in vs]) == 7
    assert fu.MARGIN_COEFFICIENT == 0.0  # sampling-only (decision file, section 16.2)


@pytest.mark.parametrize(
    "run",
    [
        RunContext("E2", seed=0),
        RunContext("E5", seed=0, budget="B2", variant="magnitude"),
        RunContext("E5", seed=0, budget="B2", variant="taylor"),
        RunContext("E5R", seed=0, budget="B2"),
        RunContext("E6", seed=0, budget="B2"),
        RunContext("E7", seed=0, budget="B2"),
        RunContext("E7U", seed=0, budget="B2"),
    ],
)
def test_the_follow_up_takes_its_eight_models(run: RunContext) -> None:
    fu.check_arm(run)


@pytest.mark.parametrize(
    "run",
    [
        RunContext("E5", seed=0, budget="B1", variant="magnitude"),
        RunContext("E7", seed=1, budget="B2"),
        RunContext("E8", seed=0, budget="B2"),
        RunContext("E2", seed=0, budget="B2"),
        RunContext("A5", seed=0, budget="B2", variant="kl"),
    ],
)
def test_anything_else_is_refused(run: RunContext) -> None:
    with pytest.raises(ConfigError):
        fu.check_arm(run)


def test_labels() -> None:
    assert fu.followup_label(RunContext("E5", seed=0, budget="B2", variant="activation")) == (
        "E5_activation"
    )
    assert fu.followup_label(RunContext("E2", seed=0)) == "E2"


def test_the_reload_comparison_needs_every_margin_within_the_tolerance() -> None:
    base = np.array([1.0, -2.5, np.nan, 8.0])
    assert fu.compare_margins(base, base.copy())["ok"]
    close = base + np.array([0.01, -0.02, 0.0, 0.04])
    result = fu.compare_margins(base, close, tolerance=0.05)
    assert result["ok"] and result["max_abs_difference"] == pytest.approx(0.04)
    assert not fu.compare_margins(base, base + np.array([0.0, 0.0, 0.0, 0.06]), 0.05)["ok"]
    moved = base.copy()
    moved[0] = np.nan  # non-finite at another probe: a NaN difference never passes
    result = fu.compare_margins(base, moved)
    assert not result["ok"] and result["nonfinite_mismatched"] == 1
    assert not fu.compare_margins(base, base[:3])["ok"]
    a = {
        "probe_sample_ids": np.array(["a", "b"]),
        "probe_findings": np.array(["p", "p"]),
        "probe_margin": np.array([1.0, 2.0]),
    }
    b = {**a, "probe_sample_ids": np.array(["a", "c"])}
    assert fu.reload_check(a, dict(a))["ok"] and not fu.reload_check(a, b)["ok"]


def _rows(path: Path, rows: list[tuple[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment", "budget", "seed", "metric", "value", "ci_low", "ci_high"])
        for metric, value in rows:
            writer.writerow(["sampling_only:E2", "", 0, metric, value, "", ""])


def test_the_tests_reuse_the_thresholds_of_the_validation_rows(tmp_path: Path) -> None:
    path = tmp_path / fu.ROWS_FILES["val"]
    _rows(path, [("op_threshold:polyp", 0.25), ("op_threshold:bleeding", -1.5), ("auroc", 0.9)])
    assert fu.thresholds_from_rows(path, ["polyp", "bleeding"]) == {"polyp": 0.25, "bleeding": -1.5}
    with pytest.raises(ConfigError, match="no validation threshold for oesophagitis"):
        fu.thresholds_from_rows(path, ["polyp", "oesophagitis"])
    with pytest.raises(ConfigError):
        fu.thresholds_from_rows(tmp_path / "missing.csv", ["polyp"])


def test_a_model_with_rows_is_not_trained_or_scored_again(tmp_path: Path) -> None:
    (tmp_path / "E7").mkdir()
    fu._refuse_existing(tmp_path, "E7", ("val", "test", "test_unfiltered"))
    _rows(fu.rows_path(tmp_path, "E7", "test"), [("auroc", 0.5)])
    with pytest.raises(ConfigError, match="already has rows"):
        fu._refuse_existing(tmp_path, "E7", ("val", "test", "test_unfiltered"))


def test_the_aggregator_does_not_read_the_follow_up_rows(tmp_path: Path) -> None:
    from medcompress.evaluation.aggregate import classify_path

    for name in fu.ROWS_FILES.values():
        path = tmp_path / "exploratory" / fu.SUBDIR / "E5_magnitude" / name
        assert classify_path(path, tmp_path) is None
    assert set(fu.ROWS_FILES) == {"val", "test", "test_unfiltered"}


def test_a_test_split_is_set_as_the_cards_test_step_sets_it() -> None:
    config = {"evaluation": {"split": "val", "suites": ["clinical"]}, "paths": {"a": "b"}}
    changed = fu.split_config(config, "test_unfiltered")
    assert changed["evaluation"] == {"split": "test_unfiltered", "suites": ["clinical"]}
    assert config["evaluation"]["split"] == "val"  # the validation config is not touched


def _script():
    spec = importlib.util.spec_from_file_location(
        "fbr_followup_script", REPO / "scripts" / "fbr_followup.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_runs_the_reference_with_e5s_config_and_refuses_a_budget(
    tmp_path: Path,
) -> None:
    script = _script()
    args, run, config = script.parse(
        ["--exp", "E2", "--seed", "0", "--margins", "m.json", "--handoff-dir", str(tmp_path)]
    )
    assert run.experiment_tag == "E2" and run.budget is None
    assert config["recovery"] == load_config(experiment_config_path("E5"))["recovery"]
    with pytest.raises(SystemExit):
        script.parse(
            ["--exp", "E2", "--budget", "B2", "--margins", "m.json", "--handoff-dir", str(tmp_path)]
        )
    with pytest.raises(SystemExit):  # the whole run needs the hand-off folder
        script.parse(["--exp", "E7", "--budget", "B2", "--margins", "m.json"])
    args, run, _config = script.parse(
        [
            "--exp",
            "E5",
            "--variant",
            "magnitude",
            "--budget",
            "B2",
            "--margins",
            "m.json",
            "--smoke",
            "3",
        ]
    )
    assert args.smoke == 3 and run.experiment_tag == "E5:magnitude"
