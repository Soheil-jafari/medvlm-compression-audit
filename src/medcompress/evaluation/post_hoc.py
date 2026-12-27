"""The GPU stages of the amendment of 2026-12-27 (post hoc, exploratory; ``post_hoc_models.py``).

* :func:`quantize_seed`: E3 ``w8`` or ``w4`` from E2 seed 1 or 2, with seed 0's exact settings and
  seed 0's calibration set (not the seed's own). Both are checked against seed 0's saved model
  before anything is quantized. A non-finite calibration input stops the stage, as at seed 0; no
  image is replaced.
* :func:`evaluate_internal`: that model on validation (its thresholds), then on both internal
  tests with those thresholds.
* :func:`evaluate_external`: a post hoc model on PolypGen: the frozen set, drop list, subset and
  passes of RC-X2S (the same ``split_samples`` and ``evaluate_model``). A follow-up model must
  first reproduce its saved validation margins (``fbr_followup.reload_check``); its thresholds are
  its committed validation rows'. A quantized seed's are those of its own validation outcomes.

Rows and outcomes go where ``post_hoc_models`` says. A split that already has rows is refused: no
model is scored twice.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from medcompress.config import ConfigError, RunContext
from medcompress.evaluation.runner import EXTERNAL_SPLIT, RUN_FILES_BY_SPLIT
from medcompress.post_hoc_models import EXTERNAL, INTERNAL, POST_HOC_MODELS, SUBDIR, PostHocModel

INTERNAL_SPLITS: tuple[str, ...] = ("val", "test", "test_unfiltered")


def model_of(arm: RunContext, recipe: bool) -> PostHocModel:
    """The post hoc model of ``arm``; anything outside the amendment's list is refused."""
    for model in POST_HOC_MODELS:
        if model.recipe == recipe and model.run.context == arm:
            return model
    raise ConfigError(f"{arm.run_dir('').as_posix()}{' with the recipe' if recipe else ''} is not "
                      "one of the post hoc models (amendment of 2026-12-27)")  # fmt: skip


def rows_file(results_root: Path | str, model: PostHocModel, split: str) -> Path:
    """The rows of ``model`` on ``split`` (a name the aggregator does not read)."""
    return Path(results_root) / "exploratory" / SUBDIR / model.label / f"post_hoc_{split}.csv"


def outcomes_file(output_root: Path | str, model: PostHocModel, split: str) -> Path:
    """The per-probe outcomes of ``model`` on ``split``."""
    part = EXTERNAL if split == EXTERNAL_SPLIT else INTERNAL
    return Path(output_root) / SUBDIR / model.label / part / RUN_FILES_BY_SPLIT[split][1]


# ------------------------------------------------------------------ part B: quantize


def check_as_seed0(config: Mapping[str, Any], arm: RunContext, calibration_ids: Sequence[str],
                   calibration_seed: int) -> None:  # fmt: skip
    """Stop unless the settings and the calibration images are those in the manifest of the saved
    model of ``calibration_seed``. Prints counts only."""
    from dataclasses import asdict

    from medcompress.compression.quantization.ptq import MANIFEST_NAME, PTQRecipe, quantized_dir

    first = RunContext(arm.experiment_id, seed=calibration_seed, variant=arm.variant)
    path = quantized_dir(config, first) / MANIFEST_NAME
    if not path.is_file():
        raise ConfigError(f"seed {calibration_seed}'s quantized model is not attached ({path}): "
                          "its manifest names the settings and the calibration images")  # fmt: skip
    saved = json.loads(path.read_text(encoding="utf-8"))
    now = json.loads(json.dumps(asdict(PTQRecipe.from_config(config, arm.variant))))
    differ = sorted(k for k, v in saved["recipe"].items() if now.get(k) != v)
    if differ:
        raise ConfigError(f"settings differ from seed {calibration_seed}'s: {', '.join(differ)}")
    if list(saved["calibration_sample_ids"]) != list(calibration_ids):
        raise ConfigError(f"the calibration images are not seed {calibration_seed}'s "
                          f"({len(saved['calibration_sample_ids'])} there, {len(calibration_ids)} "
                          "here)")  # fmt: skip
    print(f"calibration set: {len(calibration_ids)} images, seed {calibration_seed}'s, in its "
          f"order; settings: seed {calibration_seed}'s ({len(saved['recipe'])} fields)",
          flush=True)  # fmt: skip


def quantize_seed(
    config: Mapping[str, Any],
    arm: RunContext,
    *,
    calibration_seed: int,
    model: Any = None,
    train: Sequence[Any] | None = None,
) -> None:
    """Part B's quantization of one E2 seed (module docstring). ``arm``, not ``run``: the stage
    must not write an environment file into the run's registered folder."""
    from medcompress.compression.pruning.stage import load_train_samples
    from medcompress.compression.quantization.ptq import (
        PTQRecipe,
        calibration_model,
        run_quantization,
    )
    from medcompress.data.calibration import calibration_set

    target = rows_file(config["paths"]["results_root"], model_of(arm, False), "val")
    if target.exists():
        raise ConfigError(f"{target} exists: this seed was already quantized and scored")
    samples = load_train_samples(config) if train is None else train
    size = PTQRecipe.from_config(config, arm.variant).calibration_size
    if size is None:
        raise ConfigError(f"{arm.experiment_tag} has no calibration set")
    chosen = calibration_set(config, samples, size, calibration_seed, calibration_model(arm))
    check_as_seed0(config, arm, [s.sample_id for s in chosen], calibration_seed)
    run_quantization(config, arm, model=model, train=samples, calibration_seed=calibration_seed,
                     rows_file=target.with_name("quantization.csv"))  # fmt: skip


# ------------------------------------------------------------------ scoring


def _score(
    config: Mapping[str, Any], model: PostHocModel, loaded: Any, split: str,
    thresholds: Mapping[str, float] | None, tag: str,
) -> None:  # fmt: skip
    """One split: the evaluation of the registered runs, written to the post hoc places."""
    from medcompress.compression.fbr_followup import split_config
    from medcompress.evaluation.probe_suites import Metric
    from medcompress.evaluation.runner import (
        evaluate_model,
        interval_records,
        resolve_settings,
        split_data_root,
        split_samples,
        to_rows,
    )
    from medcompress.utils.io import upsert_intervals, upsert_results

    changed = split_config(config, split)
    settings = resolve_settings(changed)
    samples, drops = split_samples(changed, settings)
    run = model.run.context
    started = time.perf_counter()
    result = evaluate_model(loaded, samples, settings, split_data_root(changed, split), run.seed,
                            thresholds=thresholds)  # fmt: skip
    seconds = time.perf_counter() - started
    metrics = [*result.metrics, Metric("evaluation_seconds", seconds),
               *(Metric(name, value) for name, value in drops.items())]  # fmt: skip
    outcomes = outcomes_file(config["paths"]["output_root"], model, split)
    outcomes.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outcomes, **result.arrays)
    target = rows_file(config["paths"]["results_root"], model, split)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = to_rows(metrics, tag, run.budget or "", run.seed)
    upsert_results(rows, target)
    upsert_intervals(interval_records(metrics, tag, run.budget or "", run.seed), target)
    print(f"{model.key} {split}: wrote {len(rows)} rows, {seconds / 60:.1f} min", flush=True)


def _refuse_scored(config: Mapping[str, Any], model: PostHocModel, splits: Sequence[str]) -> None:
    root = config["paths"]["results_root"]
    found = [s for s in splits if rows_file(root, model, s).exists()]
    if found:
        raise ConfigError(f"{model.key} already has rows for {', '.join(found)}: no model is "
                          "scored twice")  # fmt: skip


def thresholds_from_outcomes(path: Path, findings: Sequence[str]) -> dict[str, float]:
    """The operating point a validation pass fitted, from its saved outcomes
    (``probe_op_threshold``, one per finding)."""
    if not Path(path).is_file():
        raise ConfigError(f"no validation outcomes at {path}: they hold the model's thresholds")
    with np.load(path, allow_pickle=False) as data:
        names, values = data["probe_findings"].astype(str), data["probe_op_threshold"]
    found = {f: np.unique(values[names == f]) for f in findings}
    bad = [f for f, v in found.items() if len(v) != 1 or math.isnan(float(v[0]))]
    if bad:
        raise ConfigError(f"no single validation threshold for {', '.join(bad)} in {path}")
    return {f: float(v[0]) for f, v in found.items()}


def _load(config: Mapping[str, Any], arm: RunContext) -> Any:
    from medcompress.evaluation.runner import load_run_model

    return load_run_model(config, arm, int(config["inputs"]["image_longest_side"]))


def _findings(config: Mapping[str, Any], split: str) -> Sequence[str]:
    from medcompress.compression.fbr_followup import split_config
    from medcompress.evaluation.runner import resolve_settings

    return resolve_settings(split_config(config, split)).findings


def evaluate_internal(config: Mapping[str, Any], arm: RunContext, *, model: Any = None) -> None:
    """Part B: one quantized seed on validation and both internal tests, loaded once."""
    mine = model_of(arm, False)
    _refuse_scored(config, mine, INTERNAL_SPLITS)
    loaded = _load(config, arm) if model is None else model
    _score(config, mine, loaded, "val", None, arm.experiment_tag)
    saved = outcomes_file(config["paths"]["output_root"], mine, "val")
    for split in INTERNAL_SPLITS[1:]:
        fitted = thresholds_from_outcomes(saved, _findings(config, split))
        _score(config, mine, loaded, split, fitted, arm.experiment_tag)


def evaluate_external(
    config: Mapping[str, Any], arm: RunContext, *, recipe: bool, model: Any = None
) -> None:
    """Parts A and B: one post hoc model on PolypGen."""
    from medcompress.compression import fbr_followup as fu

    mine = model_of(arm, recipe)
    _refuse_scored(config, mine, (EXTERNAL_SPLIT,))
    paths, findings = config["paths"], _findings(config, EXTERNAL_SPLIT)
    if not recipe:
        saved = outcomes_file(paths["output_root"], mine, "val")
        fitted = thresholds_from_outcomes(saved, findings)
        loaded = _load(config, arm) if model is None else model
        _score(config, mine, loaded, EXTERNAL_SPLIT, fitted, arm.experiment_tag)
        return
    label = fu.followup_label(arm)
    committed = Path(paths["results_root"]) / "exploratory" / fu.SUBDIR
    fitted = fu.thresholds_from_rows(fu.rows_path(committed, label, "val"), findings)
    folder = fu.model_dir(config, label)
    if not (folder / fu.RELOAD_FILE).is_file():
        raise ConfigError(f"no follow-up model at {folder}: attach its dataset")
    margins = dict(np.load(folder / fu.RELOAD_FILE, allow_pickle=False))
    if model is not None:
        loaded = model
    elif (folder / "merged").is_dir():
        loaded = fu.load_merged(config, arm, folder / "merged")
    else:
        loaded = fu.load_with_adapter(config, arm, folder / "adapter")
    loaded.module.eval()
    again = fu._validation_margins(loaded, fu.split_config(config, "val"))
    check = fu.reload_check(margins, again)
    print(f"reload check {mine.key}: {check}", flush=True)
    if not check["ok"]:
        raise ValueError(f"{mine.key} does not reproduce its saved validation margins: {check}")
    _score(config, mine, loaded, EXTERNAL_SPLIT, fitted, f"{fu.TAG}:{label}")
