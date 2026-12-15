"""The FBR study's follow-up: the carried recipe (sampling-only, margin coefficient 0) on the 7 B2
pruning arms and on the unpruned E2 reference, seed 0, each model evaluated once on each test
(pre-registration section 10, confirmation of 2026-12-07; ``docs/decisions/fbr_study_2026-11-22.md``
sections 15 and 16). Exploratory: the recovery data are a second factor beside the registered
recovery, never in its place.

One run (:func:`run_followup`), in this order:

1. the start model: the arm's pruned model rebuilt from E2 seed 0 and its committed
   ``removal.json`` (checked against the committed parameter count), or E2 seed 0 itself for the
   reference (no rebuild, no ``removal.json``);
2. the recipe: a new LoRA r16 with E5's recovery section, schedule ``f2209e77fd79f33c``, 157
   updates, 10 ordinary examples and 3 probe pairs per update, margin coefficient 0;
3. the adapter saved before merging; the merged model's validation margins scored; the merged
   model saved to a scratch folder and released;
4. the reload check: the start model built again, the saved adapter loaded and merged, the full
   validation pass run on it (thresholds fitted on all of validation, specificity 0.95,
   ``fit_thresholds``); its margins must reproduce step 3's within :data:`RELOAD_TOLERANCE`. If
   they do not, the scratch merged model is loaded instead, evaluated, and becomes the hand-off;
5. the hand-off (the adapter, or the merged model, with the validation margins it must
   reproduce, and the validation outcomes) exported **before** any test;
6. the filtered and the unfiltered test, each scored once with the validation thresholds,
   unchanged. A test whose rows file exists is refused: no model is evaluated twice on a test.

``--tests-only`` (:func:`run_followup_tests`) scores the tests a run did not reach from its
attached hand-off (the reload check first). ``--smoke N`` (:func:`run_followup_smoke`) runs N
updates through steps 3 and 4 (no rows, no hand-off) and reports the GPU peaks.

Nothing here writes into ``results/<run>``: the rows go to ``<out>/<label>/`` under names the
aggregator does not read (:data:`ROWS_FILES`), the arrays and the model to
``<output_root>/fbr_followup/<label>/`` and ``<checkpoint_root>/fbr_followup/<label>/seed0/``.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from medcompress.config import ConfigError, RunContext

SUBDIR = "fbr_followup"
REFERENCE = "E2"
"""The uncompressed reference: E2 seed 0 with the recipe (decision file, section 15.2)."""
REFERENCE_CONFIG = "E5"
"""The experiment config whose recovery section the reference trains with (section 15.2; the
recovery sections of the 7 arms are identical, ``tests/test_fbr_followup.py``)."""
ARMS: Mapping[str, tuple[str | None, ...]] = {
    "E5": ("magnitude", "activation", "taylor"),
    "E5R": (None,),
    "E6": (None,),
    "E7": (None,),
    "E7U": (None,),
}
"""The 7 B2 pruning arms of the follow-up (section 15.3)."""
MARGIN_COEFFICIENT = 0.0
"""Sampling-only, the carried recipe (section 16.2). Not an option."""
RELOAD_TOLERANCE = 0.05
"""The reload check (set by the agent and approved by the research lead, 2026-12-07, before any
follow-up run): the largest
absolute difference between a validation probe's yes-minus-no log-probability margin from the
trained, merged model and from the model rebuilt with the saved adapter. The same weights and
kernels give equal margins; fp16 rounding at margins near 10 is about 0.008."""
TAG = "sampling_only"
ROWS_FILES: Mapping[str, str] = {
    "val": "followup_metrics.csv",
    "test": "followup_metrics_test.csv",
    "test_unfiltered": "followup_metrics_test_unfiltered.csv",
}
"""The follow-up's rows (not ``metrics*.csv``: the aggregator reads those names as a registered
run's files)."""
OUTCOMES_FILES: Mapping[str, str] = {
    "val": "val/outcomes.npz",
    "test": "test/outcomes_test.npz",
    "test_unfiltered": "test/outcomes_test_unfiltered.npz",
}
TEST_ORDER: tuple[str, ...] = ("test", "test_unfiltered")
MODEL_RECORD = "followup_model.json"
RELOAD_FILE = "reload_check.npz"
TRAINING_FILE = "training.json"


class _Unit(NamedTuple):
    """A removed unit as the pruned checkpoint's manifest records it (its id)."""

    unit_id: str


def followup_label(run: RunContext) -> str:
    """``E5_magnitude``, ``E5R``, ``E7``, ... and ``E2`` for the reference."""
    return run.experiment_tag.replace(":", "_")


def check_arm(run: RunContext) -> None:
    """Refuse anything but the 7 B2 pruning arms and the E2 reference, at seed 0."""
    if run.seed != 0:
        raise ConfigError("the follow-up runs at seed 0")
    if run.experiment_id == REFERENCE:
        if run.budget or run.variant:
            raise ConfigError("the E2 reference takes no budget and no variant")
        return
    variants = ARMS.get(run.experiment_id)
    if variants is None or run.variant not in variants or run.budget != "B2":
        raise ConfigError(
            f"{run.experiment_tag} {run.budget}: the follow-up runs the 7 B2 pruning arms "
            "(E5 magnitude, activation, taylor; E5R; E6; E7; E7U) and the E2 reference"
        )


def rows_path(out: Path, label: str, split: str) -> Path:
    """The follow-up's rows file of ``label`` for ``split``."""
    return Path(out) / label / ROWS_FILES[split]


def model_dir(config: Mapping[str, Any], label: str) -> Path:
    """``<checkpoint_root>/fbr_followup/<label>/seed0``: the adapter (or the merged model),
    the validation margins it must reproduce and its record."""
    return Path(config["paths"]["checkpoint_root"]) / SUBDIR / label / "seed0"


def arrays_dir(config: Mapping[str, Any], label: str) -> Path:
    """``<output_root>/fbr_followup/<label>``: the outcomes and probe answers."""
    return Path(config["paths"]["output_root"]) / SUBDIR / label


def split_config(config: Mapping[str, Any], split: str) -> dict[str, Any]:
    """``config`` with ``evaluation.split`` set, as the card's test step sets it
    (``-o evaluation.split=<split>``)."""
    changed = copy.deepcopy(dict(config))
    changed["evaluation"] = {**(changed.get("evaluation") or {}), "split": split}
    return changed


def compare_margins(
    reference: np.ndarray, reloaded: np.ndarray, tolerance: float = RELOAD_TOLERANCE
) -> dict[str, Any]:
    """Whether ``reloaded`` reproduces ``reference``: the same length, non-finite at the same
    probes, and every finite difference at most ``tolerance`` (a NaN difference fails)."""
    a = np.asarray(reference, dtype=float)
    b = np.asarray(reloaded, dtype=float)
    if a.shape != b.shape:
        return {"ok": False, "reason": f"{a.shape} != {b.shape}", "probes": int(a.size)}
    finite_a, finite_b = np.isfinite(a), np.isfinite(b)
    mismatched = int((finite_a != finite_b).sum())
    both = finite_a & finite_b
    diff = np.abs(a[both] - b[both])
    largest = float(diff.max()) if diff.size else 0.0
    ok = mismatched == 0 and bool(np.all(diff <= tolerance)) and largest <= tolerance
    return {
        "ok": bool(ok),
        "probes": int(a.size),
        "nonfinite_mismatched": mismatched,
        "max_abs_difference": largest,
        "tolerance": float(tolerance),
    }


def thresholds_from_rows(path: Path, findings: Sequence[str]) -> dict[str, float]:
    """The operating point fitted on all of validation (``op_threshold:<finding>`` rows of the
    follow-up's validation rows file).

    Raises:
        ConfigError: the file or a finding's threshold is missing.
    """
    import csv

    from medcompress.evaluation.probe_suites import OP_THRESHOLD

    values: dict[str, float] = {}
    if Path(path).is_file():
        with Path(path).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["metric"].startswith(f"{OP_THRESHOLD}:") and row["value"]:
                    values[row["metric"].split(":", 1)[1]] = float(row["value"])
    missing = [f for f in findings if f not in values or math.isnan(values[f])]
    if missing:
        raise ConfigError(
            f"no validation threshold for {', '.join(missing)} in {path}: the "
            "model's validation pass comes first"
        )
    return {f: values[f] for f in findings}


def removal_unit_ids(config: Mapping[str, Any], run: RunContext) -> list[str]:
    """The committed ``removal.json``'s unit ids (none for the E2 reference)."""
    if run.experiment_id == REFERENCE:
        return []
    removal = run.run_dir(config["paths"]["results_root"]) / "removal.json"
    return list(json.loads(removal.read_text(encoding="utf-8"))["units"])


def start_model(config: Mapping[str, Any], run: RunContext) -> tuple[Any, dict[str, Any]]:
    """The model the recipe starts from: E2 seed 0 for the reference; otherwise the arm's
    pruned model before recovery, rebuilt and checked (``fbr.rebuild_pruned``)."""
    from medcompress.compression import fbr
    from medcompress.compression.recovery import _student_factory
    from medcompress.evaluation.efficiency import count_parameters

    if run.experiment_id == REFERENCE:
        model = _student_factory(config, run)()
        return model, {"units": 0, "parameters_after": count_parameters(model)}
    return fbr.rebuild_pruned(config, run)


def _group_size(config: Mapping[str, Any], run: RunContext, model: Any) -> int:
    """The channel-group size the merged model's manifest records: the arm's, or, for an arm
    that removes no MLP channel group (E6: whole layers, so the size is None), the value the
    registered recovery saves (``recovery.NO_CHANNEL_GROUPS``; ``load_pruned`` reads it back)."""
    if run.experiment_id == REFERENCE:
        return int(getattr(model, "mlp_channel_group_size", 128))
    from medcompress.compression.recovery import NO_CHANNEL_GROUPS, read_prune_settings

    group = read_prune_settings(config, run, need_protocol=False).scoring.mlp_channel_group_size
    return int(group or NO_CHANNEL_GROUPS)


def save_merged(config: Mapping[str, Any], run: RunContext, model: Any, directory: Path) -> Path:
    """The merged model as a pruned checkpoint (the removal as one step; none for E2), loaded
    back by ``pruning.checkpoint.load_pruned`` onto E2 seed 0."""
    from medcompress.compression.pruning.checkpoint import save_pruned

    ids = removal_unit_ids(config, run)
    steps = [[_Unit(u) for u in ids]] if ids else []
    return save_pruned(
        model, directory, steps, mlp_channel_group_size=_group_size(config, run, model)
    )


def load_merged(config: Mapping[str, Any], run: RunContext, directory: Path) -> Any:
    """The saved merged model, loaded back onto E2 seed 0."""
    from medcompress.compression.pruning.checkpoint import load_pruned
    from medcompress.compression.recovery import _student_factory

    return load_pruned(_student_factory(config, run)(), directory)


def load_with_adapter(config: Mapping[str, Any], run: RunContext, adapter: Path) -> Any:
    """The start model built again with the saved adapter loaded and merged."""
    from medcompress.models.loading import load_adapter

    model, _info = start_model(config, run)
    model = load_adapter(model, adapter, merge=True)
    model.module.eval()
    return model


def _release(model: Any) -> None:
    from medcompress.models.loading import release_model

    release_model(model)


def _validation(config: Mapping[str, Any]) -> tuple[Any, Any]:
    from medcompress.compression.fbr_stage import _validation_settings
    from medcompress.evaluation.runner import split_samples

    settings = _validation_settings(config)
    samples, _drops = split_samples(config, settings)
    return settings, samples


def _validation_margins(model: Any, config: Mapping[str, Any]) -> dict[str, np.ndarray]:
    from medcompress.evaluation.runner import score_probes

    settings, samples = _validation(config)
    scored = score_probes(model, samples, settings, Path(config["paths"]["data_root"]))
    return {
        "probe_sample_ids": np.array(scored.sample_ids),
        "probe_findings": np.array(scored.findings),
        "probe_margin": scored.margin,
    }


def _same_probes(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> bool:
    return list(a["probe_sample_ids"]) == list(b["probe_sample_ids"]) and list(
        a["probe_findings"]
    ) == list(b["probe_findings"])


def reload_check(
    reference: Mapping[str, np.ndarray],
    reloaded: Mapping[str, np.ndarray],
    tolerance: float = RELOAD_TOLERANCE,
) -> dict[str, Any]:
    """:func:`compare_margins` on the same validation probes (refused otherwise)."""
    if not _same_probes(reference, reloaded):
        return {"ok": False, "reason": "different validation probes"}
    return compare_margins(reference["probe_margin"], reloaded["probe_margin"], tolerance)


def _peak() -> int | None:
    from medcompress.models.smoke import peak_gpu_bytes

    return peak_gpu_bytes()


def _reset_peak() -> None:
    from medcompress.models.smoke import reset_peak

    reset_peak()


def _train(
    config: Mapping[str, Any], run: RunContext, margins_file: Path, stop_after: int | None
) -> tuple[Any, dict[str, Any], Any]:
    """Steps 1 and 2: the start model and the recipe (the pilot's control, coefficient 0)."""
    import dataclasses

    from medcompress.compression import fbr
    from medcompress.compression.distillation.offline_kd import (
        data_seed,
        examples_from_samples,
        require_teacher_records,
        training_pool,
    )
    from medcompress.compression.fbr_stage import _schedule, probe_answers_config
    from medcompress.compression.pruning.stage import load_train_samples
    from medcompress.models.teacher_cache import load_pinned_teacher_cache

    cache = json.loads(Path(margins_file).read_text(encoding="utf-8"))
    paths = config["paths"]
    data_root = Path(paths["data_root"])
    started = time.perf_counter()
    train = load_train_samples(config)
    excluded = set(cache.get("excluded", ()))
    schedule, _settings, settings, cfg = _schedule(config, train, exclude=excluded)
    full = _schedule(config, train, steps=int(cache["steps"]), exclude=excluded)[0]
    if full.fingerprint() != cache["schedule_fingerprint"]:
        raise ValueError(
            f"the probe schedule ({full.fingerprint()}) is not the one E2's margins "
            f"were cached for ({cache['schedule_fingerprint']})"
        )
    nonfinite = [k for k in full.unique_keys() if not math.isfinite(float(cache["margins"][k]))]
    if nonfinite:
        raise ConfigError(
            f"E2's margin cache has {len(nonfinite)} non-finite margin(s) on the "
            "schedule: attach the corrected cache (fbr-e2-margins-v2)"
        )
    settings = dataclasses.replace(settings, margin_coefficient=MARGIN_COEFFICIENT)
    model, rebuild = start_model(config, run)
    yes_id, no_id, _targets = fbr.canonical_answer_ids(model, probe_answers_config(config))
    if (yes_id, no_id) != (int(cache["yes_target_id"]), int(cache["no_target_id"])):
        raise ValueError(
            f"the canonical answer tokens ({yes_id}, {no_id}) are not the ones E2's "
            f"cache was made with ({cache['yes_target_id']}, "
            f"{cache['no_target_id']})"
        )
    print(f"start model {followup_label(run)}: {rebuild}", flush=True)
    records = {
        r.sample_id: r
        for r in load_pinned_teacher_cache(config, Path(paths["cache_root"]) / "teacher")
    }
    pool = training_pool(train, fbr.recovery_config(config).get("data_subset"), data_seed(config))
    examples = examples_from_samples(pool, data_root, records=records)
    require_teacher_records(pool, examples)
    setup_seconds = time.perf_counter() - started
    result = fbr.train_fbr(
        model,
        examples,
        schedule,
        cache["margins"],
        cfg,
        settings,
        (yes_id, no_id),
        data_root=data_root,
        seed=run.seed,
        stop_after_steps=stop_after,
        retries=fbr.SCALE_RETRIES,
    )
    for entry in result.step_log:
        print(
            f"update {entry['step']}: causes {entry['causes'] or ['none']}, retries "
            f"{entry['retries']}, skipped {entry['skipped']}, scale {entry['scale_before']} -> "
            f"{entry['scale_after']}",
            flush=True,
        )
    effective = result.steps - len(result.skipped_steps)
    print(
        f"recipe: {result.steps} updates, {effective} effective, skipped "
        f"{result.skipped_steps}, retried {result.retried_steps}",
        flush=True,
    )
    record = {
        "arm": run.experiment_tag,
        "label": followup_label(run),
        "recipe": TAG,
        "margin_coefficient": settings.margin_coefficient,
        "schedule": schedule.fingerprint(),
        "schedule_log": schedule.log,
        "start_model": rebuild,
        "setup_seconds": setup_seconds,
        "training": result.summary(),
    }
    return model, record, result


def _save_adapter_and_margins(
    config: Mapping[str, Any], run: RunContext, model: Any, folder: Path, scratch: Path
) -> dict[str, np.ndarray]:
    """Step 3: the adapter before merging, then the merged model's validation margins, then the
    merged model to ``scratch`` (released afterwards by the caller)."""
    from medcompress.compression.lora import merge_adapter, save_adapter

    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    save_adapter(model, folder / "adapter")
    merge_adapter(model)
    model.module.eval()
    margins = _validation_margins(model, config)
    np.savez_compressed(folder / RELOAD_FILE, **margins)
    if scratch.exists():
        shutil.rmtree(scratch)
    save_merged(config, run, model, scratch)
    return margins


def _reloaded_model(
    config: Mapping[str, Any],
    run: RunContext,
    folder: Path,
    scratch: Path | None,
    margins: Mapping[str, np.ndarray],
    tolerance: float,
    evaluate: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Step 4: the adapter reloaded onto a fresh start model and ``evaluate``d; the merged
    model from ``scratch`` instead when the margins differ (``scratch`` None: no fallback)."""
    model = load_with_adapter(config, run, folder / "adapter")
    evaluation = evaluate(model)
    check = reload_check(margins, evaluation.arrays, tolerance)
    check["model"] = "adapter"
    print(f"reload check (adapter): {check}", flush=True)
    if check["ok"]:
        return model, evaluation, check
    _release(model)
    if scratch is None:
        raise ValueError(
            f"the attached adapter does not reproduce its validation margins: " f"{check}"
        )
    model = load_merged(config, run, scratch)
    model.module.eval()
    evaluation = evaluate(model)
    fallback = reload_check(margins, evaluation.arrays, tolerance)
    print(f"reload check (merged model, the fallback): {fallback}", flush=True)
    if not fallback["ok"]:
        raise ValueError(
            f"neither the adapter nor the saved merged model reproduces the "
            f"validation margins: {check}; {fallback}"
        )
    merged = folder / "merged"
    shutil.move(str(scratch), str(merged))
    return model, evaluation, {**check, "fallback": fallback, "model": "merged"}


def _write_rows(
    evaluation: Any, metrics_extra: Sequence[Any], run: RunContext, label: str, path: Path
) -> int:
    from medcompress.evaluation.runner import to_rows
    from medcompress.utils.io import upsert_results

    rows = to_rows(
        [*evaluation.metrics, *metrics_extra], f"{TAG}:{label}", run.budget or "", run.seed
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    upsert_results(rows, path)
    return len(rows)


def _export(
    config: Mapping[str, Any],
    run: RunContext,
    label: str,
    handoff_root: Path,
    name: str,
    kind: str,
    items: Sequence[tuple[str, str]],
    extra: Mapping[str, Any],
) -> Path:
    from medcompress.utils.bundles import export_handoff, handoff_meta

    meta = handoff_meta(
        config,
        experiment=f"{TAG}:{label}",
        seed=run.seed,
        budget=run.budget,
        variant=run.variant,
        extra=extra,
    )
    bundle = export_handoff(config, items, Path(handoff_root) / name, kind=kind, meta=meta)
    print(f"hand-off {name}: {bundle.root} ({len(bundle.files)} files)", flush=True)
    return bundle.root


def _run_tests(
    config: Mapping[str, Any], run: RunContext, model: Any, out: Path, label: str
) -> dict[str, Any]:
    """Step 6: each test split once, with the thresholds of the validation rows, unchanged.
    Prints row counts only."""
    from medcompress.evaluation.probe_suites import Metric
    from medcompress.evaluation.runner import evaluate_model, resolve_settings, split_samples

    done: dict[str, Any] = {}
    data_root = Path(config["paths"]["data_root"])
    for split in TEST_ORDER:
        target = rows_path(out, label, split)
        if target.exists():
            print(f"{split}: {target} exists, not scored again", flush=True)
            continue
        changed = split_config(config, split)
        settings = resolve_settings(changed)
        thresholds = thresholds_from_rows(rows_path(out, label, "val"), settings.findings)
        samples, drops = split_samples(changed, settings)
        started = time.perf_counter()
        evaluation = evaluate_model(
            model, samples, settings, data_root, run.seed, thresholds=thresholds
        )
        seconds = time.perf_counter() - started
        extra = [
            Metric("evaluation_seconds", seconds),
            *(Metric(name, value) for name, value in drops.items()),
        ]
        array_file = arrays_dir(config, label) / OUTCOMES_FILES[split]
        array_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(array_file, **evaluation.arrays)
        count = _write_rows(evaluation, extra, run, label, target)
        done[split] = {"rows": count, "seconds": seconds}
        print(f"{split}: wrote {count} rows to {target}", flush=True)
    return done


def _refuse_existing(out: Path, label: str, splits: Sequence[str]) -> None:
    present = [str(rows_path(out, label, s)) for s in splits if rows_path(out, label, s).exists()]
    if present:
        raise ConfigError(
            f"{label} already has rows ({', '.join(present)}): the follow-up trains "
            "and evaluates each model once (use --tests-only for a test it did "
            "not reach)"
        )


def run_followup(
    config: Mapping[str, Any],
    arm: RunContext,
    *,
    margins_file: Path,
    out: Path,
    handoff_root: Path,
    scratch: Path | None = None,
    tolerance: float = RELOAD_TOLERANCE,
) -> Path:
    """The whole follow-up run of one model (steps 1-6 of the module docstring). ``arm``, not
    ``run``: the stage records its environment in its own ``training.json``."""
    from medcompress.compression.fbr import FBRSettings
    from medcompress.evaluation.fbr_analysis import ANSWERS_FILE, probe_answers
    from medcompress.evaluation.runner import evaluate_model
    from medcompress.utils.environment import environment_record

    check_arm(arm)
    label = followup_label(arm)
    out = Path(out)
    _refuse_existing(out, label, ("val", *TEST_ORDER))
    folder = model_dir(config, label)
    scratch = Path(scratch) if scratch else folder.parent / "merged_scratch"
    data_root = Path(config["paths"]["data_root"])
    model, record, result = _train(config, arm, margins_file, None)
    record["environment"] = environment_record()
    margins = _save_adapter_and_margins(config, arm, model, folder, scratch)
    _release(model)
    settings, samples = _validation(config)

    def evaluate(candidate: Any) -> Any:
        return evaluate_model(candidate, samples, settings, data_root, arm.seed)

    _reset_peak()
    started = time.perf_counter()
    model, evaluation, check = _reloaded_model(
        config, arm, folder, scratch, margins, tolerance, evaluate
    )
    answers = probe_answers(
        model, samples, settings, data_root, FBRSettings.load().decode_max_new_tokens
    )
    record["evaluation_seconds"] = time.perf_counter() - started
    record["evaluation_peak_gpu_bytes"] = _peak()
    record["reload_check"] = check
    if scratch.exists():
        shutil.rmtree(scratch)
    arrays = arrays_dir(config, label)
    (arrays / "val").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arrays / OUTCOMES_FILES["val"], **evaluation.arrays)
    np.savez_compressed(arrays / "val" / ANSWERS_FILE.format(split="val"), **answers)
    count = _write_rows(evaluation, [], arm, label, rows_path(out, label, "val"))
    print(f"validation pass: wrote {count} rows to {rows_path(out, label, 'val')}", flush=True)
    model_record = {
        "label": label,
        "model": check["model"],
        "reload_check": check,
        "units_removed": len(removal_unit_ids(config, arm)),
        "schedule": record["schedule"],
        "margin_coefficient": MARGIN_COEFFICIENT,
    }
    (folder / MODEL_RECORD).write_text(json.dumps(model_record, indent=1), encoding="utf-8")
    kind = "adapter" if check["model"] == "adapter" else "pruned"
    record["handoff"] = str(
        _export(
            config,
            arm,
            label,
            handoff_root,
            f"FBRF_{label}_seed0_model",
            kind,
            [
                ("checkpoint_root", f"{SUBDIR}/{label}/seed0"),
                ("output_root", f"{SUBDIR}/{label}/val"),
            ],
            {"model": check["model"], "reload_check": check},
        )
    )
    _write_training(out, label, record)
    record["tests"] = _run_tests(config, arm, model, out, label)
    _export(
        config,
        arm,
        label,
        handoff_root,
        f"FBRF_{label}_seed0_tests",
        "outcomes",
        [("output_root", f"{SUBDIR}/{label}/test")],
        {"splits": list(record["tests"])},
    )
    _write_training(out, label, record)
    return out / label


def _write_training(out: Path, label: str, record: Mapping[str, Any]) -> None:
    target = Path(out) / label / TRAINING_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")


def run_followup_tests(
    config: Mapping[str, Any],
    arm: RunContext,
    *,
    out: Path,
    handoff_root: Path,
    tolerance: float = RELOAD_TOLERANCE,
) -> Path:
    """The tests a run did not reach, from its attached model hand-off: the adapter (or the
    merged model) loaded, its validation margins checked against the saved ones, then each test
    whose rows file is missing, with the committed validation thresholds."""
    check_arm(arm)
    label = followup_label(arm)
    out = Path(out)
    if not rows_path(out, label, "val").exists():
        raise ConfigError(f"{label} has no validation rows in {out}: run the whole follow-up")
    missing = [s for s in TEST_ORDER if not rows_path(out, label, s).exists()]
    if not missing:
        raise ConfigError(f"{label} already has both test rows files: nothing to score")
    folder = model_dir(config, label)
    if not (folder / RELOAD_FILE).is_file():
        raise ConfigError(f"no model hand-off at {folder}: attach FBRF_{label}_seed0_model")
    saved = dict(np.load(folder / RELOAD_FILE, allow_pickle=False))
    if (folder / "merged").is_dir():
        model = load_merged(config, arm, folder / "merged")
        kind = "merged"
    else:
        model = load_with_adapter(config, arm, folder / "adapter")
        kind = "adapter"
    model.module.eval()
    check = {**reload_check(saved, _validation_margins(model, config), tolerance), "model": kind}
    print(f"reload check ({kind}): {check}", flush=True)
    if not check["ok"]:
        raise ValueError(f"the attached model does not reproduce its validation margins: {check}")
    tests = _run_tests(config, arm, model, out, label)
    _export(
        config,
        arm,
        label,
        handoff_root,
        f"FBRF_{label}_seed0_tests",
        "outcomes",
        [("output_root", f"{SUBDIR}/{label}/test")],
        {"splits": list(tests)},
    )
    target = Path(out) / label / TRAINING_FILE
    record = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
    record.setdefault("tests_only", []).append({"reload_check": check, "tests": tests})
    _write_training(out, label, record)
    return out / label


def run_followup_smoke(
    config: Mapping[str, Any],
    arm: RunContext,
    *,
    margins_file: Path,
    out: Path,
    updates: int,
    scratch: Path | None = None,
    tolerance: float = RELOAD_TOLERANCE,
) -> Path:
    """``updates`` recipe updates, the adapter saved, merged, its validation margins scored,
    the merged model saved and released, the adapter reloaded onto a fresh start model and its
    margins compared: the GPU peaks of training and of the reload, written to
    ``<out>/<label>/smoke.json``. No rows, no hand-off; the scratch folders are removed."""
    check_arm(arm)
    if updates < 1:
        raise ConfigError("--smoke needs at least 1 update")
    label = followup_label(arm)
    work = Path(scratch) if scratch else model_dir(config, label).parent / "smoke"
    folder, merged = work / "model", work / "merged"
    model, record, result = _train(config, arm, margins_file, updates)
    margins = _save_adapter_and_margins(config, arm, model, folder, merged)
    _release(model)
    _reset_peak()
    model = load_with_adapter(config, arm, folder / "adapter")
    check = reload_check(margins, _validation_margins(model, config), tolerance)
    reload_peak = _peak()
    _release(model)
    total = _gpu_total()
    smoke = {
        "label": label,
        "updates": result.steps,
        "skipped": result.skipped_steps,
        "seconds_per_update": result.seconds_per_update,
        "training_peak_gpu_bytes": result.peak_gpu_bytes,
        "reload_peak_gpu_bytes": reload_peak,
        "gpu_total_bytes": total,
        "reload_check": check,
        "start_model": record["start_model"],
        "merged_bytes": sum(p.stat().st_size for p in merged.rglob("*") if p.is_file()),
    }
    shutil.rmtree(work)
    target = Path(out) / label / "smoke.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(smoke, indent=1), encoding="utf-8")
    print(
        f"smoke {label}: training peak {result.peak_gpu_bytes} bytes, reload peak "
        f"{reload_peak} bytes, GPU total {total} bytes; reload check {check}",
        flush=True,
    )
    return target


def _gpu_total() -> int | None:
    from medcompress.models.smoke import cuda_available

    if not cuda_available():
        return None
    import torch

    return int(torch.cuda.get_device_properties(0).total_memory)


# ----------------------------------------------------------------------------- rebuild check


def rebuild_check(config: Mapping[str, Any], arm: RunContext) -> dict[str, Any]:
    """The CPU rebuild check (section 15.3): the arm's pruned model rebuilt from E2 seed 0 and
    its committed ``removal.json`` has the committed parameter count and removed parameters per
    layer (``fbr.rebuild_pruned`` raises otherwise)."""
    check_arm(arm)
    if arm.experiment_id == REFERENCE:
        raise ConfigError("the E2 reference is not rebuilt")
    model, info = start_model(config, arm)
    _release(model)
    print(f"rebuild check {arm.experiment_tag} B2: {info}", flush=True)
    return info
