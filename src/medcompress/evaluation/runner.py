"""Runs the evaluation suites for one run and writes results rows.

Probe suites (one forward pass per question, no free generation) and free-text suites
(greedy generation) are scored on one split of the prepared data: the validation split
during development, the test split only after the pre-registration is frozen. The test split
is the filtered test of D02 amendment 6; ``test_unfiltered`` (the same test with the removed
images added back) is scored when asked, for the sensitivity analysis, under the same lock.
Per-probe
outcomes are saved under ``paths.output_root`` (never committed) because paired
comparisons between arms need them; the summary rows go to ``metrics.csv``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from medcompress.evaluation import free_text, probe_suites
from medcompress.evaluation.probe_suites import Metric, ProbeOutcomes
from medcompress.utils.io import upsert_intervals

if TYPE_CHECKING:
    from medcompress.config import RunContext
    from medcompress.data.base import VQASample
    from medcompress.models.base import VLMWrapper

EVALUATION_SUITES: tuple[str, ...] = (
    "clinical",
    "small_findings",
    "rare_findings",
    "image_reliance",
    "calibration",
    "hallucination",
    "language",
    "blank_image",
    "mask_audit",
)
"""``blank_image`` and ``mask_audit`` are the two halves of ``image_reliance`` (answers on blank
images; lesion-mask audit). Student selection uses them separately; they are not run together
with ``image_reliance``, which already contains both."""
PROBE_SUITES = frozenset(
    {
        "clinical",
        "small_findings",
        "rare_findings",
        "calibration",
        "image_reliance",
        "blank_image",
        "mask_audit",
    }
)
FREE_TEXT_SUITES = frozenset({"hallucination", "language"})
SPLITS = ("val", "test", "test_unfiltered", "external_test")
TEST_SPLITS = frozenset({"test", "test_unfiltered", "external_test"})
"""Locked until the pre-registration is frozen."""
RUN_FILES_BY_SPLIT: Mapping[str, tuple[str, str]] = {
    "val": ("metrics.csv", "outcomes.npz"),
    "test": ("metrics_test.csv", "outcomes_test.npz"),
    "test_unfiltered": ("metrics_test_unfiltered.csv", "outcomes_test_unfiltered.npz"),
    "external_test": ("metrics_external.csv", "outcomes_external.npz"),
}
"""(results file, per-probe outcomes file) of each split. The test split has its own files, so
scoring it never overwrites the validation rows that Gate 2 and "best of E5/E6" are read from,
and the aggregation can keep the splits apart (the metric names are the same). The unfiltered
test (D02 amendment 6) has its own files too, so each model is scored on both tests. PolypGen,
the external co-primary test (RC-X2 part B, 2026-12-13), has its own as well."""
EXTERNAL_SPLIT = "external_test"
"""PolypGen (RC-X2 part B): images from ``paths.external_root``, the frozen set from
``paths.external_set``."""
PROBE_SAMPLE_SEED = 0
"""Fixed seed for capping probes per finding, so every arm and seed scores the same probes."""
_CHUNK = 32


@dataclass(frozen=True)
class EvalSettings:
    """Everything the suites need, read once from the config (None where a suite is off)."""

    suites: tuple[str, ...]
    split: str
    findings: tuple[str, ...]
    template: str | None
    display_names: Mapping[str, str]
    thresholds: tuple[float, ...] | None
    mask_findings: tuple[str, ...] | None
    groups: Mapping[str, tuple[str, ...]] | None
    pooling: str
    n_bins: int | None
    n_resamples: int | None
    alpha: float
    fill: int | None
    max_per_finding: int | None
    max_mask_probes: int | None
    max_new_tokens: int | None
    generation_samples: int | None
    mention_names: Mapping[str, str] = field(default_factory=dict)
    """Finding id -> the words searched for in free-text answers (``domain.finding_names``;
    the probe's ``display_names`` without them). Kept apart from the probe wording, so a
    display name with an article ("a polyp") does not hide "no polyps" in an answer."""


def _is_open(value: Any) -> bool:
    from medcompress.config import find_todos

    return value is None or bool(find_todos({"v": value}))


def resolve_settings(config: Mapping[str, Any]) -> EvalSettings:
    """Read the evaluation settings and check that the enabled suites have what they need.

    Raises:
        ConfigError: a setting an enabled suite needs is missing or still ``TODO``, a
            suite is unknown, or the test split is requested before the freeze.
    """
    from medcompress.config import ConfigError, load_config

    evaluation = config.get("evaluation", {})
    suites = tuple(evaluation.get("suites", EVALUATION_SUITES))
    unknown = [s for s in suites if s not in EVALUATION_SUITES]
    if unknown:
        raise ConfigError(f"unknown evaluation suites: {unknown}; use {list(EVALUATION_SUITES)}")
    split = str(evaluation.get("split", "val"))
    if split not in SPLITS:
        raise ConfigError(f"evaluation.split must be one of {SPLITS}, got {split!r}")
    if split == EXTERNAL_SPLIT:  # PolypGen: its own suites (decision of 2026-12-13)
        from medcompress.data.polypgen import EXTERNAL_SUITES

        suites = EXTERNAL_SUITES
    if split in TEST_SPLITS:
        table = load_config(config["components"]["finding_weights"])
        if _is_open(table.get("preregistration", {}).get("frozen_on")):
            raise ConfigError(
                f"the {split} split is locked until the pre-registration is frozen "
                "(preregistration.frozen_on is still open)"
            )
    domain = load_config(config["components"]["domain"])["domain"]
    check = config.get("image_reliance_check", {})
    wanted = set(suites)
    open_keys: set[str] = set()

    def need(name: str, value: Any) -> Any:
        if _is_open(value):
            open_keys.add(name)
        return value

    findings = need("domain.findings", domain.get("findings"))
    template = need("domain.probe.template", domain.get("probe", {}).get("template"))
    if not wanted & PROBE_SUITES:
        template = None
    resamples = None
    if "image_reliance" in wanted and wanted & {"blank_image", "mask_audit"}:
        raise ConfigError("image_reliance already contains blank_image and mask_audit")
    if wanted & {"clinical", "small_findings", "image_reliance", "mask_audit"}:
        resamples = need("evaluation.bootstrap_resamples", evaluation.get("bootstrap_resamples"))
    thresholds = mask_findings = groups = n_bins = fill = max_new = limit = None
    if "small_findings" in wanted:
        thresholds = domain.get("small_findings", {}).get("thresholds")
        if not thresholds:
            thresholds = "TODO"  # an empty list is as open as a placeholder
        need("domain.small_findings.thresholds", thresholds)
    if wanted & {"small_findings", "image_reliance", "mask_audit"}:
        mask_findings = need("image_reliance_check.mask_findings", check.get("mask_findings"))
    if "rare_findings" in wanted:
        members = domain.get("prevalence_groups", {})
        groups = {g: tuple(members.get(g) or ()) for g in ("common", "medium", "rare")}
        if not any(groups.values()):
            open_keys.add("domain.prevalence_groups")
    if "calibration" in wanted:
        n_bins = need("evaluation.calibration_bins", evaluation.get("calibration_bins"))
    if wanted & {"image_reliance", "blank_image", "mask_audit"}:
        fill = need("image_reliance_check.fill", check.get("fill"))
    if wanted & FREE_TEXT_SUITES:
        from medcompress.data.summary import resolve_max_new_tokens

        max_new = need(
            "evaluation.max_new_tokens", resolve_max_new_tokens(evaluation.get("max_new_tokens"))
        )
        if "generation_samples" not in evaluation:
            open_keys.add("evaluation.generation_samples")
        elif evaluation["generation_samples"] is not None:  # null means every row
            limit = need("evaluation.generation_samples", evaluation["generation_samples"])
    if open_keys:
        raise ConfigError(f"evaluation settings still open: {', '.join(sorted(open_keys))}")
    findings = tuple(findings)
    if split == EXTERNAL_SPLIT:  # PolypGen labels polyp only
        from medcompress.data.polypgen import EXTERNAL_FINDINGS

        if not set(EXTERNAL_FINDINGS) <= set(findings):
            raise ConfigError(f"{EXTERNAL_FINDINGS} must be in domain.findings")
        findings = EXTERNAL_FINDINGS
    if mask_findings is not None and not set(mask_findings) <= set(findings):
        raise ConfigError("image_reliance_check.mask_findings must be in domain.findings")
    if thresholds is not None and list(thresholds) != sorted(float(t) for t in thresholds):
        raise ConfigError("domain.small_findings.thresholds must be sorted")
    pooling = str(evaluation.get("rare_finding_pooling", "pooled"))
    return EvalSettings(
        suites=suites,
        split=split,
        findings=findings,
        template=template,
        display_names=dict(domain.get("probe", {}).get("display_names") or {}),
        thresholds=tuple(float(t) for t in thresholds) if thresholds is not None else None,
        mask_findings=tuple(mask_findings) if mask_findings is not None else None,
        groups=groups,
        pooling=pooling,
        n_bins=int(n_bins) if n_bins is not None else None,
        n_resamples=int(resamples) if resamples is not None else None,
        alpha=1.0 - float(evaluation.get("ci_level", 0.95)),
        fill=int(fill) if fill is not None else None,
        max_per_finding=check.get("max_probes_per_finding"),
        max_mask_probes=check.get("max_mask_probes"),
        max_new_tokens=int(max_new) if max_new is not None else None,
        generation_samples=int(limit) if limit is not None else None,
        mention_names=dict(
            domain.get("finding_names") or domain.get("probe", {}).get("display_names") or {}
        ),
    )


# ------------------------------------------------------------------- the model


def smoke_setting(config: Mapping[str, Any], key: str) -> Any:
    """A setting of the ``smoke`` section (RC-SMOKE's tiny runs; absent in every real run)."""
    return (config.get("smoke") or {}).get(key)


def smoke_subset(
    samples: Sequence[VQASample], findings: Sequence[str], per_label: int
) -> list[VQASample]:
    """RC-SMOKE: every row of the first images (in split order) that give each finding
    ``per_label`` positive and ``per_label`` negative images, plus one image with a mask, so
    the operating point of every finding can be fitted on a few probes."""
    need = {(f, label): per_label for f in findings for label in (True, False)}
    need_mask = 1
    chosen: list[str] = []
    for sample in samples:
        if sample.image_path in chosen:
            continue
        helps = [k for k in need if need[k] > 0 and k[0] in sample.findings
                 and bool(sample.findings[k[0]]) == k[1]]  # fmt: skip
        masked = need_mask > 0 and getattr(sample, "mask_path", None)
        if helps or masked:
            chosen.append(sample.image_path)
            for key in helps:
                need[key] -= 1
            if masked:
                need_mask -= 1
        if not any(need.values()) and need_mask <= 0:
            break
    keep = set(chosen)
    return [s for s in samples if s.image_path in keep]


def load_trained_student(
    config: Mapping[str, Any], tag: str, seed: int, side: int, *, device_map: Any = None
) -> VLMWrapper:
    """The student with the adapter that training run ``tag`` (``E1``, ``E2``) saved, merged.

    The compression arms start from this model, so the weights they prune and evaluate
    are the merged ones.
    """
    from medcompress.config import ConfigError, load_config, student_config_path
    from medcompress.models.loading import ModelSpec, load_adapter, load_model, require_on_gpu

    student = student_config_path(config)
    if _is_open(student):
        raise ConfigError("settings still open: model.config (the student, from S05b)")
    spec = ModelSpec.from_config(load_config(student))
    adapter = Path(config["paths"]["checkpoint_root"]) / tag.replace(":", "/") / f"seed{seed}"
    if not (adapter / "adapter").is_dir():  # checked first: no model download for nothing
        raise ConfigError(
            f"the {tag} seed {seed} adapter is not at {adapter / 'adapter'}: attach its hand-off "
            "dataset with --from <path> (or run its training card first)"
        )
    kwargs = {} if device_map is None else {"device_map": device_map}
    model = load_model(spec, allow_candidate=True, image_longest_side=side, **kwargs)
    model = load_adapter(model, adapter / "adapter", merge=True)
    require_on_gpu(model.module, f"{tag} seed {seed} student")
    return model


def load_run_model(config: Mapping[str, Any], run: RunContext, side: int) -> VLMWrapper:
    """Load the model that ``run`` evaluates (see :func:`_load_run_model`), and refuse it if
    any of it was offloaded from the GPU (2026-11-13: an offloaded run is invalid)."""
    from medcompress.models.loading import require_on_gpu

    model = _load_run_model(config, run, side)
    require_on_gpu(getattr(model, "module", model), f"the {run.experiment_tag} model")
    return model


def _load_run_model(config: Mapping[str, Any], run: RunContext, side: int) -> VLMWrapper:
    """Load the model that ``run`` evaluates.

    E0 is the teacher; E1 and E2 are the student with the adapter their training run
    saved (merged into the weights, as the compression arms start from it). The pruned
    arms (E5-E7, A1-A6) reload E2 of the same seed and replay the removal that stage 05
    saved. The post-training quantized arms (E3, E8, E9, E10Q) reload their parent and swap in the
    kernel modules of the saved codes (``compression/quantization/ptq.py``).
    """
    from medcompress.config import load_config
    from medcompress.models.loading import ModelSpec, load_model

    if run.experiment_id == "E0":
        spec = ModelSpec.from_config(load_config(config["components"]["teacher"]))
        quantization = (config.get("evaluation") or {}).get("teacher_quantization")
        # RC-TT1 records the nf4 teacher next to the fp16 one when rule 3 chose QLoRA
        return load_model(spec, image_longest_side=side, quantization=quantization or None)
    if run.experiment_id in ("E1", "E2", "E10"):  # E10: the 2B student of its own config
        return load_trained_student(config, run.experiment_tag, run.seed, side)
    from medcompress.registry import SCORE_UNITS, get_experiment

    if SCORE_UNITS in get_experiment(run.experiment_id).scripts:  # E5-E7, A1-A6
        from medcompress.compression.pruning.checkpoint import load_pruned
        from medcompress.compression.recovery import pruned_dir, require_pruned_matches_removal

        directory = pruned_dir(config, run)
        # H2's arm when its rerun removed other units (amendment of 2026-12-13, item 2)
        removal_root = (config.get("evaluation") or {}).get("removal_root")
        removal = run.run_dir(removal_root or config["paths"]["results_root"]) / "removal.json"
        require_pruned_matches_removal(directory, removal)  # not an earlier design's (2026-11-17)
        base = load_trained_student(config, "E2", run.seed, side)
        return load_pruned(base, directory)
    if run.experiment_id in ("E3", "E4", "E8", "E9", "E10Q"):
        from medcompress.compression.quantization.ptq import load_run_quantized

        return load_run_quantized(config, run, side)
    raise NotImplementedError(f"no model loader for {run.experiment_id}")


# ------------------------------------------------------------------- probes


def score_probes(
    model: VLMWrapper,
    samples: Sequence[VQASample],
    settings: EvalSettings,
    data_root: Path,
    *,
    blank_fill: int | None = None,
) -> ProbeOutcomes:
    """Score one yes/no probe per (image, finding); the probe set does not depend on the seed.

    With ``blank_fill`` every probe is scored a second time on a uniform image of that grey
    level (``yes_blank``).
    """
    from medcompress.evaluation.image_reliance import (
        _open,
        blank_image,
        subsample_per_finding,
        unique_image_probes,
    )

    assert settings.template is not None
    probes = subsample_per_finding(
        unique_image_probes(
            samples, settings.findings, settings.template, display_names=settings.display_names
        ),
        settings.max_per_finding,
        seed=PROBE_SAMPLE_SEED,
    )
    if not probes:
        raise ValueError("No labelled probes on this split.")
    area = {s.sample_id: s.lesion_area for s in samples}
    yes, margin, blank = [], [], []
    for start in range(0, len(probes), _CHUNK):
        part = probes[start : start + _CHUNK]
        questions = [p.question for p in part]
        scores = model.score_yes_no([Path(data_root) / p.image_path for p in part], questions)
        yes += [s.predicted == "yes" for s in scores]
        margin += [s.logp_yes - s.logp_no for s in scores]
        if blank_fill is not None:
            blanks = [blank_image(_open(data_root, p.image_path), blank_fill) for p in part]
            blank += [s.predicted == "yes" for s in model.score_yes_no(blanks, questions)]
    cluster = {s.sample_id: s.metadata.get("external_cluster") for s in samples}
    clusters = [cluster.get(p.sample_id) for p in probes]
    return ProbeOutcomes(
        sample_ids=tuple(p.sample_id for p in probes),
        findings=tuple(p.finding for p in probes),
        truth=np.array([p.present for p in probes], dtype=bool),
        yes=np.array(yes, dtype=bool),
        margin=np.array(margin, dtype=float),
        area=np.array([area.get(p.sample_id) or math.nan for p in probes], dtype=float),
        has_mask=np.array([p.mask_path is not None for p in probes], dtype=bool),
        yes_blank=np.array(blank, dtype=bool) if blank_fill is not None else None,
        clusters=np.array(clusters) if all(c is not None for c in clusters) else None,
    )


def metrics_from_summary(summary: Mapping[str, float]) -> list[Metric]:
    """Turn a dict with ``<name>_ci_low`` / ``<name>_ci_high`` entries (and, since the
    amendment of 2026-12-18, ``_ci_draws`` / ``_ci_undefined_draws``) into metrics."""
    from medcompress.evaluation.statistics import (
        CI_DRAWS,
        CI_SUFFIXES,
        CI_UNDEFINED,
        interval_status,
    )

    out = []
    for name, value in summary.items():
        if name.endswith(CI_SUFFIXES):
            continue
        low, high = summary.get(f"{name}_ci_low"), summary.get(f"{name}_ci_high")
        draws, undefined = summary.get(f"{name}{CI_DRAWS}"), summary.get(f"{name}{CI_UNDEFINED}")
        if draws is None or undefined is None:
            out.append(Metric(name, float(value), low, high))
            continue
        status = interval_status(int(draws), int(undefined))
        out.append(Metric(name, float(value), low, high, int(draws), int(undefined), status))
    return out


def _audit_kwargs(settings: EvalSettings, data_root: Path, seed: int) -> dict[str, Any]:
    assert settings.template is not None and settings.fill is not None
    return {
        "seed": seed,
        "data_root": data_root,
        "template": settings.template,
        "display_names": settings.display_names,
        "fill": settings.fill,
    }


def _mask_audit(
    model: VLMWrapper,
    samples: Sequence[VQASample],
    settings: EvalSettings,
    data_root: Path,
    seed: int,
) -> tuple[list[Metric], Any]:
    from medcompress.evaluation.image_reliance import mask_audit

    assert settings.mask_findings is not None and settings.n_resamples is not None
    audit = mask_audit(
        model,
        samples,
        findings=list(settings.mask_findings),
        max_probes=settings.max_mask_probes,
        subsample_seed=PROBE_SAMPLE_SEED,
        **_audit_kwargs(settings, data_root, seed),
    )
    summary = audit.summary(n_resamples=settings.n_resamples, seed=seed)
    return metrics_from_summary(summary), audit


def _image_reliance(
    model: VLMWrapper,
    samples: Sequence[VQASample],
    settings: EvalSettings,
    data_root: Path,
    seed: int,
) -> tuple[list[Metric], Any]:
    from medcompress.evaluation.image_reliance import reliance_metrics

    reliance = reliance_metrics(
        model,
        samples,
        findings=list(settings.findings),
        max_per_finding=settings.max_per_finding,
        subsample_seed=PROBE_SAMPLE_SEED,
        **_audit_kwargs(settings, data_root, seed),
    )
    audit_metrics, audit = _mask_audit(model, samples, settings, data_root, seed)
    return metrics_from_summary(reliance) + audit_metrics, audit


@dataclass
class EvaluationResult:
    """Metrics of the enabled suites plus the per-probe objects the callers may keep."""

    metrics: list[Metric]
    arrays: dict[str, np.ndarray]
    probes: ProbeOutcomes | None = None
    audit: Any = None


def probe_metrics(
    out: ProbeOutcomes,
    settings: EvalSettings,
    seed: int,
    thresholds: Mapping[str, float] | None = None,
) -> tuple[list[Metric], dict[str, float] | None]:
    """The metrics of the probe suites in ``settings.suites`` (clinical with its operating
    point, small findings, rare findings, calibration, blank image), from the scored probes
    alone, and the operating-point thresholds used (``None`` without the clinical suite).

    The evaluation computes them from the model's answers; ``check_saved_outcomes`` computes
    them again from a saved outcomes file (2026-12-06), with the same code.
    """
    wanted = set(settings.suites)
    metrics: list[Metric] = []
    fitted: dict[str, float] | None = None
    n, alpha = settings.n_resamples, settings.alpha
    if "clinical" in wanted:
        metrics += probe_suites.clinical_metrics(
            out, settings.findings, n_resamples=n, alpha=alpha, seed=seed
        )
        fitted = (
            dict(thresholds) if thresholds is not None
            else probe_suites.fit_thresholds(out, settings.findings)
        )  # fmt: skip
        small = "small_findings" in wanted
        metrics += probe_suites.operating_point_metrics(
            out, settings.findings, fitted,
            size_thresholds=settings.thresholds if small else None,
            mask_findings=settings.mask_findings if small else None,
            n_resamples=int(n or 10_000), alpha=alpha, seed=seed,
        )  # fmt: skip
    if "small_findings" in wanted:
        metrics += probe_suites.small_finding_metrics(
            out,
            settings.thresholds,
            settings.mask_findings,
            n_resamples=n,
            alpha=alpha,
            seed=seed,
        )
    if "rare_findings" in wanted:
        metrics += probe_suites.rare_finding_metrics(out, settings.groups, pooling=settings.pooling)
    if "calibration" in wanted:
        metrics += probe_suites.calibration_metrics(out, n_bins=settings.n_bins)
    if "blank_image" in wanted:
        metrics += probe_suites.blank_image_metrics(out)
    return metrics, fitted


def evaluate_model(
    model: VLMWrapper,
    samples: Sequence[VQASample],
    settings: EvalSettings,
    data_root: Path,
    seed: int,
    thresholds: Mapping[str, float] | None = None,
) -> EvaluationResult:
    """Score the suites in ``settings.suites`` for one model on ``samples``.

    ``thresholds``: the model's operating point (``probe_suites.fit_thresholds``), fitted on
    its validation probes; ``None`` fits them on these probes (the validation pass). The
    operating-point rows (``op_*``) and answers (``probe_yes_op``) come with the clinical suite.

    Used by the evaluation stage and by student selection (which keeps the per-probe
    answers for its paired bootstrap).
    """
    wanted = set(settings.suites)
    metrics: list[Metric] = []
    arrays: dict[str, np.ndarray] = {}
    out: ProbeOutcomes | None = None
    audit = None
    if wanted & (PROBE_SUITES - {"image_reliance", "mask_audit"}):
        out = score_probes(
            model,
            samples,
            settings,
            data_root,
            blank_fill=settings.fill if "blank_image" in wanted else None,
        )
        arrays |= {
            "probe_sample_ids": np.array(out.sample_ids),
            "probe_findings": np.array(out.findings),
            "probe_truth": out.truth,
            "probe_yes": out.yes,
            "probe_margin": out.margin,
            "probe_area": out.area,
            "probe_has_mask": out.has_mask,
        }
        if out.yes_blank is not None:
            arrays["probe_yes_blank"] = out.yes_blank
        probe_rows, fitted = probe_metrics(out, settings, seed, thresholds)
        metrics += probe_rows
        if fitted is not None:
            arrays["probe_yes_op"] = probe_suites.operating_point_answers(out, fitted)
            arrays["probe_op_threshold"] = np.array([fitted[f] for f in out.findings])
    subset = reliance_samples(samples)  # PolypGen: the frozen subset (amendment of 2026-12-14)
    capped = any("external_reliance" in s.metadata for s in samples)
    if capped and wanted & {"image_reliance", "mask_audit"}:  # reported with its size
        size = len({s.image_path for s in subset})
        metrics.append(Metric("reliance_subset_images", float(size)))
    if "image_reliance" in wanted:
        reliance, audit = _image_reliance(model, subset, settings, data_root, seed)
        metrics += reliance
    elif "mask_audit" in wanted:
        reliance, audit = _mask_audit(model, subset, settings, data_root, seed)
        metrics += reliance
    if audit is not None:
        arrays |= {
            "audit_sample_ids": np.array(audit.sample_ids),
            "audit_findings": np.array(audit.findings),
            "audit_original_yes": audit.original_yes,
            "audit_lesion_flip": audit.lesion_flip,
            "audit_random_flip": audit.random_flip,
            **audit.margins(),  # amendment of 2026-11-20 (the audit at the operating threshold)
        }
    arrays |= _cluster_arrays(samples, arrays)
    if wanted & FREE_TEXT_SUITES:
        rows_qa = free_text.sample_qa_rows(samples, settings.generation_samples, PROBE_SAMPLE_SEED)
        answers = free_text.generate_answers(
            model, rows_qa, data_root, max_new_tokens=int(settings.max_new_tokens)
        )
        if "language" in wanted:
            metrics += free_text.language_metrics(answers, [r.answer for r in rows_qa])
        if "hallucination" in wanted:
            metrics += free_text.hallucination_metrics(
                answers, rows_qa, settings.findings, settings.mention_names
            )
    return EvaluationResult(metrics, arrays, out, audit)


# --------------------------------------------------------------------- rows


def reliance_samples(samples: Sequence[VQASample]) -> list[VQASample]:
    """The samples the image-reliance passes and the mask audit run on: PolypGen's frozen
    subset of at most 1,000 images (amendment of 2026-12-14; ``external_reliance`` in the
    metadata); every sample of the internal tests, which carry no such flag."""
    return [s for s in samples if s.metadata.get("external_reliance", True)]


def split_data_root(config: Mapping[str, Any], split: str) -> Path:
    """Where the images of ``split`` are: PolypGen's root for the external test."""
    paths = config["paths"]
    return Path(paths["external_root"] if split == EXTERNAL_SPLIT else paths["data_root"])


def thresholds_root(config: Mapping[str, Any]) -> Path:
    """Where a run's validation rows (its operating point) are read: the results root, or
    ``evaluation.thresholds_root`` (H2's arm when its rerun's validation rows differ from the
    committed ones; amendment of 2026-12-13, item 2)."""
    evaluation = config.get("evaluation") or {}
    return Path(evaluation.get("thresholds_root") or config["paths"]["results_root"])


def _cluster_arrays(
    samples: Sequence[VQASample], arrays: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """``probe_clusters``, ``probe_centres``, ``audit_clusters``, ``audit_centres`` when the
    samples carry them (PolypGen: the bootstrap draws whole video sequences, and C4 can be left
    out); nothing for the internal tests."""
    meta = {s.sample_id: s.metadata for s in samples}
    if not meta or any("external_cluster" not in m for m in meta.values()):
        return {}
    out = {}
    for prefix in ("probe", "audit"):
        ids = arrays.get(f"{prefix}_sample_ids")
        if ids is not None:
            out[f"{prefix}_clusters"] = np.array([meta[str(i)]["external_cluster"] for i in ids])
            out[f"{prefix}_centres"] = np.array([meta[str(i)]["external_centre"] for i in ids])
    return out


def validation_thresholds(
    results_root: Path, run: RunContext, findings: Sequence[str]
) -> dict[str, float]:
    """The run's operating point from its committed validation rows (``op_threshold:<f>``).

    Every test split uses the thresholds fitted on the same model's validation probes,
    unchanged (pre-registration, 2026-11-06).

    Raises:
        ConfigError: the run's validation rows have no threshold for a finding.
    """
    import csv

    from medcompress.config import ConfigError
    from medcompress.evaluation.probe_suites import OP_THRESHOLD

    path = run.run_dir(Path(results_root)) / RUN_FILES_BY_SPLIT["val"][0]
    values: dict[str, float] = {}
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["metric"].startswith(f"{OP_THRESHOLD}:") and row["value"]:
                    values[row["metric"].split(":", 1)[1]] = float(row["value"])
    missing = [f for f in findings if f not in values or math.isnan(values[f])]
    if missing:
        raise ConfigError(
            f"the validation operating point of {run.experiment_tag} seed {run.seed} is not in "
            f"{path} ({', '.join(missing)}): evaluate it on validation first (or add it from "
            "its saved validation outcomes with scripts/rescore_probes.py)"
        )
    return {f: values[f] for f in findings}


def to_rows(metrics: Sequence[Metric], tag: str, budget: str, seed: int) -> list[dict[str, Any]]:
    """Results-schema rows. Undefined (NaN) metrics are left out and reported by the caller;
    a CI that does not contain its value (rare, tiny samples) is widened to contain it."""
    names = [m.name for m in metrics]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"metric names written twice: {duplicates}")
    rows = []
    for m in metrics:
        if math.isnan(m.value):
            continue
        row: dict[str, Any] = {
            "experiment": tag,
            "budget": budget,
            "seed": seed,
            "metric": m.name,
            "value": m.value,
        }
        if m.ci_low is not None and m.ci_high is not None:
            if not (math.isnan(m.ci_low) or math.isnan(m.ci_high)):
                row["ci_low"], row["ci_high"] = min(m.ci_low, m.value), max(m.ci_high, m.value)
        rows.append(row)
    return rows


def interval_records(
    metrics: Sequence[Metric], tag: str, budget: str, seed: int
) -> list[dict[str, Any]]:
    """One record per metric written with a bootstrap interval: its draws, the undefined ones,
    and ``reported`` or the "not estimable" reason. Metrics left out of the rows (NaN) are left
    out here too."""
    from medcompress.evaluation.statistics import REDUCED

    return [
        {"experiment": tag, "budget": budget, "seed": seed, "metric": m.name, "draws": m.draws,
         "undefined_draws": m.undefined_draws, "interval": m.interval}
        | ({REDUCED: dict(m.reduced_draws)} if m.reduced_draws is not None else {})
        for m in metrics
        if m.draws is not None and not math.isnan(m.value)
    ]  # fmt: skip


def split_samples(
    config: Mapping[str, Any], settings: Any
) -> tuple[Sequence[VQASample], dict[str, float]]:
    """The samples of ``settings.split`` as the evaluation scores them: the non-finite test
    images dropped (second amendment of 2026-11-13), and the smoke's subset under RC-SMOKE.
    Returns ``(samples, drop counts)``."""
    from medcompress.config import load_config
    from medcompress.data.nonfinite import drop_for_split
    from medcompress.data.prepared import load_prepared

    if settings.split == EXTERNAL_SPLIT:  # the frozen PolypGen set, checked against its record
        from medcompress.data.polypgen import load_external

        return drop_for_split(config, settings.split, load_external(config))
    paths = config["paths"]
    dataset = load_config(config["components"]["datasets"]["train_qa"])["dataset"]
    samples = load_prepared(
        Path(paths["data_root"]), dataset, Path(paths["private_root"]),
        unfiltered_test=settings.split == "test_unfiltered",
    )[settings.split]  # fmt: skip
    samples, drop_counts = drop_for_split(config, settings.split, samples)
    per_label = smoke_setting(config, "eval_images_per_label")
    if per_label is not None:  # RC-SMOKE only: a few images, every finding both ways
        samples = smoke_subset(samples, settings.findings, int(per_label))
    return samples, drop_counts


AUDIT_FILE = "audit_{split}.npz"
"""The mask audit's per-probe arrays, margins included, written by ``scripts/save_outcomes.py
--audit-only`` for a run evaluated before the margins were saved (amendment of 2026-11-20)."""
RESCORED_SUBDIR = "rescored"
"""``<output_root>/rescored/<run dir>/``: where ``save_outcomes`` writes. An attached outcomes
hand-off links the run's own output folder to a read-only dataset, so reruns go beside it; the
exploratory analysis finds both by the run path."""


def save_outcomes(
    config: Mapping[str, Any],
    run: RunContext | None,
    *,
    audit_only: bool = False,
    force: bool = False,
    model: VLMWrapper | None = None,
    samples: Sequence[VQASample] | None = None,
) -> Path:
    """Score a run again and write its per-probe outcomes to the output root, never to
    ``results/`` (amendment of 2026-11-20): the exploratory analyses need validation and test
    outcomes that earlier sessions did not keep, and the mask audit's margins.

    Without ``audit_only`` the split's outcomes file (:data:`RUN_FILES_BY_SPLIT`) is written; an
    existing one is kept unless ``force``. With ``audit_only`` only the mask audit runs and
    :data:`AUDIT_FILE` is written. Either way the recomputed rows are compared with the run's
    committed rows of that split and the largest difference is printed, and the audit's
    plain-answer flips are compared with the saved ones when a saved outcomes file is there.
    Returns the file written.
    """
    from medcompress.config import ConfigError

    settings = resolve_settings(config)
    if run is None:
        raise ConfigError("--exp is required")
    if audit_only:
        if "mask_audit" not in settings.suites and "image_reliance" not in settings.suites:
            raise ConfigError(f"{run.experiment_tag}: the evaluation has no mask audit")
        audit_suite = "mask_audit" if "mask_audit" in settings.suites else "image_reliance"
        settings = replace(settings, suites=(audit_suite,))
    paths = config["paths"]
    metrics_name, outcomes_name = RUN_FILES_BY_SPLIT[settings.split]
    saved_folder = run.run_dir(paths["output_root"])  # the evaluation's own (maybe attached)
    folder = Path(paths["output_root"]) / RESCORED_SUBDIR / run.run_dir("")
    name = AUDIT_FILE.format(split=settings.split) if audit_only else outcomes_name
    target = folder / name
    for existing in (target, *(() if audit_only else (saved_folder / outcomes_name,))):
        if existing.exists() and not force:
            raise ConfigError(f"{existing} exists; keep it (or pass --force to score again)")
    if samples is None:
        samples, _drops = split_samples(config, settings)
    thresholds = None
    if settings.split in TEST_SPLITS and "clinical" in settings.suites:
        thresholds = validation_thresholds(thresholds_root(config), run, settings.findings)
    if model is None:
        side = config.get("inputs", {}).get("image_longest_side")
        model = load_run_model(config, run, int(side))
    result = evaluate_model(model, samples, settings, split_data_root(config, settings.split),
                            run.seed, thresholds=thresholds)  # fmt: skip
    if not result.arrays:
        raise ValueError(f"{run.experiment_tag}: nothing to save for split {settings.split}")
    saved = saved_folder / outcomes_name
    if audit_only and saved.is_file():  # checked before anything is written
        with np.load(saved, allow_pickle=False) as old:
            if "audit_lesion_flip" in old.files:
                same = all(np.array_equal(old[k], result.arrays[k])
                           for k in ("audit_sample_ids", "audit_lesion_flip",
                                     "audit_random_flip"))  # fmt: skip
                print(f"audit flips {'equal' if same else 'DIFFER from'} the saved ones in "
                      f"{saved}", flush=True)  # fmt: skip
                if not same:
                    raise ValueError(f"the rerun audit differs from {saved}: nothing written")
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **result.arrays)
    committed = run.run_dir(paths["results_root"]) / metrics_name
    print(f"wrote {target}; {compare_with_committed(result.metrics, committed)}", flush=True)
    return target


def compare_with_committed(metrics: Sequence[Metric], committed: Path) -> str:
    """The largest difference between recomputed rows and the committed ones of a split."""
    import csv

    if not committed.is_file():
        return f"no committed rows at {committed} to compare with"
    with committed.open(encoding="utf-8", newline="") as handle:
        rows = {r["metric"]: float(r["value"]) for r in csv.DictReader(handle)}
    gaps = [
        (abs(m.value - rows[m.name]), m.name)
        for m in metrics
        if m.name in rows and not math.isnan(m.value) and not m.name.endswith("_seconds")
    ]
    if not gaps:
        return "no shared rows with the committed ones"
    worst = max(gaps)
    return f"{len(gaps)} rows compared with {committed.name}: largest difference {worst[0]:.3g} " \
           f"({worst[1]})"  # fmt: skip


OUTCOMES_TOLERANCE = 1e-9
"""The largest difference allowed between a metric recomputed from saved outcomes and its
committed value (as in ``scripts/rescore_probes.py``): the same arrays and the same code give
the same numbers, so anything above it means other outcomes or other code."""


def probe_outcomes_from_file(path: Path) -> ProbeOutcomes:
    """The scored probes of a saved ``outcomes*.npz`` (plain arrays, nothing pickled)."""
    with np.load(path, allow_pickle=False) as data:
        return probe_outcomes_from_arrays({name: data[name] for name in data.files})


def probe_outcomes_from_arrays(arrays: Mapping[str, np.ndarray]) -> ProbeOutcomes:
    """The scored probes from the ``probe_*`` arrays the evaluation saves."""
    blank, clusters = arrays.get("probe_yes_blank"), arrays.get("probe_clusters")
    return ProbeOutcomes(
        sample_ids=tuple(arrays["probe_sample_ids"].astype(str)),
        findings=tuple(arrays["probe_findings"].astype(str)),
        truth=arrays["probe_truth"].astype(bool),
        yes=arrays["probe_yes"].astype(bool),
        margin=arrays["probe_margin"].astype(float),
        area=arrays["probe_area"].astype(float),
        has_mask=arrays["probe_has_mask"].astype(bool),
        yes_blank=None if blank is None else blank.astype(bool),
        clusters=None if clusters is None else clusters.astype(str),
    )


@dataclass(frozen=True)
class OutcomesCheck:
    """What :func:`check_saved_outcomes` found for one split; no metric value is kept."""

    split: str
    compared: int
    largest_difference: float
    not_committed: int

    def line(self) -> str:
        """The printed line: counts and the largest difference only (test files)."""
        extra = (f"; {self.not_committed} recomputed rows are not in the committed file"
                 if self.not_committed else "")  # fmt: skip
        return (f"{self.split}: {self.compared} rows compared, largest difference "
                f"{self.largest_difference:.3g}{extra}")  # fmt: skip


def check_saved_outcomes(
    config: Mapping[str, Any],
    run: RunContext,
    split: str,
    *,
    committed_root: Path | None = None,
    tolerance: float | None = None,
) -> OutcomesCheck:
    """Recompute the probe-suite rows of ``split`` from the run's saved outcomes file and
    compare them with its committed results file (2026-12-06; the provenance check of the E10
    re-pack: X1 recorded no hashes, but its results files are committed).

    The rows are those :func:`probe_metrics` gives (clinical with the operating point at the
    committed validation thresholds, small findings, rare findings, calibration, blank image,
    as the settings enable them); the image-reliance, mask-audit and free-text rows need the
    model and are not recomputed, nor is any ``*_seconds`` row. Stops
    (:class:`~medcompress.config.ConfigError`) if nothing is shared with the committed file,
    if the probe count differs, or if a difference is above :data:`OUTCOMES_TOLERANCE`. No
    metric value is returned or printed.

    ``committed_root``: read the committed file from this results root instead of
    ``paths.results_root`` (a rerun writes over the clone's copy; amendment of 2026-12-13).
    ``tolerance``: the limit above which it stops (default :data:`OUTCOMES_TOLERANCE`);
    ``math.inf`` reports any difference without stopping.
    """
    import copy
    import csv

    from medcompress.config import ConfigError

    if split not in RUN_FILES_BY_SPLIT:
        raise ConfigError(f"unknown split {split!r}; use one of {sorted(RUN_FILES_BY_SPLIT)}")
    config = copy.deepcopy(dict(config))
    config.setdefault("evaluation", {})["split"] = split
    settings = resolve_settings(config)
    paths = config["paths"]
    metrics_name, outcomes_name = RUN_FILES_BY_SPLIT[split]
    outcomes = run.run_dir(paths["output_root"]) / outcomes_name
    committed_path = run.run_dir(committed_root or paths["results_root"]) / metrics_name
    limit = OUTCOMES_TOLERANCE if tolerance is None else tolerance
    for path, what in ((outcomes, "saved outcomes"), (committed_path, "committed results")):
        if not path.is_file():
            raise ConfigError(f"no {what} at {path}")
    thresholds = None
    if split in TEST_SPLITS and "clinical" in settings.suites:
        thresholds = validation_thresholds(
            Path(committed_root or paths["results_root"]), run, settings.findings
        )
    metrics, _ = probe_metrics(probe_outcomes_from_file(outcomes), settings, run.seed, thresholds)
    with committed_path.open(encoding="utf-8", newline="") as handle:
        committed = {r["metric"]: float(r["value"]) for r in csv.DictReader(handle) if r["value"]}
    recomputed = {m.name: m.value for m in metrics
                  if not math.isnan(m.value) and not m.name.endswith("_seconds")}  # fmt: skip
    shared = sorted(set(recomputed) & set(committed))
    if "n_probes_scored" not in shared:
        raise ConfigError(f"{committed_path.name} and {outcomes_name} share no probe count: "
                          "is it the run's results file?")  # fmt: skip
    gaps = [abs(recomputed[name] - committed[name]) for name in shared]
    found = OutcomesCheck(split, len(shared), max(gaps), len(set(recomputed) - set(committed)))
    if found.largest_difference > limit:
        raise ConfigError(f"{outcomes} does not reproduce {committed_path}: {found.line()} "
                          f"(above {limit:g})")  # fmt: skip
    return found


def run_evaluation(
    config: Mapping[str, Any],
    run: RunContext | None,
    *,
    model: VLMWrapper | None = None,
    samples: Sequence[VQASample] | None = None,
) -> None:
    """Stage entry point for ``scripts/06_evaluate.py``.

    Loads the model for ``run``, scores the enabled suites on ``evaluation.split`` of
    the prepared data and upserts the rows into ``<results_root>/<run dir>/metrics.csv``
    (validation), ``metrics_test.csv`` (test) or ``metrics_test_unfiltered.csv`` (the
    unfiltered test; :data:`RUN_FILES_BY_SPLIT`). The per-probe outcomes (needed for paired
    comparisons) are written to ``<output_root>/<run dir>/`` ``outcomes.npz``,
    ``outcomes_test.npz`` or ``outcomes_test_unfiltered.npz``. The external test set
    (EndoBench) is added in the final-evaluation stage.

    Used by: all experiments (E0-E9, A1-A6).
    """
    from medcompress.config import ConfigError
    from medcompress.utils.io import upsert_results

    settings = resolve_settings(config)
    if run is None:
        raise ConfigError("--exp is required")
    side = config.get("inputs", {}).get("image_longest_side")
    if model is None and _is_open(side):
        raise ConfigError("settings still open: inputs.image_longest_side")
    paths = config["paths"]
    data_root = split_data_root(config, settings.split)
    drop_counts: dict[str, float] = {}
    if samples is None:
        samples, drop_counts = split_samples(config, settings)
    thresholds = None
    if settings.split in TEST_SPLITS and "clinical" in settings.suites:
        thresholds = validation_thresholds(thresholds_root(config), run, settings.findings)
    if model is None:
        model = load_run_model(config, run, int(side))
    seed = run.seed
    started = time.perf_counter()
    result = evaluate_model(model, samples, settings, data_root, seed, thresholds=thresholds)
    seconds = time.perf_counter() - started  # compute used (appendix)
    metrics = [*result.metrics, Metric("evaluation_seconds", seconds),
               *(Metric(name, value) for name, value in drop_counts.items())]  # fmt: skip
    arrays = result.arrays
    budget = run.budget or ""
    rows = to_rows(metrics, run.experiment_tag, budget, seed)
    undefined = sorted(m.name for m in metrics if math.isnan(m.value))
    metrics_name, outcomes_name = RUN_FILES_BY_SPLIT[settings.split]
    target = run.run_dir(paths["results_root"]) / metrics_name
    upsert_results(rows, target)
    upsert_intervals(interval_records(metrics, run.experiment_tag, budget, seed), target)
    outcomes = run.run_dir(paths["output_root"]) / outcomes_name
    if arrays:
        outcomes.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(outcomes, **arrays)
    note = f"; undefined and left out: {', '.join(undefined)}" if undefined else ""
    print(f"wrote {len(rows)} rows to {target} (split {settings.split}){note}")
