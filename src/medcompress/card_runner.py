"""The unattended run of one card (``scripts/run_card.py``, Kaggle "Save & Run All").

In order: refuse a card that is not ``ready``; check the libraries and the GPUs; verify the
attached shared data and hand-offs once and check that everything the card reads is there;
run each step as a child process (its output goes to the log and the screen); export the
hand-offs other accounts need; copy the results files to commit into one folder; and write
the text of the card's section 6 to ``<out>/run_report_<card>.md`` and the screen.

A step that waits on an open setting (exit code 4) stops the card unless the step is
optional; any other failure stops it. What finished before is kept and reported.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medcompress.cards import CardPlan, Need
from medcompress.config import experiment_config_path
from medcompress.handoffs import handoff_items
from medcompress.utils import bundles

CONFIG_INCOMPLETE = 4
PAUSED = 8  # cli.PAUSED_EXIT_CODE: a training stopped on the session limit, state saved
INPUT_CHECK_FAILED = 5
ENVIRONMENT_FAILED = 6
RESULT_DIRS: tuple[str, ...] = ("results", "paper", "docs/results")
"""Committed outputs a card may write (only results files; never data or checkpoints)."""


@dataclass
class StepOutcome:
    label: str
    status: (
        str  # ok | skipped | waiting on a setting (optional step) | stopped: setting open | failed
    )
    code: int | None = None
    seconds: float = 0.0


@dataclass
class Session:
    """What one card run did, for its report."""

    plan: CardPlan
    out: Path
    started_utc: str
    commit: str | None = None
    environment: list[str] = field(default_factory=list)
    gpus: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    steps: list[StepOutcome] = field(default_factory=list)
    handoffs: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    unusual: list[str] = field(default_factory=list)
    peaks: list[str] = field(default_factory=list)
    failure: str | None = None
    """Why the run stopped before its steps (input or environment check), if it did."""
    label: str | None = None
    """The run's label (``RC-E5_seed0_magnitude_B1``): the report's and the results zip's name
    (2026-11-29); the card's tag when not set."""
    dataset: str | None = None
    """What happened to ``--save-dataset`` (saved, skipped and why, or failed), for the report."""
    log_path: Path | None = None
    """The card log this run writes (the results zip holds it)."""

    @property
    def ok(self) -> bool:
        """True only when the run got to its steps and every one ended well (never for an empty
        step list: a run that stopped at an input or environment check did nothing)."""
        if self.failure is not None or not self.steps:
            return False
        return all(s.status in ("ok", "skipped", "waiting on a setting") for s in self.steps)

    @property
    def outcome(self) -> str:
        """``all steps ok`` or ``FAILED: <reason>`` for the report."""
        if self.ok:
            return "all steps ok"
        if self.failure is not None:
            return f"FAILED: {self.failure}"
        bad = [s for s in self.steps if s.status not in ("ok", "skipped", "waiting on a setting")]
        if bad and bad[0].status == "paused":
            return (f"PAUSED: {bad[0].label} saved its state on the session limit; run the card "
                    "again with the resume hand-off attached")  # fmt: skip
        if bad:
            return f"FAILED: {bad[0].label}: {bad[0].status} (exit code {bad[0].code})"
        return "FAILED: no step ran"


def session_env(
    out: Path, gpus: int, base: Mapping[str, str] | None = None, *, quantization: bool = False
) -> dict[str, str]:
    """The environment of every step: path roots under ``out``, the Hugging Face cache, GPUs.
    Quantization cards also get PyTorch's expandable segments, so freed GPTQ matrices leave
    no fragments that a later 1.34 GiB matrix cannot use (E9, 2026-11-13; no effect on the
    numbers)."""
    env = dict(os.environ if base is None else base)
    out = Path(out)
    env.setdefault("MEDCOMPRESS_CHECKPOINT_ROOT", str(out / "checkpoints"))
    env.setdefault("MEDCOMPRESS_CACHE_ROOT", str(out / "cache"))
    env.setdefault("MEDCOMPRESS_OUTPUT_ROOT", str(out / "outputs"))
    if Path("/kaggle").is_dir():
        env.setdefault("HF_HOME", "/kaggle/temp/hf")
    if gpus == 1:
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")  # a one-GPU card uses the first T4 only
    if quantization:
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def need_path(need: Need, config: Mapping[str, Any]) -> Path | None:
    """Where a need must be after the hand-offs are linked (``None``: not one path)."""
    if need.items:
        root, rel = need.items[0]
        return Path(str(config["paths"][root])) / rel
    if need.text or need.kind == "outcomes":
        return None
    run = need.run.context if need.run is not None else None
    root, rel = handoff_items(need.kind, config, run)[0]
    return Path(str(config["paths"][root])) / rel


def wanted_items(plan: CardPlan, config: Mapping[str, Any]) -> tuple[set[tuple[str, str]], bool]:
    """``(items, any_outcomes)``: the ``(path root, relative path)`` items the plan reads (its
    needs, the adapters and pruned models that let a step be skipped, and the resume state of
    its training runs), and whether it reads outcomes (which are not single paths)."""
    needs = list(plan.needs)
    for step in plan.steps:
        if step.skip_if_present is not None:
            needs.append(step.skip_if_present)
            if step.skip_if_present.kind == "adapter" and step.skip_if_present.run is not None:
                needs.append(Need("resume", step.skip_if_present.run))
        if step.skip_if_pruned is not None:
            needs.append(Need("pruned", step.skip_if_pruned))
    items: set[tuple[str, str]] = set()
    outcomes = False
    for need in needs:
        if need.items:
            items.update(need.items)
            continue
        if need.text or need.kind == "outcomes":
            outcomes = True
            continue
        run = need.run.context if need.run is not None else None
        try:
            items.update(handoff_items(need.kind, config, run))
        except Exception:  # noqa: BLE001 - a need the config cannot place is checked later
            continue
    return items, outcomes


def _related(a: str, b: str) -> bool:
    pa, pb = Path(a), Path(b)
    return pa == pb or pa.is_relative_to(pb) or pb.is_relative_to(pa)


def select_handoffs(
    plan: CardPlan, config: Mapping[str, Any], paths: Sequence[Path]
) -> tuple[list[Path], list[str]]:
    """``(needed, ignored)``: the attached hand-offs this plan reads, and a note for each other
    one. An extra hand-off (another seed's adapter, say) is ignored, never attached, so it
    cannot stop the run. A manifest that cannot be read is kept, so its check says why."""
    items, outcomes = wanted_items(plan, config)
    needed, ignored = [], []
    for path in paths:
        try:
            bundle = bundles.read_bundle(path)
        except bundles.BundleError:
            needed.append(path)
            continue
        if bundle.kind == "outcomes" and outcomes:
            needed.append(path)
            continue
        held = [(i.get("root", ""), i.get("path", "")) for i in bundle.items]
        if any(r == wr and _related(p, wp) for r, p in held for wr, wp in items):
            needed.append(path)
        else:
            ignored.append(f"{bundle.label} at {path}: not read by {plan.card}; ignored")
    return needed, ignored


def _option(argv: Sequence[str], *names: str) -> list[str]:
    """The values given to any of ``names`` in ``argv`` (``--exp E10Q`` or ``--exp=E10Q``)."""
    values = []
    for i, token in enumerate(argv):
        for name in names:
            if token == name and i + 1 < len(argv):
                values.append(argv[i + 1])
            elif token.startswith(name + "="):
                values.append(token.split("=", 1)[1])
    return values


def step_config_source(step: Any) -> tuple[str, tuple[str, ...]]:
    """``(config, overrides)`` a step's script resolves, as ``medcompress.cli.resolve_config``
    does: ``--config`` if given, else the config of ``--exp``, else ``base.yaml``."""
    argv = list(step.argv[1:])
    overrides = tuple(_option(argv, "-o", "--override"))
    named = _option(argv, "--config")
    if named:
        return named[-1], overrides
    exp = _option(argv, "--exp")
    if exp:
        return str(experiment_config_path(exp[-1])), overrides
    return "base.yaml", overrides


def reader_configs(plan: CardPlan) -> list[tuple[str, Mapping[str, Any]]]:
    """``(name, config)`` of every config the card's steps read their hand-offs under.

    Every step that takes inputs gets each attached hand-off with ``--from`` and checks it
    against the config it resolves; the card checks them against the same configs before step
    1, so it refuses what a step would refuse (2026-12-06; Z1 of 2026-12-05: the card had checked
    against ``base.yaml``, which names the 3B, and refused E10's adapter for RC-E10Q, whose
    steps all resolve the 2B). A config that cannot be read stops the check (ConfigError).
    """
    from medcompress.config import load_config

    seen: dict[str, Mapping[str, Any]] = {}
    for step in plan.steps:
        if not step.inputs:
            continue
        path, overrides = step_config_source(step)
        name = _reader_name(path, overrides)  # E10's --config and --exp: one config
        if name not in seen:
            seen[name] = load_config(path, list(overrides))
    return list(seen.items())


def attach_card_handoffs(
    plan: CardPlan, config: Mapping[str, Any], paths: Sequence[Path]
) -> list[bundles.Bundle]:
    """Verify each selected hand-off, check it against :func:`reader_configs` and link it
    into ``config``'s path roots (BundleError or ConfigError stops the card)."""
    readers = reader_configs(plan) if paths else []
    return [bundles.attach_handoff(config, path, readers=readers) for path in paths]


def _reader_name(path: str, overrides: Sequence[str]) -> str:
    name = Path(path).stem if Path(path).parent.name in ("experiments", "ablations") else path
    return name + (f" with {', '.join(overrides)}" if overrides else "")


def missing_needs(plan: CardPlan, config: Mapping[str, Any]) -> list[str]:
    """The required inputs that are not there (attach them with ``--from``)."""
    missing = []
    for need in plan.needs:
        instead = need_path(need.unless, config) if need.unless is not None else None
        if instead is not None and instead.exists():
            continue  # the step that reads it will be skipped
        path = need_path(need, config)
        if path is not None and not need.optional and not path.exists():
            missing.append(f"{need.label} (expected at {path})")
    return missing


def missing_training_rows(run: Any, config: Mapping[str, Any], repo: Path) -> str | None:
    """A note when a run whose training is skipped has no training rows in the clone's results:
    the training session wrote them (``train_steps`` and the others), and only its zip has them."""
    metrics = Path(repo) / run.context.run_dir(config["paths"]["results_root"]) / "metrics.csv"
    text = metrics.read_text(encoding="utf-8") if metrics.is_file() else ""
    if "train_steps" in text:
        return None
    return (f"{run.label}: the training rows (train_steps, ...) are not in this clone's "
            "metrics.csv; they are in the training session's results zip")  # fmt: skip


def made_by_g2(run: Any, config: Mapping[str, Any], repo: Path) -> bool:
    """True when the run's pruned model is attached and its results are committed (RC-G2):
    stage 05's, the validation rows of stage 06 and stage 07's ``efficiency.csv``."""
    from medcompress.compression.recovery import pruned_dir, require_pruned_matches_removal

    metrics = Path(repo) / run.context.run_dir(config["paths"]["results_root"]) / "metrics.csv"
    if not pruned_dir(config, run.context).exists() or not metrics.is_file():
        return False
    text = metrics.read_text(encoding="utf-8")
    # finished means stages 05, 06 (validation rows) and 07 (efficiency.csv) all ran: with only
    # stage 05's files committed (a resume still to come, 2026-11-18) the run is not skipped
    if "budget_within_tolerance" not in text or "op_small_finding_recall" not in text:
        return False
    if not metrics.with_name("efficiency.csv").is_file():
        return False
    # an attached model of an earlier design stops the card instead of being reused (2026-11-17)
    require_pruned_matches_removal(pruned_dir(config, run.context),
                                   metrics.with_name("removal.json"))  # fmt: skip
    return True


def step_gpu_env(env: Mapping[str, str], gpus: int | None) -> Mapping[str, str]:
    """The environment of a step that uses fewer GPUs than its card: the first ``gpus`` of the
    card's visible GPUs (2026-11-25: RC-R1 runs the 7B teacher on both T4s and the 3B students
    on one, as their validation runs did)."""
    if gpus is None:
        return env
    visible = [d for d in str(env.get("CUDA_VISIBLE_DEVICES", "")).split(",") if d.strip()]
    chosen = visible[:gpus] if visible else [str(i) for i in range(gpus)]
    return {**env, "CUDA_VISIBLE_DEVICES": ",".join(chosen)}


def test_already_done(run: Any, split: str, config: Mapping[str, Any], repo: Path) -> bool:
    """True when the run's results of the test ``split`` are committed in the clone and its
    outcomes of that split are attached (a resumed card skips the step)."""
    from medcompress.evaluation.runner import RUN_FILES_BY_SPLIT

    metrics_name, outcomes_name = RUN_FILES_BY_SPLIT[split]
    context = run.context
    committed = Path(repo) / context.run_dir(config["paths"]["results_root"]) / metrics_name
    attached = context.run_dir(Path(str(config["paths"]["output_root"]))) / outcomes_name
    return committed.is_file() and attached.is_file()


def step_command(step: Any, data_root: Path | None, handoffs: Sequence[Path]) -> list[str]:
    """The command of a step, with ``--data-root`` and ``--from`` when the step takes inputs."""
    command = [sys.executable, *step.argv]
    if step.inputs:
        if data_root is not None:
            command += ["--data-root", str(data_root)]
        for path in handoffs:
            command += ["--from", str(path)]
    return command


def default_runner(command: Sequence[str], env: Mapping[str, str], log: Path) -> int:
    """Run a command; its output goes to the screen and to ``log``."""
    with Path(log).open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ {' '.join(command)}\n")
        handle.flush()
        process = subprocess.Popen(
            list(command), env=dict(env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )  # fmt: skip
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
        return process.wait()


def run_steps(
    session: Session,
    config: Mapping[str, Any],
    env: Mapping[str, str],
    *,
    repo: Path,
    data_root: Path | None,
    handoffs: Sequence[Path],
    runner: Callable[[Sequence[str], Mapping[str, str], Path], int] = default_runner,
) -> None:
    """Run the card's steps in order; stop at a failure or at an open setting (unless optional)."""
    log = session.out / "logs" / f"{session.plan.tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    for step in session.plan.steps:
        if step.skip_if_pruned is not None and made_by_g2(step.skip_if_pruned, config, repo):
            session.steps.append(StepOutcome(step.label, "skipped"))
            print(f"== {step.label}: skipped, RC-G2 made it (its pruned model is attached)")
            continue
        present = need_path(step.skip_if_present, config) if step.skip_if_present else None
        if present is not None and present.exists():
            if step.skip_if_present and step.skip_if_present.kind == "quantized":
                from medcompress.compression.quantization.ptq import quantized_checkpoint_complete

                if not quantized_checkpoint_complete(present):  # GPTQ codes or AWQ (2026-11-20)
                    message = f"incomplete quantized checkpoint at {present}; use a fresh session"
                    session.steps.append(StepOutcome(step.label, "failed", 1))
                    session.unusual.append(message)
                    print(f"STOP: {message}")
                    break
            session.steps.append(StepOutcome(step.label, "skipped"))
            print(f"== {step.label}: skipped, {step.skip_if_present.label} is already there")  # type: ignore[union-attr]
            if step.skip_if_present.kind == "quantized" and "02_train" in step.argv[0]:  # type: ignore[union-attr]
                note = missing_training_rows(step.skip_if_present.run, config, repo)  # type: ignore[union-attr]
                if note:
                    session.unusual.append(note)
                    print(f"NOTE: {note}")
            continue
        tested = getattr(step, "skip_if_tested", None)
        if tested is not None and test_already_done(tested[0], tested[1], config, repo):
            session.steps.append(StepOutcome(step.label, "skipped"))
            print(f"== {step.label}: skipped, its results are committed and its outcomes attached")
            continue
        print(f"== {step.label}", flush=True)
        start = time.perf_counter()
        step_env = step_gpu_env(env, getattr(step, "gpus", None))
        code = runner(step_command(step, data_root, handoffs), step_env, log)
        seconds = time.perf_counter() - start
        if code == 0:
            session.steps.append(StepOutcome(step.label, "ok", code, seconds))
            continue
        if code == CONFIG_INCOMPLETE and step.optional:
            session.steps.append(StepOutcome(step.label, "waiting on a setting", code, seconds))
            session.unusual.append(f"{step.label}: waits on an open setting (see the log)")
            continue
        if code == PAUSED:  # resume in a new session with the exported resume hand-off
            session.steps.append(StepOutcome(step.label, "paused", code, seconds))
            note = "paused on the session limit, state saved; run the card again with the resume"
            session.unusual.append(f"{step.label}: {note} hand-off attached")
            break
        status = "stopped: setting open" if code == CONFIG_INCOMPLETE else "failed"
        session.steps.append(StepOutcome(step.label, status, code, seconds))
        session.unusual.append(f"{step.label}: exit code {code}; the card stopped here")
        break


def run_config(run: Any, fallback: Mapping[str, Any]) -> Mapping[str, Any]:
    """The resolved config of the run that made a hand-off, for its manifest's settings
    (2026-11-13): E9's quantized decoder records the teacher, E10's adapter the 2B; the
    session's base config named the 3B student for every hand-off. ``fallback`` when the run's
    config cannot be read."""
    from medcompress.config import load_experiment

    try:
        config, _experiment = load_experiment(run.exp)
    except Exception:  # noqa: BLE001 - the base config still records the shared settings
        return fallback
    return config


def export_handoffs(session: Session, config: Mapping[str, Any]) -> None:
    """Write each hand-off of the card whose items exist; items that came from a dataset stay."""
    target_root = session.out / "handoff"
    for handoff in session.plan.handoffs:
        items, shared, missing = [], [], []
        for run in handoff.runs:
            context = None if handoff.kind == "teacher_cache" else run.context
            for root, rel in handoff.items or handoff_items(handoff.kind, config, context):
                source = Path(str(config["paths"][root])) / rel
                if source.is_symlink():
                    shared.append(rel)
                elif source.exists():
                    items.append((root, rel))
                else:
                    missing.append(rel)
        if missing and handoff.kind != "resume":  # a finished training has no resume state
            session.unusual.append(f"hand-off {handoff.name}: not written yet: {missing}")
        if shared:
            session.handoffs.append(f"{handoff.name}: {shared} came from an attached dataset")
        if not items:
            continue
        first = handoff.runs[0]
        meta = bundles.handoff_meta(
            run_config(first, config),
            experiment=first.exp,
            seed=None if handoff.kind == "teacher_cache" else first.seed,
            budget=first.budget if len(handoff.runs) == 1 else None,
            variant=first.variant if len(handoff.runs) == 1 else None,
            extra={"card": session.plan.card, "runs": [r.label for r in handoff.runs]},
        )
        try:
            made = bundles.export_handoff(
                config, items, target_root / handoff.name, kind=handoff.kind, meta=meta
            )
        except bundles.BundleError as exc:
            session.unusual.append(f"hand-off {handoff.name}: {exc}")
            continue
        size = sum(p.stat().st_size for p in made.root.rglob("*") if p.is_file())
        session.handoffs.append(
            f"{handoff.name}: {made.root} ({len(made.files)} files, {size / 1e9:.2f} GB); "
            "make it a private dataset"
        )
        # the hand-off folder holds the files now (hard links): drop the checkpoint-side names,
        # so the session's output holds each model once (Kaggle's /kaggle/working: 2026-11-13)
        for root, rel in items:
            source = Path(str(config["paths"][root])) / rel
            if source.is_dir() and not source.is_symlink():
                shutil.rmtree(source, ignore_errors=True)
            elif source.is_file() and not source.is_symlink():
                source.unlink(missing_ok=True)


def report_step_handoffs(session: Session) -> None:
    """List hand-off folders a step wrote itself (RC-TT1's teacher adapter), with their manifest."""
    listed = " ".join(session.handoffs)
    for manifest in sorted((session.out / "handoff").glob("*/" + bundles.MANIFEST_NAME)):
        folder = manifest.parent
        if folder.name not in listed:
            files = len(json.loads(manifest.read_text(encoding="utf-8")).get("files") or ())
            session.handoffs.append(
                f"{folder.name}: {folder} ({files} files); make it a private dataset"
            )


def collect_results(session: Session, repo: Path) -> None:
    """Copy the changed results files into ``<out>/results_to_commit/`` (same paths)."""
    try:
        listed = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all", "--",
             *RESULT_DIRS],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout.splitlines()  # fmt: skip
    except (OSError, subprocess.SubprocessError) as exc:
        session.unusual.append(f"could not list the changed results files: {exc}")
        return
    target = session.out / "results_to_commit"
    for line in listed:
        rel = line[3:].strip().strip('"')
        source = Path(repo) / rel
        if not source.is_file():
            continue
        session.results.append(rel)
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target / rel)
        if rel.endswith(".csv"):
            session.peaks += _peak_rows(source, rel)


def _peak_rows(path: Path, rel: str) -> list[str]:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return []
    return [
        f"{rel}: {r['metric']} = {float(r['value']):,.0f}"
        for r in rows
        if "peak" in r.get("metric", "") and r.get("value") not in (None, "")
    ]


def report_text(session: Session) -> str:
    """The card's section 6 as far as the run can fill it (the person adds name and notes)."""
    plan = session.plan
    lines = [
        f"### {plan.card} run report{f' (seed {plan.seed})' if plan.seed is not None else ''}",
        "",
        f"- Run by / date: <your name> / {session.started_utc} (UTC)",
        f"- Commit actually used: {session.commit or 'unknown'}",
        f"- Hardware: {', '.join(session.gpus) or 'no GPU visible'}",
        "- Library versions: " + ("; ".join(session.environment) or "not checked"),
        "- Inputs verified: " + ("; ".join(session.inputs) or "none"),
        "- Per step (wall time, status):",
    ]
    lines += [
        f"  - {s.label}: {s.seconds / 60:.1f} min, {s.status}"
        + (f" (exit code {s.code})" if s.code not in (0, None) else "")
        for s in session.steps
    ]
    lines.append("- Peak GPU memory (from the results files):")
    lines += [f"  - {p}" for p in session.peaks] or ["  - none recorded"]
    lines.append(
        "- Hand-offs (save the whole handoff folder of this session as ONE private Kaggle "
        "dataset; each folder inside is found by its manifest; write its name here):"
    )
    lines += [f"  - {h}" for h in session.handoffs] or ["  - none"]
    lines.append(
        f"- Results files to commit ({len(session.results)}; copies in "
        f"{session.out / 'results_to_commit'}):"
    )
    lines += [f"  - {r}" for r in session.results] or ["  - none"]
    if session.dataset is not None:
        lines.append(f"- Saved as a dataset (--save-dataset): {session.dataset}")
    lines.append("- Anything unusual: " + ("; ".join(session.unusual) or "none"))
    lines.append(f"- Outcome: {session.outcome}")
    return "\n".join(lines) + "\n"


def run_label(
    tag: str, variants: Sequence[str] | None = None, budgets: Sequence[str] | None = None
) -> str:
    """``<card>[_seed<k>][_<variant>...][_<budget>...]``: one name per run of a card, so two
    runs of RC-E5 seed 0 never share a report or a results zip (2026-11-29)."""
    parts = [tag, *(variants or ()), *(budgets or ())]
    return "_".join(str(p).replace("/", "-").replace(" ", "-") for p in parts)


def write_report(session: Session) -> Path:
    """Save the report as ``<out>/run_report_<label>.md`` and return its path."""
    path = session.out / f"run_report_{session.label or session.plan.tag}.md"
    path.write_text(report_text(session), encoding="utf-8")
    return path


def now_utc() -> str:
    """The current time in UTC, to the minute (the report's date)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


class Tee:
    """Copy everything written to stdout and stderr into the card log (2026-11-29: the results
    zip holds it). Lines written before the log's path is known are kept and written first."""

    def __init__(self) -> None:
        self._buffer: list[str] = []
        self._file: Any = None
        self._streams = (sys.stdout, sys.stderr)
        sys.stdout = _TeeStream(self, self._streams[0])  # type: ignore[assignment]
        sys.stderr = _TeeStream(self, self._streams[1])  # type: ignore[assignment]

    def write(self, text: str) -> None:
        if self._file is None:
            self._buffer.append(text)
        else:
            self._file.write(text)
            self._file.flush()

    def open(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._file = Path(path).open("a", encoding="utf-8")
        self._file.write("".join(self._buffer))
        self._file.flush()
        self._buffer = []

    def close(self) -> None:
        sys.stdout, sys.stderr = self._streams
        if self._file is not None:
            self._file.close()
            self._file = None


class _TeeStream:
    def __init__(self, tee: Tee, stream: Any) -> None:
        self._tee, self._stream = tee, stream

    def write(self, text: str) -> int:
        self._tee.write(text)
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


DATASET_TIMEOUT_S = 4 * 3600


def save_handoff_dataset(
    session: Session, slug: str, repo: Path, *, timeout_s: float = DATASET_TIMEOUT_S,
    run: Callable[..., Any] = subprocess.run,
) -> None:  # fmt: skip
    """``--save-dataset``: after a run that ended ok (or paused on the session limit, E4), save
    ``<out>/handoff`` as the private dataset ``slug`` (``scripts/save_dataset.py``, a child
    process, so the Kaggle key lives only there); never fatal: the outcome goes to the report."""
    handoff = session.out / "handoff"
    paused = any(s.status == "paused" for s in session.steps)  # E4: the resume state is saved
    if not (session.ok or paused):
        session.dataset = f"not saved ({slug}): the card did not end ok"
        return
    if not handoff.is_dir() or not any(handoff.iterdir()):
        session.dataset = f"not saved ({slug}): this run wrote no hand-off"
        return
    command = [sys.executable, str(Path(repo) / "scripts" / "save_dataset.py"), "--name", slug,
               "--src", str(handoff)]  # fmt: skip
    try:
        done = run(command, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        session.dataset = f"FAILED ({slug}): no answer within {timeout_s / 3600:.0f} h"
        session.unusual.append(session.dataset)
        return
    output = (done.stdout or "") + (done.stderr or "")
    sys.stdout.write(output)
    lines = [ln for ln in output.splitlines() if ln.startswith(("DATASET OK", "DATASET ERROR"))]
    shared = [ln for ln in output.splitlines() if ln.startswith("SHARE")]
    if lines and lines[-1].startswith("DATASET OK"):  # saved and checked: whatever came after
        session.dataset = lines[-1].removeprefix("DATASET OK ").strip()
        said = [ln.strip() for ln in output.splitlines() if ln.strip()]
        if done.returncode != 0 and not (shared and shared[-1].startswith("SHARE ERROR")):
            shared = [f"SHARE ERROR: exit code {done.returncode} after DATASET OK: {said[-1]}"]
        if shared and shared[-1].startswith("SHARE ERROR"):
            session.dataset += f"; saved, not shared: {shared[-1]}"
            session.unusual.append(f"dataset {slug} saved, not shared: {shared[-1]}")
        elif shared:
            session.dataset += f"; {shared[-1]}"
    else:
        last = [ln.strip() for ln in output.splitlines() if ln.strip()]
        reason = (lines[-1] if lines else f"exit code {done.returncode}"
                  + (f": {last[-1]}" if last else ""))  # fmt: skip
        session.dataset = f"FAILED ({slug}): {reason}; save handoff/ by hand (the fallback cell)"
        session.unusual.append(f"dataset {slug} not saved")


def write_results_zip(session: Session, report: Path) -> Path:
    """``<out>/results_<label>.zip``: ``results_to_commit/``, the run report and the card log,
    under one folder named after the run (2026-11-29). Written last, next to (never inside) the
    hand-off folder, so no dataset upload includes it."""
    import zipfile

    label = session.label or session.plan.tag
    target = session.out / f"results_{label}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        results = session.out / "results_to_commit"
        if results.is_dir():
            for path in sorted(p for p in results.rglob("*") if p.is_file()):
                archive.write(path, f"{label}/{path.relative_to(session.out).as_posix()}")
        for path in (report, session.log_path):
            if path is not None and Path(path).is_file():
                archive.write(path, f"{label}/{Path(path).name}")
    return target
