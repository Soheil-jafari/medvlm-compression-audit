"""Which attached datasets each CPU analysis reads (2026-12-25), found by run path, not by name.

One notebook can hold the inputs of RC-C1, RC-FU1 and RC-EX1 at once, and two hand-offs may hold
the same run (a recovered dataset beside the original), which the card runner refuses to link. So
each analysis gets its own part of what is attached:

* :func:`comparison_handoffs`: the hand-offs with the internal test outcomes of RC-C1's 28 arms
  at seed 0 and of the main tier at seeds 1 and 2;
* :func:`external_handoffs`: the hand-offs with the PolypGen outcomes of the 28 scored models
  (RC-X2S, ``--only compare``);
* :func:`exploratory_roots`: the datasets of RC-EX1's list, which has no seed but 0.

Manifests, paths and SHA-256 only: no outcomes file is opened here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from medcompress.comparison_arms import COMPARED_ARMS
from medcompress.config import RunContext
from medcompress.evaluation.exploratory import parse_run
from medcompress.external_models import EXTERNAL_MODELS, handoff_name
from medcompress.inputs import find_handoffs, input_root
from medcompress.registry import REGISTRY
from medcompress.utils.bundles import Bundle, read_bundle

INTERNAL_FILES = ("outcomes_test.npz", "outcomes_test_unfiltered.npz")
EXTERNAL_FILES = ("outcomes_external.npz",)
SEED_RUNS: tuple[tuple[RunContext, str], ...] = (
    (RunContext("E2", seed=1), "`e2-seed1-adapter`"),
    (RunContext("E2", seed=2), "`e2-seed2-adapter`"),
    (RunContext("E5", seed=1, budget="B2", variant="magnitude"), "`e5-mag-b2-seed1`"),
    (RunContext("E5", seed=2, budget="B2", variant="magnitude"), "`e5-mag-b2-seed2`"),
    (RunContext("E7", seed=1, budget="B2"), "`e7-b2-seed1`"),
    (RunContext("E7", seed=2, budget="B2"), "`e7-b2-seed2`"),
)
"""Seeds 1 and 2 of the main tier (amendment of 2026-12-13). Stage 09 runs without them and
leaves the three-seed rows out, so the notebook asks for them before it starts."""

EXPLORATORY_RUNS: tuple[tuple[RunContext, str], ...] = (
    (RunContext("E5R", seed=0, budget="B2"), "`stamir/e5r-b2-test-outcomes` (cell X3c)"),
    (RunContext("E7U", seed=0, budget="B2"), "`stamir/e7u-b2-test-outcomes` (cell X3c)"),
)
"""The runs RC-FU1 and RC-EX1 wait for (research lead, 2026-12-25: their notebook runs once, with
both). Without them the two analyses would run and only list them as missing."""


@dataclass
class Selection:
    """The folders one analysis reads, what is missing, and notes (names only)."""

    folders: list[Path] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    wanted: int = 0

    @property
    def complete(self) -> bool:
        return not self.missing and not self.conflicts


def _label(run: RunContext) -> str:
    return run.run_dir("").as_posix()


def comparison_runs() -> list[tuple[RunContext, str]]:
    """``(run, dataset to attach)``: the 28 arms at seed 0, then :data:`SEED_RUNS`."""
    runs = []
    for arm in COMPARED_ARMS:
        experiment, _, variant = arm.label.partition(":")
        run = RunContext(experiment, seed=0, budget=arm.budget or None, variant=variant or None)
        runs.append((run, arm.where.split("; seeds 1 and 2", 1)[0]))
    return [*runs, *SEED_RUNS]


def _select(
    runs: Sequence[tuple[RunContext, str]], files: Sequence[str], root: str | Path | None
) -> Selection:
    bundles: list[Bundle] = [read_bundle(p) for p in find_handoffs(root)]
    out = Selection(wanted=len(runs))
    for run, where in runs:
        paths = [f"output_root/{_label(run)}/{name}" for name in files]
        held = [b for b in bundles if b.kind == "outcomes" and all(p in b.files for p in paths)]
        if not held:
            out.missing.append(f"{_label(run)}: attach {where}")
            continue
        digests = {tuple(b.files[p] for p in paths) for b in held}
        if len(digests) > 1:
            listed = ", ".join(str(b.root) for b in held)
            out.conflicts.append(f"{_label(run)}: copies that differ ({listed}); keep one")
            continue
        kept = next((b for b in held if b.root in out.folders), held[0])
        out.notes += [
            f"{_label(run)}: the same files are also in {b.root}" for b in held if b is not kept
        ]
        if kept.root not in out.folders:
            out.folders.append(kept.root)
    return out


def comparison_handoffs(root: str | Path | None = None) -> Selection:
    """RC-C1: the filtered and unfiltered test outcomes of every run it compares."""
    return _select(comparison_runs(), INTERNAL_FILES, root)


def external_handoffs(root: str | Path | None = None) -> Selection:
    """RC-X2S's comparison step: the PolypGen outcomes of the 28 scored models."""
    runs = [(m.run.context, f"`{handoff_name(m.run)}`") for m in EXTERNAL_MODELS]
    return _select(runs, EXTERNAL_FILES, root)


def dataset_folder(path: Path, base: Path) -> Path:
    """The attached dataset a file is in: ``<root>/datasets/<user>/<slug>`` or ``<root>/<slug>``."""
    parts = path.relative_to(base).parts
    return base.joinpath(*parts[: 3 if parts[0] == "datasets" else 1])


def exploratory_roots(root: str | Path | None = None) -> Selection:
    """RC-EX1: every attached dataset with a run's ``.npz`` files, except those of seeds 1 and 2
    (its card, section 3d, lists none, and an arm more changes the audit's union of dropped
    images) and PolypGen's."""
    base = input_root(root)
    out = Selection()
    skipped: dict[Path, str] = {}
    tested: dict[tuple, set[str]] = {}
    for path in sorted(base.rglob("*.npz")):
        parsed = parse_run(path, list(REGISTRY))
        if parsed is None:
            continue
        folder = dataset_folder(path, base)
        if parsed[3] != 0:
            skipped[folder] = f"seed {parsed[3]}"
        elif path.name in EXTERNAL_FILES:
            skipped[folder] = "PolypGen"
        else:
            tested.setdefault(parsed[:3], set()).add(path.name)
            if folder not in out.folders:
                out.folders.append(folder)
    out.conflicts = [
        f"{f}: holds seed-0 runs and also {skipped[f]}; split it, or its seed-0 runs are not read"
        for f in out.folders if f in skipped
    ]  # fmt: skip
    out.folders = [f for f in out.folders if f not in skipped]
    out.notes = [f"{folder}: left out ({why})" for folder, why in skipped.items()]
    for run, where in EXPLORATORY_RUNS:
        held = tested.get((run.experiment_id, run.variant, run.budget), set())
        if not set(INTERNAL_FILES) <= held:
            out.missing.append(f"{_label(run)}: attach {where}")
    out.wanted = len(out.folders) + len(out.conflicts) + len(out.missing)
    return out
