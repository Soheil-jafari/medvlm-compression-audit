"""What each run card runs, in order, for the unattended runner (``scripts/run_card.py``).

A :class:`CardPlan` lists a card's steps (the same stage scripts and flags as section 3 of
the card), the hand-offs it writes for other accounts (``handoffs.py``), the hand-offs it
reads (to attach with ``--from``), and how many GPUs it needs. Cards that are split by seed
(E1, E2, E3, E4, E5-E8, A1-A6) take the seed; one account runs one seed in one session.

The plans are data; ``tests/test_cards.py`` checks them against the experiment registry and
the cards themselves. A card whose status is not ``ready`` is refused by the runner.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from medcompress import comparison_arms
from medcompress.config import RunContext

SEEDS: tuple[int, ...] = (0, 1, 2)
BUDGETS: tuple[str, ...] = ("B1", "B2", "B3")
E5_CRITERIA: tuple[str, ...] = ("magnitude", "activation", "taylor")
E3_VARIANTS: tuple[str, ...] = ("w4", "w8", "w8a8", "awq_w4")
"""``awq_w4``: exploratory, seed 0 (amendment of 2026-11-20); its own hand-offs."""
E3_PREREGISTERED: tuple[str, ...] = ("w4", "w8", "w8a8")
ABLATION_VARIANTS: dict[str, tuple[str | None, ...]] = {
    "A1": (None,),
    "A2": (None,),
    "A3": (None,),
    "A4": ("n32", "n64", "n256"),  # n128 is E7 itself (registry.SAME_AS_E7)
    "A5": ("logprob_drop", "kl"),  # both on layers and KV groups (clarification, 2026-11-13)
    "A6": ("layers_only", "heads_channels"),
}
RC_D1_RUN4B: tuple[str, ...] = ("--rule", "full:0.92:or_crop:0.80", "--heldout-filter", "0.86")
"""The rule and the held-out filter of RC-D1 run 4b (D02 amendments 5-7): pass 2 must use them
to rebuild the same split."""
RC_D1_SETTINGS: tuple[str, ...] = (
    "--split-seed", "20261012", "--close-bits", "4", "--mask-threshold", "4",
)  # fmt: skip
"""RC-D1's pre-registered settings (card section 2). The crop settings, the confirmation
threshold and the chaining guard of D02 amendment 2 are in ``configs/data/kvasir_vqa_x1.yaml``
(``near_duplicates``); ``--close-bits`` only names the 0-4 bit band that is reported."""
REFERENCE_FILE = "results/E2/nobudget/seed0/efficiency.csv"
SHARED_DATA_DIR = "medcompress_data"
"""Folder under ``--out`` where RC-D1 writes the shared data (``data/`` + ``private/``)."""
SHEET_DIR = "rc_d1_sheets"
"""Folder under ``--out`` for the contact sheets (private outputs, never committed)."""
EMBED_DIR = "rc_d1_embed"
ADJUDICATION_DIR = "rc_d1_adjudication"
"""Folder under ``--out`` where RC-D1-embed writes its private output (D02 amendment 3)."""


class CardError(ValueError):
    """The card cannot run as asked (unknown card, wrong seed, not runnable here)."""


@dataclass(frozen=True)
class Run:
    """One experiment run of a card."""

    exp: str
    seed: int = 0
    budget: str | None = None
    variant: str | None = None

    @property
    def context(self) -> RunContext:
        return RunContext(self.exp, seed=self.seed, budget=self.budget, variant=self.variant)

    def args(self) -> list[str]:
        out = ["--exp", self.exp, "--seed", str(self.seed)]
        if self.variant:
            out += ["--variant", self.variant]
        if self.budget:
            out += ["--budget", self.budget]
        return out

    @property
    def label(self) -> str:
        parts = [self.exp, self.variant or "", self.budget or "", f"seed{self.seed}"]
        return " ".join(p for p in parts if p)


@dataclass(frozen=True)
class Need:
    """A hand-off the card reads: checked to be present (attached with ``--from``) before step 1.

    ``kind`` is a hand-off kind; ``run`` the run it belongs to (``None`` for the teacher
    cache). An ``optional`` need is used when present (RC-G2's pruned models in the grid's
    seed-0 sessions). ``text`` describes a need that is not a single path. ``unless``: not
    needed when that other hand-off is attached (E4's teacher cache, when its trained model is).
    ``items``: the ``(path root, relative path)`` items themselves, for a hand-off that is not at
    its run's place (the post hoc models; ``post_hoc_models.py``); ``text`` is then its name.
    """

    kind: str
    run: Run | None = None
    optional: bool = False
    text: str = ""
    unless: Need | None = None
    items: tuple[tuple[str, str], ...] = ()

    @property
    def label(self) -> str:
        if self.text:
            return self.text
        if self.run is None:
            what = "teacher adapter" if self.kind == "teacher_adapter" else "teacher cache"
        else:
            what = f"{self.run.label} {self.kind}"
        return what + (" (optional)" if self.optional else "")


@dataclass(frozen=True)
class Step:
    """One command: a script of ``scripts/`` (or ``-c`` code) with its arguments.

    ``inputs``: the runner adds ``--data-root`` and ``--from`` to it. ``optional``: a setting
    that is still open (exit code 4) skips the step instead of stopping the card.
    ``skip_if_pruned``: the run is skipped when its pruned model is attached and its results
    are committed (a run RC-G2 already made); only its test evaluation then runs.
    ``skip_if_present``: the step is skipped when this output is already there (an E1 or E2
    adapter attached with ``--from``), so a later session runs only what is left.
    ``gpus``: the GPUs this step sees when it uses fewer than the card (2026-11-25: RC-R1's E1
    test split the tied-embedding 3B student over both T4s); None = the card's.
    ``skip_if_tested``: ``(run, split)``: skipped when the run's results of that test split are
    committed and its outcomes are attached (a resumed RC-R1 runs only what is left).
    """

    label: str
    argv: tuple[str, ...]
    inputs: bool = True
    optional: bool = False
    skip_if_pruned: Run | None = None
    skip_if_present: Need | None = None
    gpus: int | None = None
    skip_if_tested: tuple[Run, str] | None = None


@dataclass(frozen=True)
class Handoff:
    """A folder the card writes for another account: one kind, one or more runs. ``items``: its
    ``(path root, relative path)`` items when they are not at the runs' place."""

    kind: str
    runs: tuple[Run, ...]
    name: str
    items: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class CardPlan:
    card: str
    title: str
    gpus: int
    steps: tuple[Step, ...]
    handoffs: tuple[Handoff, ...] = ()
    needs: tuple[Need, ...] = ()
    seed: int | None = None
    quantization: bool = False
    internet: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def tag(self) -> str:
        return self.card if self.seed is None else f"{self.card}_seed{self.seed}"


def _script(name: str, *args: str) -> tuple[str, ...]:
    return (f"scripts/{name}", *args)


def _experiment(run: Run) -> Step:
    return Step(f"run {run.label}", _script("run_experiment.py", *run.args()))


def _test_eval(run: Run, split: str = "test") -> Step:
    name = "test evaluation" if split == "test" else "unfiltered test evaluation"
    return Step(
        f"{name} {run.label}",
        _script("06_evaluate.py", *run.args(), "-o", f"evaluation.split={split}"),
    )


def _test_evals(run: Run) -> tuple[Step, Step]:
    """The test split and the unfiltered test (D02 amendment 6): each model is scored on both."""
    return _test_eval(run), _test_eval(run, "test_unfiltered")


def _training(run: Run) -> list[Step]:
    """Stage 02, the validation pass and the benchmark (it waits while the hardware is open)."""
    return [
        Step(
            f"train {run.label}",
            _script("02_train_student.py", *run.args()),
            skip_if_present=Need("adapter", run),
        ),
        Step(f"validation {run.label}", _script("06_evaluate.py", *run.args())),
        Step(
            f"benchmark {run.label}",
            _script("07_benchmark_efficiency.py", *run.args()),
            optional=True,
        ),
    ]


def _pruning(runs: Sequence[Run]) -> list[Step]:
    steps: list[Step] = []
    for run in runs:
        experiment = _experiment(run)
        steps.append(Step(experiment.label, experiment.argv, skip_if_pruned=run))
        steps += _test_evals(run)
    return steps


def g2_runs() -> tuple[Run, ...]:
    """The five runs of RC-G2: E5 (three criteria), E6 and E7 at B2, seed 0."""
    e5 = tuple(Run("E5", 0, "B2", v) for v in E5_CRITERIA)
    return e5 + (Run("E6", 0, "B2"), Run("E7", 0, "B2"))


FIRST_ORDER_CHECK = Step(
    "first-order check E7 seed0", _script("check_first_order.py", "--seed", "0")
)
"""After E7's scoring: 30 random channel groups scored exactly (D07; a report, not a gate). The
script's experiment is E7 by default: it is not a registered stage of every E7 run."""

G2_PARTS: tuple[str, ...] = (
    "E5:magnitude", "E5:activation", "E5:taylor", "E6", "E7:scores", "E7", "E7:check",
    "E5R", "E7U",
)  # fmt: skip
"""The parts of RC-G2 that ``--only`` picks (2026-11-11): one run each, or E7's scoring alone
(``E7:scores``) and the 30-group check alone (``E7:check``), so that no session comes near
Kaggle's session limit. Without ``--only`` every part but ``E7:scores`` runs (the E7 run scores
its units itself). ``E5R`` and ``E7U`` (exploratory, amendment of 2026-11-17) are session 5;
``E7U`` reads E7's committed scores."""
G2_DEFAULT: tuple[str, ...] = tuple(p for p in G2_PARTS if p != "E7:scores")


def _g2_scores_committed() -> bool:
    """True when E7 seed 0's ``unit_scores.csv`` and its settings file are in the clone."""
    from medcompress.config import repo_root

    folder = repo_root() / "results" / "E7" / "nobudget" / "seed0"
    return (folder / "unit_scores.csv").is_file() and (
        folder / "unit_scores.settings.json"
    ).is_file()


def e0_operating_point_committed() -> bool:
    """True when E0's committed validation rows hold its operating point (``op_threshold:``);
    E0's test evaluation reads them (RC-E0a section 3c writes them)."""
    from medcompress.config import repo_root

    path = repo_root() / "results" / "E0" / "nobudget" / "seed0" / "metrics.csv"
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as handle:
        return any(line.split(",")[3].startswith("op_threshold:") for line in handle
                   if line.count(",") >= 3)  # fmt: skip


BENCHMARK_ONLY_CARDS: tuple[str, ...] = ("RC-E3", "RC-E9")
"""Cards whose benchmark can run again alone from their saved quantized hand-off (2026-11-15:
RC-E3 seed 0's and E9's peaks included the replaced fp16 weights; re-measured with the fix)."""


def benchmark_only_plan(card: str, seed: int | None, variants: Sequence[str] | None) -> CardPlan:
    """Stage 07 alone for the runs of ``card``, from the attached quantized hand-off and the
    parent's adapter: no quantization, no evaluation. Its ``efficiency.csv`` replaces the earlier
    one as a dated re-measurement; the metrics files stay as committed."""
    if card == "RC-E3":
        s = _seed(card, seed, SEEDS)
        picked = (_pick(E3_VARIANTS, variants) if variants else E3_PREREGISTERED) if s == 0 \
            else ("w8",)  # fmt: skip
        runs = [Run("E3", s, variant=v) for v in picked]
        parent: tuple[Need, ...] = (Need("adapter", Run("E2", s)),)
        gpus, title, plan_seed = 1, f"E3 benchmark only, seed {s}", s
    else:
        _no_seed(card, seed)
        runs, parent = [Run("E9")], (Need("teacher_adapter"),)
        gpus, title, plan_seed = 2, "E9 benchmark only", None
    steps = tuple(
        Step(f"benchmark {run.label}", _script("07_benchmark_efficiency.py", *run.args()))
        for run in runs
    )
    needs = (*parent, *(Need("quantized", run) for run in runs))
    note = "re-measures efficiency.csv from the saved hand-off (2026-11-15)"
    return CardPlan(card, title, gpus, steps, needs=needs, seed=plan_seed, quantization=True,
                    internet=True, notes=(note,))  # fmt: skip


def g2_plan_parts(only: Sequence[str] | None) -> tuple[tuple[str, ...], tuple[Step, ...],
                                                         tuple[Handoff, ...]]:  # fmt: skip
    """The parts, steps and hand-offs of an RC-G2 session (``--only``; see :data:`G2_PARTS`).

    Each pruned run hands off its own dataset (``G2_B2_seed0_pruned_<run>``), so the sessions
    never write two datasets of the same name; later cards find them by their files. With
    ``--only``, ``E7`` and ``E7:check`` need E7's committed scores (the ``E7:scores`` session
    first, its results committed), or the E7 run would score again for hours."""
    parts = _pick(G2_PARTS, only) if only else G2_DEFAULT
    needs_scores = {"E7", "E7:check", "E7U"} & set(parts)
    if only and needs_scores and "E7:scores" not in parts:
        if not _g2_scores_committed():
            raise CardError(
                f"RC-G2 --only {' / '.join(sorted(needs_scores))}: E7 seed 0's unit_scores.csv "
                "is not committed; run --only E7:scores first and commit its results"
            )
    if "E7U" in parts and not _g2_scores_committed():  # E7U never scores (2026-11-17)
        raise CardError("RC-G2 E7U: E7 seed 0's unit_scores.csv is not committed")
    steps: list[Step] = []
    handoffs: list[Handoff] = []
    for part in parts:
        if part == "E7:scores":
            score = _script("04_score_pruning_units.py", "--exp", "E7", "--seed", "0")
            steps.append(Step("score units E7 seed0", score))
            continue
        if part == "E7:check":
            steps.append(FIRST_ORDER_CHECK)
            continue
        exp, _, variant = part.partition(":")
        run = Run(exp, 0, "B2", variant or None)
        steps.append(_experiment(run))
        handoffs.append(Handoff("pruned", (run,), f"G2_B2_seed0_pruned_{part.replace(':', '_')}"))
    return parts, tuple(steps), tuple(handoffs)


def runs_tag(
    runs: Sequence[Run],
    *,
    variants: Sequence[str] | None = None,
    all_variants: Sequence[str | None] = (),
    budgets: Sequence[str] | None = None,
) -> str:
    """The part of a hand-off name that says which runs a session holds when it ran a chosen
    subset (2026-11-23): ``_magnitude_activation_B2`` for ``--variant magnitude --variant
    activation --budget B2``; empty for a card's full set. Two sessions of one card that ran
    different subsets then write differently named bundles (two ``E5_seed0_outcomes`` came
    back on 2026-11-21); the readers key outcome files by their run path in any case."""
    tokens: list[str] = []
    chosen_variants = list(dict.fromkeys(r.variant for r in runs if r.variant))
    if variants and set(chosen_variants) != {v for v in all_variants if v}:
        tokens += chosen_variants
    chosen_budgets = list(dict.fromkeys(r.budget for r in runs if r.budget))
    if budgets and set(chosen_budgets) != set(BUDGETS):
        tokens += chosen_budgets
    return "".join(f"_{t}" for t in tokens)


def _pick(values: Sequence[str], wanted: Sequence[str] | None) -> tuple[str, ...]:
    if not wanted:
        return tuple(values)
    unknown = sorted(set(wanted) - set(values))
    if unknown:
        raise CardError(f"unknown choice {unknown}; use {list(values)}")
    return tuple(v for v in values if v in wanted)


EXPLORATORY_ONLY: tuple[int, ...] = (0,)
"""Seed 0 only: every arm outside the main-claim tier (seed plan of 2026-11-08)."""


def seed_plan_choice() -> dict | None:
    """The committed comparator choice and futility decision (``scripts/choose_comparator.py``),
    or None before it exists. A function, so tests can replace it."""
    from medcompress.config import repo_root
    from medcompress.seed_plan import load_choice

    return load_choice(repo_root() / "results")


AMENDMENT_FILE = Path("configs") / "preregistration" / "amendment_2026-12-13.yaml"
"""The amendment of 2026-12-13 (pre-registration section 10): the seed runs and the rerun it
allows after the futility stop. Read from the committed file, never from the environment."""


def amendment_runs() -> dict:
    """The committed amendment file (``{}`` if absent). A function, so tests can replace it."""
    import yaml

    from medcompress.config import repo_root

    path = repo_root() / AMENDMENT_FILE
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


POST_HOC_FILE = Path("configs") / "preregistration" / "amendment_2026-12-27.yaml"
"""The amendment of 2026-12-27, part B (made after the results were seen): the quantized seeds it
allows as an exception to item 5 of the amendment of 2026-12-13."""


def post_hoc_runs() -> dict:
    """The committed file of the amendment of 2026-12-27 (``{}`` if absent). A function, so tests
    can replace it."""
    import yaml

    from medcompress.config import repo_root

    path = repo_root() / POST_HOC_FILE
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}


def post_hoc_seed(card: str, seed: int, variants: Sequence[str] | None) -> dict | None:
    """The entry of the amendment of 2026-12-27 for exactly this card, seed and one variant, or
    None. Refused while the exception to item 5 of 2026-12-13 is not confirmed."""
    amendment = post_hoc_runs()
    for entry in amendment.get("seed_runs") or ():
        if (entry.get("card") == card and seed in (entry.get("seeds") or ())
                and len(variants or ()) == 1
                and variants[0] in (entry.get("variants") or ())):  # fmt: skip
            if not str(amendment.get("confirmed") or "").strip():
                raise CardError(
                    f"{card} {variants[0]} seed {seed}: the futility rule stopped the study, and "
                    "the amendment of 2026-12-27 waits for Soheil's confirmation of its exception "
                    "to item 5 of the amendment of 2026-12-13 (`confirmed` in "
                    f"{POST_HOC_FILE.as_posix()})"
                )
            return dict(entry)
    return None


def _amended_seed(card: str, seed: int) -> dict | None:
    """The amendment's entry that lets ``card`` run ``seed`` after the futility stop, or None."""
    for entry in amendment_runs().get("seed_runs") or ():
        if entry.get("card") == card and seed in (entry.get("seeds") or ()):
            return dict(entry)
    return None


def amended_rerun(card: str, seed: int, variants: Sequence[str] | None,
                  budgets: Sequence[str] | None) -> dict | None:  # fmt: skip
    """The amendment's rerun entry (H2's arm, seed 0) matching exactly this card, seed, one
    variant and one budget, or None."""
    for entry in amendment_runs().get("reruns") or ():
        if (entry.get("card") == card and entry.get("seed") == seed
                and list(variants or ()) == [entry.get("variant")]
                and list(budgets or ()) == [entry.get("budget")]):  # fmt: skip
            return dict(entry)
    return None


def _main_tier_go(card: str, seed: int) -> dict | None:
    """Seed 0 always runs; seeds 1 and 2 of the main tier only after seed 0's comparator choice
    and only if the futility rule does not stop (pre-registration section 11, 2026-11-08).
    After a stop, only the seeds the amendment of 2026-12-13 lists run (the yardstick,
    exploratory); the returned choice then carries ``amendment`` (its date) and its entry."""
    if seed == 0:
        return None
    choice = seed_plan_choice()
    if choice is None or "futility_stop" not in choice:
        raise CardError(f"{card} seed {seed}: seeds 1 and 2 of the main tier wait for seed 0's "
                        "comparator choice and futility check (scripts/choose_comparator.py, "
                        "committed results/seed_plan/comparator_B2.json)")  # fmt: skip
    if choice["futility_stop"]:
        entry = _amended_seed(card, seed)
        if entry is None:
            raise CardError(f"{card} seed {seed}: the futility rule stopped the study after seed "
                            f"0 (E7 ranks below the comparator {choice['comparator']}); seeds 1 "
                            "and 2 do not run (the amendment of 2026-12-13 allows only E2, E7 "
                            "at B2 and E5 magnitude at B2)")  # fmt: skip
        return {**choice, "amendment": str(amendment_runs().get("date", "")), "entry": entry}
    return choice


def _seed(card: str, seed: int | None, allowed: Sequence[int]) -> int:
    if seed is None:
        raise CardError(f"{card} runs one seed per session: give --seed ({list(allowed)})")
    if seed not in allowed:
        raise CardError(f"{card} runs seed {list(allowed)}, not {seed}")
    return seed


def _no_seed(card: str, seed: int | None) -> None:
    if seed is not None:
        raise CardError(f"{card} has no seed; leave --seed out")


def build_plan(
    card: str,
    seed: int | None = None,
    *,
    variants: Sequence[str] | None = None,
    budgets: Sequence[str] | None = None,
    out: Path = Path("/kaggle/working"),
    kvasir_seg: Path | None = None,
    data_root: Path | None = None,
    external_images: Path | None = None,
    external_set: Path | None = None,
    embed_dir: Path | None = None,
    labels: Sequence[Path] = (),
    topup_dir: Path | None = None,
    only: Sequence[str] | None = None,
) -> CardPlan:
    """The plan of ``card`` (for ``seed`` where the card is split by seed). ``only``: the parts
    of RC-G2 to run in this session (:data:`G2_PARTS`); RC-X2S: the one model to score on
    PolypGen, or ``compare`` (``external_models.py``)."""
    card = card.upper()
    if only and card in BENCHMARK_ONLY_CARDS:
        if list(only) != ["benchmark"]:
            raise CardError(f"{card}: --only takes 'benchmark' (the timing pass alone)")
        return benchmark_only_plan(card, seed, variants)
    if card == "RC-X2S":  # PolypGen part B: one model per session (2026-12-13)
        from medcompress.config import repo_root
        from medcompress.external_models import external_plan

        _no_seed(card, seed)
        return external_plan(only, external_images, external_set, repo_root())
    if card == "RC-PH1":  # post hoc: one model on PolypGen per session (2026-12-27)
        from medcompress.post_hoc_models import post_hoc_plan

        _no_seed(card, seed)
        return post_hoc_plan(only, external_images, external_set)
    if only and card != "RC-G2":
        raise CardError("--only is for RC-G2, RC-X2S, RC-PH1 and, with 'benchmark', for "
                        f"{', '.join(BENCHMARK_ONLY_CARDS)}")  # fmt: skip
    picked_budgets = _pick(BUDGETS, budgets)
    if card == "RC-D1":
        _no_seed(card, seed)
        kvasir_seg = kvasir_seg or Path("/kaggle/input")  # searched for images/ + masks/
        shared = Path(out) / SHARED_DATA_DIR
        settings = RC_D1_SETTINGS
        data = ("--data-root", str(shared / "data"))
        bundle_dir, whole = ("--bundle-dir", str(shared)), ("--data-root", str(shared))
        copy = (
            "-c",
            "import sys; sys.path.insert(0, 'src'); from pathlib import Path; "
            "from medcompress.utils.kaggle import copy_kvasir_seg; "
            f"copy_kvasir_seg(Path({str(kvasir_seg)!r}), Path({str(shared / 'data')!r}))",
        )
        sheets = ("--sheet-dir", str(Path(out) / SHEET_DIR))
        if embed_dir is not None:  # run 4: RC-D1-embed's embeddings, not computed again
            sheets = (*sheets, "--embed-dir", str(embed_dir))
        return CardPlan(
            card, "Data preparation, first pass", 0,
            (
                Step("export", _script("prepare_data.py", "export", *data), inputs=False),
                Step("copy Kvasir-SEG", copy, inputs=False),
                Step(
                    "prepare",
                    _script("prepare_data.py", "prepare", "--data-root", str(shared / "data"),
                            "--private-dir", str(shared / "private"), *settings, *sheets),
                    inputs=False,
                ),
                Step("bundle", _script("prepare_data.py", "bundle", *bundle_dir), inputs=False),
                Step("verify", _script("prepare_data.py", "verify", *whole), inputs=False),
            ),
            internet=True,
            notes=(f"upload {shared} as ONE private Kaggle dataset (card section 4)",
                   f"attach {Path(out) / SHEET_DIR / 'rc_d1_final_cross_split_pairs.png'} to "
                   "the report; never commit it"),
        )  # fmt: skip
    if card == "RC-D1-EMBED":
        _no_seed(card, seed)
        target = ("--out-dir", str(Path(out) / EMBED_DIR))
        steps = []
        if data_root is None:  # export the images and copy Kvasir-SEG first (as RC-D1)
            shared = Path(out) / SHARED_DATA_DIR
            data_root = shared / "data"
            source = kvasir_seg or Path("/kaggle/input")
            copy = (
                "-c",
                "import sys; sys.path.insert(0, 'src'); from pathlib import Path; "
                "from medcompress.utils.kaggle import copy_kvasir_seg; "
                f"copy_kvasir_seg(Path({str(source)!r}), Path({str(data_root)!r}))",
            )
            steps += [
                Step("export", _script("prepare_data.py", "export", "--data-root", str(data_root)),
                     inputs=False),
                Step("copy Kvasir-SEG", copy, inputs=False),
            ]  # fmt: skip
        steps.append(
            Step("embed", _script("prepare_data.py", "embed", "--data-root", str(data_root),
                                  *target, *RC_D1_SETTINGS), inputs=False)
        )  # fmt: skip
        return CardPlan(
            "RC-D1-embed", "Embeddings, candidates and the labelling sheets (CPU)", 0,
            tuple(steps), internet=True,
            notes=(f"upload {Path(out) / EMBED_DIR} as ONE private Kaggle dataset; the raters "
                   "need its label_sheets/ and labels_template.csv (card RC-D1-label)",),
        )  # fmt: skip
    if card == "RC-D1-LABEL":
        _no_seed(card, seed)
        if embed_dir is None or not labels:
            raise CardError("RC-D1-label needs --embed-dir (RC-D1-embed's dataset) and --labels")
        extra = ("--topup-dir", str(topup_dir)) if topup_dir is not None else ()
        return CardPlan(
            "RC-D1-label", "Scores of the labelled pairs and the joining rule (CPU)", 0,
            (Step("score the labels",
                  _script("prepare_data.py", "score-labels", "--embed-dir", str(embed_dir),
                          *extra, "--private-dir", str(Path(out) / ADJUDICATION_DIR),
                          "--commitments", "docs/runs/RC-D1-label_commitments.csv",
                          "--labels", *(str(p) for p in labels)), inputs=False),),
            notes=("commit results/data/near_duplicate_labels.csv and near_duplicate_rules.csv: "
                   "RC-D1 run 4 reads the chosen rule from them",
                   f"exit code 4: the third member has pairs to decide (the list is in "
                   f"{Path(out) / ADJUDICATION_DIR}), or a top-up is required (topup-labels, "
                   "card RC-D1-label section 3b)"),
        )  # fmt: skip
    if card == "RC-D1-CALIBRATE":
        _no_seed(card, seed)
        sheets = ("--sheet-dir", str(Path(out) / SHEET_DIR))
        steps: list[Step] = []
        exporting = data_root is None
        if data_root is None:  # no shared data attached: export the images first
            data_root = Path(out) / SHARED_DATA_DIR / "data"
            steps.append(
                Step(
                    "export",
                    _script("prepare_data.py", "export", "--data-root", str(data_root)),
                    inputs=False,
                )
            )
        steps.append(
            Step(
                "calibrate",
                _script(
                    "prepare_data.py",
                    "calibrate",
                    "--data-root",
                    str(data_root),
                    *RC_D1_SETTINGS[:4],
                    *sheets,
                ),
                inputs=False,
            )
        )
        return CardPlan(
            "RC-D1-calibrate", "Near-duplicate calibration (before the split)", 0, tuple(steps),
            internet=exporting,
            notes=("paste the printed distribution back, with "
                   f"{Path(out) / SHEET_DIR / 'rc_d1_calibration_pairs.png'}; never commit it",),
        )  # fmt: skip
    if card == "RC-D1-COUNTS":
        _no_seed(card, seed)
        if data_root is None:
            raise CardError("the second RC-D1 pass needs --data-root (the shared data)")
        counts = _script(
            "prepare_data.py", "counts", "--data-root", str(data_root), *RC_D1_SETTINGS,
            *RC_D1_RUN4B,
        )  # fmt: skip
        if embed_dir is not None:  # run 4's groups need RC-D1-embed's embeddings
            counts = (*counts, "--embed-dir", str(embed_dir))
        return CardPlan(
            card, "Data preparation, second pass (counts with the label values)", 0,
            (Step("counts", counts, inputs=False),),
        )  # fmt: skip
    if card == "RC-E0A":
        _no_seed(card, seed)
        run = Run("E0")
        return CardPlan(
            "RC-E0a", "Gate 1 and E0 validation", 2,
            (Step("gate 1", _script("00_check_teacher_image_reliance.py", *run.args())),
             Step("E0 validation", _script("06_evaluate.py", *run.args()))),
            needs=(Need("teacher_adapter"),), internet=True,
        )  # fmt: skip
    if card == "RC-E0B":
        _no_seed(card, seed)
        run = Run("E0")
        return CardPlan(
            "RC-E0b", "Teacher cache (after Gate 1)", 2,
            (Step("teacher cache", _script("01_cache_teacher_outputs.py", *run.args())),),
            handoffs=(Handoff("teacher_cache", (run,), "E0_teacher_cache"),),
            needs=(Need("teacher_adapter"),), internet=True,
        )  # fmt: skip
    if card in ("RC-E1", "RC-E2"):
        exp = card[-2:]
        run = Run(exp, _seed(card, seed, SEEDS))
        steps = _training(run)
        handoffs = [Handoff("adapter", (run,), f"{exp}_seed{run.seed}_adapter")]
        if exp == "E2" and (_main_tier_go(card, run.seed) or {}).get("amendment"):
            # amendment of 2026-12-13: RC-R1 tests E2's seeds only without the futility stop, so
            # this session scores its own two tests and makes the seed's calibration list
            # (needed by E7 and E5 of the seed; commit results/calibration/seed<k>_replaced.csv)
            steps += [*_test_evals(run),
                      Step(f"calibration check seed {run.seed}",
                           _script("check_calibration.py", "--exp", "E3", "--seed",
                                   str(run.seed), "--size", "128"))]  # fmt: skip
            handoffs.append(Handoff("outcomes", (run,), f"E2_seed{run.seed}_outcomes"))
        return CardPlan(
            card, f"{exp} training, seed {run.seed}", 1, tuple(steps),
            handoffs=tuple(handoffs),
            needs=(Need("teacher_cache"),) if exp == "E2" else (),
            seed=run.seed, internet=True,
        )  # fmt: skip
    if card == "RC-B0":
        _no_seed(card, seed)
        run = Run("E2")
        first = Path(out) / "first_reading.csv"
        copy = (
            "-c",
            f"import shutil; shutil.copy({REFERENCE_FILE!r}, {str(first)!r})",
        )
        bench = _script("07_benchmark_efficiency.py", *run.args())
        return CardPlan(
            card, "E2 reference footprint (two fresh readings)", 1,
            (Step("first reading", bench), Step("keep the first reading", copy, inputs=False),
             Step("second reading", bench)),
            needs=(Need("adapter", Run("E2")),), internet=True,
        )  # fmt: skip
    if card == "RC-E3":
        # w8 is in the 3-seed tier for H2 (2026-11-08): seeds 1 and 2 quantize w8 only, behind
        # the futility gate; w4 and w8a8 stay seed 0
        s = _seed(card, seed, SEEDS)
        if s != 0 and (seed_plan_choice() or {}).get("futility_stop"):
            entry = post_hoc_seed(card, s, variants)  # the only seeds after the stop (2026-12-27)
            if entry is not None and variants:
                from medcompress.post_hoc_models import quantized_plan

                return quantized_plan(Run("E3", s, variant=variants[0]), entry)
        # without --variant: the three pre-registered variants; awq_w4 (exploratory, 2026-11-20)
        # runs when it is asked for, in its own session and hand-offs
        chosen = (_pick(E3_VARIANTS, variants) if variants else E3_PREREGISTERED) if s == 0 \
            else ("w8",)  # fmt: skip
        if s != 0:
            _main_tier_go(card, s)
            if variants and set(variants) != {"w8"}:
                raise CardError(f"{card} seed {s} runs w8 only (w4 and w8a8 are seed 0 only)")
        runs = [Run("E3", s, variant=v) for v in chosen]
        steps = [step for run in runs for step in (_experiment(run), *_test_evals(run))]
        gptq = tuple(r for r in runs if r.variant != "awq_w4")
        awq_runs = tuple(r for r in runs if r.variant == "awq_w4")
        handoffs: list[Handoff] = []
        if gptq:
            tag = runs_tag(gptq, variants=variants, all_variants=E3_PREREGISTERED)
            handoffs += [Handoff("quantized", gptq, f"E3_seed{s}{tag}_quantized"),
                         Handoff("outcomes", gptq, f"E3_seed{s}{tag}_outcomes")]  # fmt: skip
        if awq_runs:
            handoffs += [Handoff("quantized", awq_runs, f"E3_seed{s}_awq_w4_quantized"),
                         Handoff("outcomes", awq_runs, f"E3_seed{s}_awq_w4_outcomes")]  # fmt: skip
        return CardPlan(
            card, f"E3 post-training quantization, seed {s}", 1, tuple(steps),
            handoffs=tuple(handoffs),
            needs=(Need("adapter", Run("E2", s)),), seed=s, quantization=True, internet=True,
        )  # fmt: skip
    if card == "RC-E4":
        run = Run("E4", _seed(card, seed, EXPLORATORY_ONLY))
        # with the trained model attached (``E4_seed<k>_quantized``) the training is skipped and
        # only the evaluation runs (2026-12-17: the final session trained, then stage 06 failed)
        saved = Need("quantized", run)
        steps = (
            Step(f"train {run.label}", _script("02_train_student.py", *run.args()),
                 skip_if_present=saved),
            Step(f"validation {run.label}", _script("06_evaluate.py", *run.args())),
            Step(f"benchmark {run.label}", _script("07_benchmark_efficiency.py", *run.args())),
            *_test_evals(run),
        )  # fmt: skip
        return CardPlan(
            card, f"E4 quantization-aware distillation, seed {run.seed}", 1, steps,
            handoffs=(Handoff("quantized", (run,), f"E4_seed{run.seed}_quantized"),
                      Handoff("outcomes", (run,), f"E4_seed{run.seed}_outcomes"),
                      # a paused session's state (MEDCOMPRESS_STOP_AFTER_HOURS; 2026-11-24)
                      Handoff("resume", (run,), f"E4_seed{run.seed}_resume")),
            needs=(Need("teacher_cache", unless=saved), Need("resume", run, optional=True)),
            seed=run.seed,
            quantization=True, internet=True,
        )  # fmt: skip
    if card == "RC-E9":
        _no_seed(card, seed)
        run = Run("E9")
        steps = (
            Step(
                f"quantize {run.label}",
                _script("03_quantize.py", *run.args()),
                skip_if_present=Need("quantized", run),
            ),
            Step(f"validation {run.label}", _script("06_evaluate.py", *run.args())),
            Step(f"benchmark {run.label}", _script("07_benchmark_efficiency.py", *run.args())),
            *_test_evals(run),
        )
        return CardPlan(
            card, "E9 the teacher at 4 bit", 2, steps,
            handoffs=(Handoff("quantized", (run,), "E9_seed0_quantized"),),
            needs=(Need("teacher_adapter"),), quantization=True, internet=True,
        )  # fmt: skip
    if card == "RC-G2":
        _no_seed(card, seed)
        parts, steps, handoffs = g2_plan_parts(only)
        title = "Gate 2 pilot at B2, seed 0 (validation)"
        if only:
            title += ": " + ", ".join(parts)
        # a part's saved pruned model, when attached, is used and its stages 04-05 are skipped
        # (2026-11-18; scripts/run_experiment.py checks it against the committed removal.json)
        saved = tuple(Need("pruned", r, optional=True) for h in handoffs for r in h.runs)
        return CardPlan(
            card, title, 1, steps, handoffs=handoffs,  # the cache: only for the recoveries
            needs=(Need("adapter", Run("E2")),) + ((Need("teacher_cache"),) if handoffs else ())
            + saved,
            internet=True,
            notes=("the grid sessions of seed 0 attach these hand-offs and skip RC-G2's runs",),
        )  # fmt: skip
    if card in ("RC-E5", "RC-E6", "RC-E7"):
        s = _seed(card, seed, SEEDS)
        exp = card[-2:]
        criteria = _pick(E5_CRITERIA, variants) if exp == "E5" else (None,)
        run_budgets = picked_budgets
        choice = _main_tier_go(card, s)
        if choice is not None:  # seeds 1 and 2: B2 only, and only E7 and the comparator
            run_budgets = ("B2",)
            if exp != "E7":
                label, _, variant = str(choice["comparator"]).partition(":")
                if label != exp:
                    raise CardError(f"{card} seed {s}: the comparator is {choice['comparator']}; "
                                    f"{exp} has no seed {s} run (seed 0 only)")  # fmt: skip
                criteria = (variant or None,)
            entry = choice.get("entry") or {}
            if entry.get("variant") not in (None, *criteria) or entry.get("budget") not in (
                None,
                "B2",
            ):
                raise CardError(f"{card} seed {s}: the amendment's entry {entry} is not the "
                                f"comparator {choice['comparator']} at B2")  # fmt: skip
        rerun = amended_rerun(card, s, variants, budgets) if exp == "E5" else None
        if rerun is not None:  # H2's arm (amendment of 2026-12-13): seed 0 again, model saved
            run = Run(exp, s, rerun["budget"], rerun["variant"])
            return CardPlan(
                card, f"{exp} {run.variant} {run.budget} seed {s}: rerun with its model saved "
                "(amendment of 2026-12-13)", 1,
                (_experiment(run),
                 Step(f"reproduction check {run.label}",
                      _script("h2_rerun_check.py", *run.args()), inputs=False)),
                handoffs=(Handoff("pruned", (run,), f"{exp}_seed{s}_{run.variant}_{run.budget}"
                                  "_rerun_pruned"),
                          Handoff("outcomes", (run,), f"{exp}_seed{s}_{run.variant}_"
                                  f"{run.budget}_rerun_outcomes")),
                needs=(Need("adapter", Run("E2", s)), Need("teacher_cache")), seed=s,
                internet=True,
                notes=("the internal tests are not repeated: the committed rows and the saved "
                       "test outcomes of e5-act-b3-seed0 stay the seed-0 ones; never attach "
                       "this outcomes hand-off with that dataset (RC-EX1 stops on two copies)",),
            )  # fmt: skip
        runs = [Run(exp, s, b, v) for v in criteria for b in run_budgets]
        kept = runs if exp == "E7" else [r for r in runs if r.budget == "B2"]  # E8 / RC-T1
        tag = runs_tag(runs, variants=variants, budgets=budgets,
                       all_variants=E5_CRITERIA if exp == "E5" else ())  # fmt: skip
        handoffs = [Handoff("outcomes", tuple(runs), f"{exp}_seed{s}{tag}_outcomes")]
        if kept:  # named by the session's runs, as its outcomes
            handoffs.insert(0, Handoff("pruned", tuple(kept), f"{exp}_seed{s}{tag}_pruned"))
        return CardPlan(
            card, f"{exp} pruning grid, seed {s}", 1, tuple(_pruning(runs)),
            handoffs=tuple(handoffs),
            needs=(Need("adapter", Run("E2", s)), Need("teacher_cache"))
            + tuple(Need("pruned", r, optional=True) for r in runs if r in g2_runs()),
            seed=s, internet=True,
        )  # fmt: skip
    if card == "RC-E8":
        s = _seed(card, seed, EXPLORATORY_ONLY)
        runs = [Run("E8", s, b) for b in picked_budgets]
        steps = [step for run in runs for step in (_experiment(run), *_test_evals(run))]
        b2 = tuple(r for r in runs if r.budget == "B2")  # RC-T1 times B2
        return CardPlan(
            card, f"E8 clinical pruning + 4-bit, seed {s}", 1, tuple(steps),
            handoffs=(Handoff("quantized", b2, f"E8_seed{s}_quantized"),
                      Handoff("outcomes", tuple(runs),
                              f"E8_seed{s}{runs_tag(runs, budgets=budgets)}_outcomes")),
            needs=(Need("adapter", Run("E2", s)),)
            + tuple(Need("pruned", Run("E7", s, r.budget)) for r in runs),
            seed=s, quantization=True,
            internet=True,
        )  # fmt: skip
    if card in {f"RC-A{n}" for n in range(1, 7)}:
        # A1 at B2: 3 seeds for the secondary comparison E7 vs A1, seeds 1 and 2 under the
        # futility rule (2026-11-08); the other ablations seed 0 only
        s = _seed(card, seed, SEEDS if card == "RC-A1" else EXPLORATORY_ONLY)
        _main_tier_go(card, s)
        exp = card[3:]
        choices = ABLATION_VARIANTS[exp]
        if variants:
            choices = _pick([c for c in choices if c], variants)
        runs = [Run(exp, s, "B2", v) for v in choices]
        # the outcomes (validation and both tests) go to a hand-off: the exploratory analysis B
        # counts the A-series as a pruning family (2026-11-24)
        tag = runs_tag(runs, variants=variants, all_variants=ABLATION_VARIANTS[exp])
        return CardPlan(
            card, f"{exp} ablation at B2, seed {s}", 1, tuple(_pruning(runs)),
            handoffs=(Handoff("outcomes", tuple(runs), f"{exp}_seed{s}{tag}_outcomes"),),
            needs=(Need("adapter", Run("E2", s)), Need("teacher_cache")), seed=s, internet=True,
        )  # fmt: skip
    if card == "RC-R1":
        _no_seed(card, seed)
        choice = seed_plan_choice()  # E2 seeds 1 and 2 exist only if the futility rule let them
        e2_seeds = SEEDS if choice is not None and choice.get("futility_stop") is False else (0,)
        # E1: seed 0 only on the test (2026-11-08: seed 1's outputs were lost; E1 is a control
        # outside the 3-seed tier)
        runs = [Run("E0"), Run("E1", 0)] + [Run("E2", s) for s in e2_seeds]
        e2 = tuple(r for r in runs if r.exp == "E2")  # RC-C1 compares E2 with every arm
        steps = [
            dataclasses.replace(step, gpus=None if r.exp == "E0" else 1,  # the 7B on both T4s,
                                skip_if_tested=(r, split))  # the 3B students on one (2026-11-25)
            for r in runs
            for step, split in zip(_test_evals(r), ("test", "test_unfiltered"), strict=True)
        ]  # fmt: skip
        if not e0_operating_point_committed():  # E0's validation first (RC-E0a 3c, 2026-11-23)
            steps.insert(0, Step("validation E0 (operating point)",
                                 _script("06_evaluate.py", *Run("E0").args())))  # fmt: skip
        return CardPlan(
            card, "E0, E1, E2 on the test split", 2, tuple(steps),
            handoffs=(Handoff("outcomes", e2, "E2_test_outcomes"),
                      Handoff("outcomes", (Run("E0"),), "E0_test_outcomes"),  # flips vs E0
                      # E1 too: the exploratory analyses A and B read it (2026-11-20)
                      Handoff("outcomes", (Run("E1", 0),), "E1_test_outcomes")),
            needs=(Need("teacher_adapter"),)
            + tuple(Need("adapter", r) for r in runs if r.exp in ("E1", "E2"))
            # a resumed session attaches the outcomes already made (2026-11-25)
            + tuple(Need("outcomes", r, optional=True) for r in runs),
            internet=True,
        )  # fmt: skip
    if card == "RC-C1":
        _no_seed(card, seed)
        return CardPlan(
            card, "Paired comparisons (CPU)", 0,
            (Step("comparisons", _script("09_compare_arms.py")),
             Step("comparisons, unfiltered test", _script("09_compare_arms.py", "--unfiltered")),
             Step("tables and figures", _script("08_aggregate_results.py"), inputs=False)),
            # the arms of comparison_arms.py; stage 09 stops if one is missing (2026-12-06)
            needs=(Need("outcomes", text=comparison_arms.needs_text()),),
        )  # fmt: skip
    if card == "RC-X1":
        _no_seed(card, seed)
        if data_root is None or external_images is None:
            raise CardError("RC-X1 needs --data-root (the shared data) and --external-images")
        return CardPlan(
            card, "EndoBench part A: overlap (CPU)", 0,
            (Step("overlap", _script("prepare_data.py", "overlap", "--data-root", str(data_root),
                                     "--images", str(external_images), "--name", "endobench",
                                     "--dedup-threshold", "4"), inputs=False),),
        )  # fmt: skip
    if card == "RC-TT0":
        _no_seed(card, seed)
        return CardPlan(
            "RC-TT0", "Teacher feasibility: one LoRA step per setup, then rule 3", 2,
            (Step("feasibility, rule 3", _script("teacher_feasibility.py", "run"), inputs=False),),
            internet=True, quantization=True,
            notes=("commit results/smoke/RC-TT0/teacher_training.csv: RC-TT1 reads it",),
        )  # fmt: skip
    if card == "RC-TT1":
        _no_seed(card, seed)
        return CardPlan(
            "RC-TT1", "Our teacher adapter: training (resumable), hand-off, validation", 2,
            (Step("train the teacher", _script("train_teacher.py")),),
            internet=True, quantization=True,
            notes=("the script writes the hand-off E0_teacher_adapter itself",),
        )  # fmt: skip
    if card == "RC-E10":
        _no_seed(card, seed)
        run = Run("E10")
        check = Step(
            "tokenizer check (E2 or E1 recipe)",
            _script("check_tokenizer_match.py", "--config", "experiments/E10.yaml"),
        )
        return CardPlan(
            card, "E10 native 2B student, seed 0 (exploratory)", 1,
            (check, *_training(run), *_test_evals(run)),  # the tests: 2026-11-24
            handoffs=(Handoff("adapter", (run,), "E10_seed0_adapter"),
                      Handoff("outcomes", (run,), "E10_seed0_outcomes")),
            needs=(Need("teacher_cache"),), internet=True,
            notes=("training.mode was set from the tokenizer check on 2026-11-12 (offline_kd); "
                   "the 2B is pinned at revision 89644892",),
        )  # fmt: skip
    if card == "RC-E10Q":
        _no_seed(card, seed)
        run = Run("E10Q")
        steps = (
            Step(  # the amendment of 2026-11-13: the 2B's own fp16 check of seed 0's images
                "fp16 calibration check of the 2B (128 images)",
                _script("check_calibration.py", *run.args(), "--size", "128"),
            ),
            Step(
                f"quantize {run.label}",
                _script("03_quantize.py", *run.args()),
                skip_if_present=Need("quantized", run),
            ),
            Step(f"validation {run.label}", _script("06_evaluate.py", *run.args())),
            Step(f"benchmark {run.label}", _script("07_benchmark_efficiency.py", *run.args())),
            *_test_evals(run),  # 2026-11-24
        )
        return CardPlan(
            card, "E10 at 4 bit (GPTQ w4 of the merged 2B), seed 0 (exploratory)", 1, steps,
            handoffs=(Handoff("quantized", (run,), "E10Q_seed0_quantized"),
                      Handoff("outcomes", (run,), "E10Q_seed0_outcomes")),
            needs=(Need("adapter", Run("E10")),), quantization=True, internet=True,
            notes=("commit results/calibration/seed0_replaced.csv with the 2B's rows (model e10)",),
        )  # fmt: skip
    if card == "RC-T1":
        raise CardError("RC-T1 runs on the rented GPU, not on Kaggle: follow its card")
    if card in ("RC-L1", "RC-S1", "RC-S2", "RC-S3"):
        raise CardError(f"{card} has no runnable commands (see its card)")
    raise CardError(f"unknown or finished card {card!r}")


RUNNABLE_CARDS: tuple[str, ...] = (
    "RC-D1-calibrate", "RC-D1-embed", "RC-D1-label", "RC-D1", "RC-D1-counts", "RC-E0a",
    "RC-E0b", "RC-E1", "RC-E2", "RC-B0", "RC-E3", "RC-E4", "RC-E9", "RC-G2", "RC-E5", "RC-E6",
    "RC-E7", "RC-E8", "RC-A1", "RC-A2", "RC-A3", "RC-A4", "RC-A5", "RC-A6", "RC-R1", "RC-C1",
    "RC-E10", "RC-E10Q",
    "RC-X1", "RC-X2S", "RC-PH1", "RC-TT0", "RC-TT1",
)  # fmt: skip


def card_file(card: str, runs_dir: Path) -> Path:
    """The markdown card of ``card`` (``RC-D1-calibrate`` and ``RC-D1-counts`` are part of
    RC-D1; ``RC-D1-embed`` and ``RC-D1-label`` have cards of their own)."""
    upper = card.upper()
    if upper in ("RC-D1-EMBED", "RC-D1-LABEL"):
        base = "RC-D1-" + upper.rsplit("-", 1)[1].lower()
    else:
        base = "RC-D1" if upper.startswith("RC-D1") else card
    matches = sorted(Path(runs_dir).glob(f"{base}_*.md"))
    if len(matches) != 1:
        raise CardError(f"no single card file for {card} in {runs_dir}")
    return matches[0]


def card_status(path: Path) -> str:
    """The status word of a card (``- Status: `ready` ...``)."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- Status:") and "`" in stripped:
            return stripped.split("`")[1].strip().lower()
    raise CardError(f"{path} has no status line")
