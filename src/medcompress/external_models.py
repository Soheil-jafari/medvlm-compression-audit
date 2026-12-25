"""The models scored on the external test (amendment of 2026-12-13, item 3): exactly 28.

The 21 saved seed-0 models, the 6 seed models of the yardstick (E2, E7 at B2 and E5 magnitude
at B2, seeds 1 and 2) and E5 activation at B3, seed 0 (H2's arm, from its rerun). The 19
models whose weights were never saved are scored on the internal tests only (a deviation,
listed in the paper). The scoring card (RC-X2S) scores one of these per call and refuses any
other; each model's hand-offs follow from how ``runner.load_run_model`` loads it. One more
call, ``--only compare``, runs the comparisons on PolypGen (with and without centre C4) and the
exploratory metrics per centre (note of 2026-12-25) on CPU.

Time (amendment of 2026-12-14): with N images in the frozen set, S in its image-reliance subset
(at most 1,000) and P_S masked positives in the subset, one model does at most N + 3S + 3P_S
forward passes: the probe on every image; the image-reliance base, blank and other-image passes
on the subset (the last only for a paired image); the audit's original, lesion-masked and
random-masked passes on the subset's masked positives:
``T = t * (N + 3S + 3P_S) + load time`` (:func:`scoring_seconds`; the count is tested). t per
yes/no probe at side 672 on a T4, RC-S0b run 2 (synthetic probes): 0.414 s for the 3B student
and 0.584 s for the teacher (on the base teacher, not E0's adapter on two T4s); not measured for
the 2B (E10, E10Q) or the quantized models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from medcompress.cards import CardError, CardPlan, Handoff, Need, Run, Step, _script

CARD = "RC-X2S"
COMPARE = "compare"
SECONDS_PER_PASS_3B_T4 = 0.414
"""The 3B student, one yes/no probe at side 672 on one T4 (RC-S0b run 2, D05 and D07)."""
SECONDS_PER_PASS_TEACHER_T4 = 0.584
"""The teacher, same measurement (RC-S0b run 2, D05)."""
TEACHER_EXPERIMENTS = frozenset({"E0", "E9"})
"""Read on both T4s (the 7B teacher), as on the internal tests."""
QUANTIZED = frozenset({"E3", "E4", "E8", "E9", "E10Q"})


@dataclass(frozen=True)
class ExternalModel:
    """One model of the external test: its run and the hand-offs it loads from."""

    run: Run
    needs: tuple[Need, ...]

    @property
    def key(self) -> str:
        """``E5-magnitude-B2-s0``: the name ``--only`` takes."""
        parts = [self.run.exp, self.run.variant or "", self.run.budget or "", f"s{self.run.seed}"]
        return "-".join(p for p in parts if p)


def _student(run: Run) -> tuple[Need, ...]:
    return (Need("adapter", Run("E2", run.seed)),)


def _model(run: Run) -> ExternalModel:
    """The hand-offs ``load_run_model`` reads for ``run``."""
    if run.exp == "E0":
        needs: tuple[Need, ...] = (Need("teacher_adapter"),)
    elif run.exp in ("E1", "E2", "E10"):
        needs = (Need("adapter", run),)
    elif run.exp in ("E5", "E6", "E7", "E5R", "E7U"):  # E2 of the seed, the removal replayed
        needs = (*_student(run), Need("pruned", run))
    elif run.exp == "E3":
        needs = (*_student(run), Need("quantized", run))
    elif run.exp == "E8":  # E7 of the same budget, then the codes
        needs = (*_student(run), Need("pruned", Run("E7", run.seed, run.budget)),
                 Need("quantized", run))  # fmt: skip
    elif run.exp == "E9":
        needs = (Need("teacher_adapter"), Need("quantized", run))
    elif run.exp == "E10Q":
        needs = (Need("adapter", Run("E10", run.seed)), Need("quantized", run))
    elif run.exp == "E4":  # the pretrained student with its quantization-aware codes
        needs = (Need("quantized", run),)
    else:
        raise ValueError(f"no external-test loader for {run.exp}")
    return ExternalModel(run, needs)


_SAVED_SEED0: tuple[Run, ...] = (
    Run("E0"), Run("E1"), Run("E2"), Run("E10"),
    Run("E3", variant="w4"), Run("E3", variant="w8"), Run("E3", variant="w8a8"),
    Run("E3", variant="awq_w4"), Run("E9"),
    Run("E5", budget="B2", variant="magnitude"), Run("E5", budget="B2", variant="activation"),
    Run("E5", budget="B2", variant="taylor"), Run("E6", budget="B2"), Run("E7", budget="B2"),
    Run("E5R", budget="B2"), Run("E7U", budget="B2"), Run("E7", budget="B1"),
    Run("E7", budget="B3"), Run("E8", budget="B2"), Run("E10Q"), Run("E4"),
)  # fmt: skip
"""The 21 saved seed-0 models of item 3."""
_SEED_MODELS: tuple[Run, ...] = tuple(
    run for s in (1, 2)
    for run in (Run("E2", s), Run("E7", s, "B2"), Run("E5", s, "B2", "magnitude"))
)  # fmt: skip
"""The 6 models of the yardstick (item 1)."""
H2_ARM_RERUN = Run("E5", 0, "B3", "activation")
"""H2's arm on the external test, from its rerun (item 2)."""
EXTERNAL_MODELS: tuple[ExternalModel, ...] = tuple(
    _model(r) for r in (*_SAVED_SEED0, *_SEED_MODELS, H2_ARM_RERUN)
)
"""Exactly the 28 models of the amendment of 2026-12-13, item 3."""


RERUN_ROOT = Path("results") / "exploratory" / "rerun" / "E5_activation_B3_seed0"
RERUN_CHECK = RERUN_ROOT / "check.json"
"""The committed reproduction check of H2's arm: it decides where the rerun's thresholds and
removal set are read from (never a flag)."""


def model_by_key(key: str) -> ExternalModel:
    """The model named ``key`` (:attr:`ExternalModel.key`); any other name is refused."""
    found = [m for m in EXTERNAL_MODELS if m.key == key]
    if not found:
        keys = ", ".join(m.key for m in EXTERNAL_MODELS)
        raise CardError(
            f"{key!r} is not one of the 28 models of the external test "
            f"(amendment of 2026-12-13, item 3): {keys}"
        )
    return found[0]


def rerun_overrides(repo: Path) -> list[str]:
    """The ``-o`` overrides of H2's arm: thresholds from the rerun's own validation rows if
    its rows differ from the committed ones, its own ``removal.json`` if that differs."""
    import json

    path = Path(repo) / RERUN_CHECK
    if not path.is_file():
        raise CardError(
            f"{RERUN_CHECK.as_posix()} is not committed: H2's arm is scored "
            "only after its reproduction check (amendment of 2026-12-13, item 2)"
        )
    check = json.loads(path.read_text(encoding="utf-8"))
    root = (Path(repo) / RERUN_ROOT).as_posix()
    out = []
    if not check["identical"]:
        out += ["-o", f"evaluation.thresholds_root={root}"]
    if not check["removal_json_identical"]:
        out += ["-o", f"evaluation.removal_root={root}"]
    return out


def handoff_name(run: Run) -> str:
    """``E5_seed0_activation_B3_external_outcomes``: the hand-off of one model's scoring."""
    parts = [run.exp, f"seed{run.seed}", run.variant or "", run.budget or "", "external_outcomes"]
    return "_".join(p for p in parts if p)


def scoring_seconds(
    images: int,
    subset: int,
    subset_positives: int,
    seconds_per_pass: float = SECONDS_PER_PASS_3B_T4,
    load_seconds: float = 0.0,
) -> float:
    """``T = t * (N + 3S + 3P_S) + load time``: one model on N images, S of them in the
    image-reliance subset, P_S of those masked positives (module docstring)."""
    return seconds_per_pass * (images + 3 * subset + 3 * subset_positives) + load_seconds


def external_plan(
    only: Sequence[str] | None,
    images: Path | None,
    frozen: Path | None,
    repo: Path,
) -> CardPlan:
    """The plan of one RC-X2S session: one model (``--only <key>``), or ``--only compare``."""
    if not only or len(only) != 1:
        keys = ", ".join(m.key for m in EXTERNAL_MODELS)
        raise CardError(
            f"{CARD} scores one model per session: --only <model> (one of "
            f"{keys}), or --only {COMPARE}"
        )
    if only[0] == COMPARE:
        return CardPlan(
            CARD, "PolypGen: paired comparisons, with and without C4; metrics per centre (CPU)", 0,
            (Step("comparisons, external test", _script("09_compare_arms.py", "--external")),
             Step("comparisons, external test without C4",
                  _script("09_compare_arms.py", "--external-no-c4")),
             Step("tables and figures", _script("08_aggregate_results.py"), inputs=False),
             # after the registered results, so that a stop here costs none of them
             Step("metrics per centre, exploratory", _script("polypgen_centres.py")),
             Step("tables per centre", _script("08_aggregate_results.py"), inputs=False)),
            needs=(Need("outcomes", text="the external outcomes of the 28 models ("
                        + ", ".join(handoff_name(m.run) for m in EXTERNAL_MODELS) + ")"),),
        )  # fmt: skip
    model = model_by_key(only[0])
    if images is None or frozen is None:
        raise CardError(f"{CARD} needs --external-images (PolypGen's root) and --external-set "
                        "(the private frozen set of part A)")  # fmt: skip
    run = model.run
    argv = [*run.args(), "-o", "evaluation.split=external_test",
            "-o", f"paths.external_root={Path(images).as_posix()}",
            "-o", f"paths.external_set={Path(frozen).as_posix()}"]  # fmt: skip
    if run == H2_ARM_RERUN:
        argv += rerun_overrides(repo)
    teacher = run.exp in TEACHER_EXPERIMENTS
    step = Step(f"external test {run.label}", _script("06_evaluate.py", *argv),
                gpus=None if teacher else 1, skip_if_tested=(run, "external_test"))  # fmt: skip
    return CardPlan(
        CARD, f"PolypGen: {run.label} on the external test", 2 if teacher else 1, (step,),
        handoffs=(Handoff("outcomes", (run,), handoff_name(run)),),
        needs=model.needs, quantization=run.exp in QUANTIZED, internet=True,
        notes=(f"commit results/{run.context.run_dir('').as_posix()}/metrics_external.csv",),
    )  # fmt: skip
