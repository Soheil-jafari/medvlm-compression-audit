"""The models of the amendment of 2026-12-27 (pre-registration section 10), a list of its own.

Decided after the results of both tests were seen: post hoc and exploratory. The 8 follow-up
models (part A: the recipe on E2 and on the 7 B2 pruning arms, seed 0) and E3 ``w8`` and ``w4`` at
seeds 1 and 2 (part B). ``external_models.EXTERNAL_MODELS`` keeps its 28; nothing that makes a
frozen output (T6, the comparisons, the tables per centre, the verdicts) reads this list or the
files of its models, which have their own places and names:

* rows: ``results/exploratory/post_hoc/<label>/post_hoc_<split>.csv`` (not ``metrics*.csv``, the
  names the aggregator reads);
* outcomes: ``<output_root>/post_hoc/<label>/internal/`` (validation and the internal tests) and
  ``.../external/`` (PolypGen), never a run's own folder, which stage 09 reads.

:func:`quantized_plan` is RC-E3's session for one quantized seed; :func:`post_hoc_plan` is
RC-PH1's, one model on PolypGen.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medcompress.cards import CardError, CardPlan, Handoff, Need, Run, Step, _script

CARD = "RC-PH1"
AMENDMENT = "amendment of 2026-12-27"
SUBDIR = "post_hoc"
INTERNAL = "internal"
EXTERNAL = "external"


@dataclass(frozen=True)
class PostHocModel:
    """One post hoc model: its run, and whether it is the follow-up recipe on that arm."""

    run: Run
    recipe: bool = False

    @property
    def key(self) -> str:
        """``E7-B2-recipe-s0``, ``E3-w8-s1``: the name ``--only`` takes."""
        parts = [self.run.exp, self.run.variant or "", self.run.budget or "",
                 "recipe" if self.recipe else "", f"s{self.run.seed}"]  # fmt: skip
        return "-".join(p for p in parts if p)

    @property
    def label(self) -> str:
        """``E7_B2_recipe_seed0``, ``E3_w8_seed1``: its folder's name."""
        return self.key.rpartition("-s")[0].replace("-", "_") + f"_seed{self.run.seed}"

    def outcomes(self, part: str) -> tuple[tuple[str, str], ...]:
        """The hand-off item of its outcomes, ``part`` :data:`INTERNAL` or :data:`EXTERNAL`."""
        return (("output_root", f"{SUBDIR}/{self.label}/{part}"),)

    @property
    def needs(self) -> tuple[Need, ...]:
        """What its PolypGen session loads: E2 of its seed, then the follow-up model (its adapter
        and the validation margins it must reproduce), or the codes and its validation outcomes
        (its thresholds)."""
        parent = Need("adapter", Run("E2", self.run.seed))
        if self.recipe:
            from medcompress.compression import fbr_followup as fu

            folder = f"{fu.SUBDIR}/{fu.followup_label(self.run.context)}/seed0"
            return (parent, Need("adapter", self.run, text=f"{self.run.label} follow-up model",
                                 items=(("checkpoint_root", folder),)))  # fmt: skip
        return (parent, Need("quantized", self.run),
                Need("outcomes", self.run, text=f"{self.run.label} validation outcomes",
                     items=self.outcomes(INTERNAL)))  # fmt: skip


RECIPE_MODELS: tuple[PostHocModel, ...] = tuple(
    PostHocModel(run, recipe=True)
    for run in (
        Run("E2"), Run("E5", budget="B2", variant="magnitude"),
        Run("E5", budget="B2", variant="activation"), Run("E5", budget="B2", variant="taylor"),
        Run("E5R", budget="B2"), Run("E6", budget="B2"), Run("E7", budget="B2"),
        Run("E7U", budget="B2"),
    )
)  # fmt: skip
"""Part A: the 8 saved follow-up models (``fbrf-*-seed0``)."""
QUANTIZED_SEEDS: tuple[PostHocModel, ...] = tuple(
    PostHocModel(Run("E3", seed, variant=v)) for v in ("w8", "w4") for seed in (1, 2)
)
"""Part B: E3 ``w8`` and ``w4`` at seeds 1 and 2."""
POST_HOC_MODELS: tuple[PostHocModel, ...] = (*RECIPE_MODELS, *QUANTIZED_SEEDS)


def post_hoc_model(key: str) -> PostHocModel:
    """The model named ``key``; any other name is refused."""
    for model in POST_HOC_MODELS:
        if model.key == key:
            return model
    raise CardError(f"{key!r} is not one of the {len(POST_HOC_MODELS)} post hoc models "
                    f"({AMENDMENT}): {', '.join(m.key for m in POST_HOC_MODELS)}")  # fmt: skip


def quantized_plan(run: Run, entry: Mapping[str, Any]) -> CardPlan:
    """RC-E3's session for one quantized seed (part B): the codes from E2 of the seed with seed
    0's settings and calibration set, then validation and both internal tests. ``entry``: the
    amendment's (``cards.post_hoc_seed``), which names the calibration seed."""
    model = post_hoc_model(PostHocModel(run).key)
    first = Run("E3", int(entry["calibration_seed"]), variant=run.variant)
    script = "post_hoc.py"
    return CardPlan(
        "RC-E3", f"E3 {run.variant} seed {run.seed}, post hoc ({AMENDMENT})", 1,
        (Step(f"quantize {run.label}", _script(script, "quantize", *run.args(),
              "--calibration-seed", str(first.seed))),
         Step(f"validation and internal tests {run.label}",
              _script(script, "internal", *run.args()))),
        handoffs=(Handoff("quantized", (run,), f"E3_seed{run.seed}_{run.variant}_quantized"),
                  Handoff("outcomes", (run,), f"E3_seed{run.seed}_{run.variant}_post_hoc_outcomes",
                          items=model.outcomes(INTERNAL))),
        needs=(Need("adapter", Run("E2", run.seed)), Need("quantized", first)),
        seed=run.seed, quantization=True, internet=True,
        notes=(f"commit results/exploratory/{SUBDIR}/{model.label}/",),
    )  # fmt: skip


def post_hoc_plan(only: Sequence[str] | None, images: Path | None, frozen: Path | None) -> CardPlan:
    """RC-PH1's session: one post hoc model on PolypGen (``--only <key>``)."""
    if not only or len(only) != 1:
        raise CardError(f"{CARD} scores one model per session: --only <model> (one of "
                        f"{', '.join(m.key for m in POST_HOC_MODELS)})")  # fmt: skip
    model = post_hoc_model(only[0])
    if images is None or frozen is None:
        raise CardError(f"{CARD} needs --external-images (PolypGen's root) and --external-set "
                        "(the private frozen set)")  # fmt: skip
    run = model.run
    argv = ["external", *(["--recipe"] if model.recipe else []), *run.args(),
            "-o", f"paths.external_root={Path(images).as_posix()}",
            "-o", f"paths.external_set={Path(frozen).as_posix()}"]  # fmt: skip
    return CardPlan(
        CARD, f"PolypGen, post hoc: {model.key} ({AMENDMENT})", 1,
        (Step(f"external test {model.key}", _script("post_hoc.py", *argv), gpus=1),),
        handoffs=(Handoff("outcomes", (run,), f"{model.label}_post_hoc_external_outcomes",
                          items=model.outcomes(EXTERNAL)),),
        needs=model.needs, quantization=not model.recipe, internet=True,
        notes=(f"commit results/exploratory/{SUBDIR}/{model.label}/",),
    )  # fmt: skip
