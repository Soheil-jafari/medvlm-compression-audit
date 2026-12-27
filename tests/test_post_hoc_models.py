"""The post hoc list and its two sessions (amendment of 2026-12-27): the exception to the futility
stop is exactly E3 w8 and w4 at seeds 1 and 2, needs the recorded confirmation, and the frozen
list of 28 does not change."""

from __future__ import annotations

from pathlib import Path

import pytest

from medcompress import cards as cards_mod
from medcompress.card_runner import need_path, reader_configs, wanted_items
from medcompress.cards import CardError, Run, build_plan
from medcompress.config import load_config
from medcompress.external_models import EXTERNAL_MODELS
from medcompress.post_hoc_models import POST_HOC_MODELS, QUANTIZED_SEEDS, RECIPE_MODELS

ROOTS = {"external_images": Path("/kaggle/input/pg"), "external_set": Path("/kaggle/input/set")}


@pytest.fixture
def confirmed(monkeypatch: pytest.MonkeyPatch) -> dict:
    amendment = cards_mod.post_hoc_runs() | {"confirmed": "Soheil, 2026-12-27"}
    monkeypatch.setattr(cards_mod, "post_hoc_runs", lambda: amendment)
    return amendment


def test_the_list_is_the_amendments_twelve_and_apart_from_the_frozen_28() -> None:
    assert len(EXTERNAL_MODELS) == 28 and len(RECIPE_MODELS) == 8
    assert {(m.run.exp, m.run.variant, m.run.seed) for m in QUANTIZED_SEEDS} == {
        ("E3", v, s) for v in ("w8", "w4") for s in (1, 2)
    }
    assert {m.run.seed for m in RECIPE_MODELS} == {0}
    assert {m.run.budget for m in RECIPE_MODELS} == {None, "B2"}
    assert len({m.key for m in POST_HOC_MODELS} | {m.label for m in POST_HOC_MODELS}) == 24
    frozen = {m.run for m in EXTERNAL_MODELS}
    assert not frozen & {m.run for m in QUANTIZED_SEEDS}
    # the outcomes never sit in a run's own folder, which the registered comparison reads
    for model in POST_HOC_MODELS:
        for part in ("internal", "external"):
            assert model.outcomes(part)[0][1].startswith("post_hoc/")


def test_the_committed_exception_names_only_the_four_seeds() -> None:
    amendment = cards_mod.post_hoc_runs()
    assert amendment["date"] == "2026-12-27" and "item 5" in amendment["exception_to"]
    assert amendment["seed_runs"] == [
        {"card": "RC-E3", "variants": ["w8", "w4"], "seeds": [1, 2], "calibration_seed": 0}
    ]


def test_the_quantized_seeds_wait_for_the_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = cards_mod.post_hoc_runs() | {"confirmed": ""}
    monkeypatch.setattr(cards_mod, "post_hoc_runs", lambda: empty)
    for seed in (1, 2):
        for variant in ("w8", "w4"):
            with pytest.raises(CardError, match="futility rule stopped.*waits for Soheil"):
                build_plan("RC-E3", seed, variants=[variant])


def test_only_the_four_seeds_pass_the_stop(confirmed: dict) -> None:
    for seed in (1, 2):
        for variants in (None, ["w8a8"], ["awq_w4"], ["w8", "w4"]):
            with pytest.raises(CardError, match="futility rule stopped"):
                build_plan("RC-E3", seed, variants=variants)
        for card in ("RC-E6", "RC-A1"):
            with pytest.raises(CardError, match="futility rule stopped"):
                build_plan(card, seed)
        for variant in ("w8", "w4"):
            plan = build_plan("RC-E3", seed, variants=[variant])
            assert [s.argv[1] for s in plan.steps] == ["quantize", "internal"]
            assert plan.steps[0].argv[-2:] == ("--calibration-seed", "0")
            assert [n.label for n in plan.needs] == [
                f"E2 seed{seed} adapter", f"E3 {variant} seed0 quantized",
            ]  # fmt: skip
            assert {h.name: h.kind for h in plan.handoffs} == {
                f"E3_seed{seed}_{variant}_quantized": "quantized",
                f"E3_seed{seed}_{variant}_post_hoc_outcomes": "outcomes",
            }
            assert plan.quantization and plan.gpus == 1
    # seed 0 is the registered session, unchanged
    assert any("benchmark" in s.label or "run E3" in s.label for s in build_plan("RC-E3", 0).steps)


def test_no_stop_means_no_exception(confirmed: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    go = {"comparator": "E6", "futility_stop": False}
    monkeypatch.setattr(cards_mod, "seed_plan_choice", lambda: go)
    with pytest.raises(CardError, match="w8 only"):
        build_plan("RC-E3", 2, variants=["w4"])


@pytest.mark.parametrize("model", POST_HOC_MODELS, ids=lambda m: m.key)
def test_each_polypgen_session_reads_its_model_and_nothing_else(model) -> None:  # noqa: ANN001
    plan = build_plan("RC-PH1", only=[model.key], **ROOTS)
    (step,) = plan.steps
    assert step.argv[:2] == ("scripts/post_hoc.py", "external")
    assert ("--recipe" in step.argv) == model.recipe
    assert plan.needs[0].run == Run("E2", model.run.seed) and plan.needs[0].kind == "adapter"
    (handoff,) = plan.handoffs
    assert handoff.name == f"{model.label}_post_hoc_external_outcomes"  # shared with authors only
    config = load_config("base.yaml")
    for need in plan.needs:
        assert need_path(need, config) is not None  # each is checked before any GPU work
    items, any_outcomes = wanted_items(plan, config)
    assert not any_outcomes  # no other attached outcomes are taken along
    assert len(items) >= len(plan.needs)
    assert reader_configs(plan)


def test_the_card_takes_one_of_its_models_and_both_folders() -> None:
    for only in (None, [], ["E3-w8-s0"], ["E7-B2-s0"], ["E3-w8-s1", "E3-w8-s2"]):
        with pytest.raises(CardError):
            build_plan("RC-PH1", only=only, **ROOTS)
    with pytest.raises(CardError, match="external-images"):
        build_plan("RC-PH1", only=["E3-w8-s1"])
    with pytest.raises(CardError, match="no seed"):
        build_plan("RC-PH1", 1, only=["E3-w8-s1"], **ROOTS)
    with pytest.raises(CardError):  # RC-X2S keeps its 28
        build_plan("RC-X2S", only=["E3-w8-s1"], **ROOTS)
