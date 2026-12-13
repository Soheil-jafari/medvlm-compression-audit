"""The arms RC-C1 compares, and where each one's seed-0 test outcomes are (2026-12-06).

Stage 09 (``evaluation/compare_stage.py``) reads every arm below and stops before computing
anything if one has no seed-0 test outcomes, filtered or unfiltered: an arm is never left out
without a word. The list is the arms stage 09 already read, as registered: E2 and every E3-E8
variant and budget (section 11; E3 ``awq_w4`` by the amendment of 2026-11-20, addition C), A1 at
B2 (the secondary comparison, amendment of 2026-11-08), E10 (item 14.3) and E10Q (clarification
of 2026-11-14); plus E0, which the secondary rows read (E2 against E0, the flips; added
2026-12-06, confirmed by the research lead on 2026-12-06). It is the one list in the code;
the card's needs text is built from it, and a test checks it against the registry, the RC-C1
card and the card's needs text. There is no way to skip an arm: if one cannot be had, the
research lead decides, and that decision is recorded before this list changes.

``where`` names the private dataset as the run cards record it (a hand-off is found by its
manifest, so its folder name only helps a person find it); "scheduled" marks a run not made yet.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ComparedArm:
    """One arm: an experiment label (``E5:taylor``), its budget (``""`` if none), its dataset."""

    label: str
    budget: str
    where: str

    @property
    def name(self) -> str:
        """``E5:taylor@B2`` style, as stage 09 names arms."""
        return f"{self.label}@{self.budget}" if self.budget else self.label


_E5_B2_SOHEIL = "the RC-E5 B2 test session's `E5_seed0_outcomes` (Soheil: magnitude and activation)"
_AMENDED = "; seeds 1 and 2 (amendment of 2026-12-13): "
"""Seeds 1 and 2 of the yardstick's arms (exploratory). Optional: without them the arm is read
at seed 0; with one of the two, stage 09 stops (never 2 seeds)."""
_SEEDS_E2 = _AMENDED + "`e2-seed1-adapter`, `e2-seed2-adapter` (`E2_seed<k>_outcomes`)"
_SEEDS_E5 = _AMENDED + "`e5-mag-b2-seed1`, `e5-mag-b2-seed2` (`E5_seed<k>_magnitude_B2_outcomes`)"
_SEEDS_E7 = _AMENDED + "`e7-b2-seed1`, `e7-b2-seed2` (`E7_seed<k>_outcomes`)"

COMPARED_ARMS: tuple[ComparedArm, ...] = (
    ComparedArm("E0", "", "`r1-e0-test-outcomes` (RC-R1, `E0_test_outcomes`)"),
    ComparedArm("E2", "", "`r1-e1-e2-test-outcomes` (RC-R1, `E2_test_outcomes`)" + _SEEDS_E2),
    ComparedArm("E3:w8", "", "`e3-seed0-handoff` (account 3, `E3_seed0_outcomes`)"),
    ComparedArm("E3:w4", "", "`e3-seed0-handoff` (account 3, `E3_seed0_outcomes`)"),
    ComparedArm("E3:w8a8", "", "`e3-seed0-handoff` (account 3, `E3_seed0_outcomes`)"),
    ComparedArm("E3:awq_w4", "", "`e3-seed0-awq` (`E3_seed0_awq_w4_outcomes`)"),
    ComparedArm("E4", "", "the last RC-E4 session's `e4-seed0-s<n>` (`E4_seed0_outcomes`)"),
    ComparedArm("E5:magnitude", "B1", "`e5-mag-b1-seed0` (`E5_seed0_magnitude_B1_outcomes`)"),
    ComparedArm("E5:magnitude", "B2", _E5_B2_SOHEIL + _SEEDS_E5),
    ComparedArm("E5:magnitude", "B3", "`e5-mag-b3-seed0` (`E5_seed0_magnitude_B3_outcomes`)"),
    ComparedArm("E5:activation", "B1", "`e5-act-b1-seed0` (`E5_seed0_activation_B1_outcomes`)"),
    ComparedArm("E5:activation", "B2", _E5_B2_SOHEIL),
    ComparedArm("E5:activation", "B3", "`e5-act-b3-seed0` (`E5_seed0_activation_B3_outcomes`)"),
    ComparedArm("E5:taylor", "B1", "`e5-tay-b1-seed0` (`E5_seed0_taylor_B1_outcomes`)"),
    ComparedArm("E5:taylor", "B2",
                "the RC-E5 B2 test session's `E5_seed0_outcomes` (account 3: Taylor)"),
    ComparedArm("E5:taylor", "B3", "`e5-tay-b3-seed0` (`E5_seed0_taylor_B3_outcomes`)"),
    ComparedArm("E6", "B1", "`e6-b1-seed0` (`E6_seed0_B1_outcomes`)"),
    ComparedArm("E6", "B2", "the RC-E6 B2 test session's `E6_seed0_outcomes` (account 3)"),
    ComparedArm("E6", "B3", "`e6-b3-seed0` (`E6_seed0_B3_outcomes`)"),
    ComparedArm("E7", "B1", "`e7-b1-seed0` (`E7_seed0_B1_outcomes`)"),
    ComparedArm("E7", "B2", "RC-E7's seed-0 B2 test outcomes (Amir)" + _SEEDS_E7),
    ComparedArm("E7", "B3", "`e7-b3-seed0` (`E7_seed0_B3_outcomes`)"),
    ComparedArm("E8", "B1", "`stamir/e8-b1-seed0` (`E8_seed0_B1_outcomes`)"),
    ComparedArm("E8", "B2", "`stamir/e8-b2-seed0` (`E8_seed0_B2_outcomes`)"),
    ComparedArm("E8", "B3", "`stamir/e8-b3-seed0` (`E8_seed0_B3_outcomes`)"),
    ComparedArm("A1", "B2", "`a1-b2-seed0` (`A1_seed0_outcomes`)"),
    ComparedArm("E10", "", "`e10-seed0-outcomes` (X1's files re-packed, `E10_seed0_outcomes`)"),
    ComparedArm("E10Q", "", "`e10q-seed0` (Z1, `E10Q_seed0_outcomes`)"),
)  # fmt: skip


def needs_text() -> str:
    """The RC-C1 card's needs line: every arm by name."""
    names = ", ".join(arm.name for arm in COMPARED_ARMS)
    return (f"seed-0 test outcomes, filtered and unfiltered, of all {len(COMPARED_ARMS)} "
            f"compared arms: {names}")  # fmt: skip
