# Run card RC-PH1: the post hoc models on PolypGen (amendment of 2026-12-27)

## 1. What and why

- Stage: S11, after the results. Pre-registration, section 10, "Amendment of 2026-12-27": **decided after the results of both
  tests were seen; post hoc and exploratory**. No p-value, no correction, no verdict; no frozen number changes.
- Experiments: none trained here. Scores 12 saved models on PolypGen, one per session step:
  - part A: the 8 follow-up models (E2 and the 7 B2 pruning arms with the follow-up recipe, seed 0);
  - part B: E3 `w8` and `w4` at seeds 1 and 2, quantized by RC-E3 on account 3.
- The list is `src/medcompress/post_hoc_models.py`, apart from RC-X2S's 28 (`external_models.py`), which does not change.
- Status: `ready` (2026-12-27). Part A can run now. Part B waits for RC-E3's four datasets; the exception
  to item 5 of the amendment of 2026-12-13 is confirmed (Soheil and Amir, 2026-12-27).

## 2. Requirements

- The frozen set, its digest and the drop list, as RC-X2S (section 2 there); the same passes, subset and settings.
- Part A: the follow-up model must reproduce its saved validation margins within 0.05 before it sees PolypGen; its thresholds
  are those of its committed validation rows (`results/exploratory/fbr_followup/<arm>/`).
- Part B: the thresholds are those of the model's own validation pass, read from its outcomes.

## 2b. Shared data, hand-offs and the unattended run

- **Who:** Soheil. Never account 3: Dr Ali's permission covers the two authors only.
- **Kaggle:** GPU T4 x2 (one is used), Internet on.
- **Attach:** the shared data, `polypgen-raw-packed`, `polypgen-external-set`, E2's adapter of the seed, and the model's dataset;
  the addresses are in `SESSIONS_2026-12-27_post_hoc.md`, section 4.
- **Unattended:** `python scripts/run_card.py --card RC-PH1 --only <model> --external-images $POLYPGEN --external-set $FROZEN`, for example
  `--only E7-B2-recipe-s0` or `--only E3-w8-s1`.
- **Hand-off it writes:** `<label>_post_hoc_external_outcomes` (per-probe answers, hashed ids), shared with the other author only.

## 3. Steps

The cell and its blocks: `SESSIONS_2026-12-27_post_hoc.md`, section 4 (P1, P2, P3). The script is `scripts/post_hoc.py external`.
A model that already has rows is refused: nothing is scored twice.

## 4. Results to commit

`results/exploratory/post_hoc/<label>/post_hoc_external_test.csv` with its interval file, unchanged, and the run report.
The analyses are `scripts/post_hoc_analysis.py` (section 5 of the session page).

## 5. After the run

Not run yet.
