# Run cards

GPU jobs are run by team members on their own dataset access (Kaggle, Colab or a
rented GPU). The agent prepares each job as a run card (`TEMPLATE.md`); the person
who runs it commits the result CSVs and the completed card. The agent picks up the
results in its next iteration.

Since 2026-10-17 every card after RC-D1 reads the **shared data** (one private Kaggle dataset
written by RC-D1) with `--data-root`, and the outputs of earlier runs (**hand-offs**, one private
dataset each) with `--from`. Both are verified by their SHA-256 manifests before anything runs.
A card runs unattended with `notebooks/run_card.ipynb` (Save & Run All), which calls
`scripts/run_card.py`. Section 2b of each card says what to attach and what it hands off. How to
set up an account: `docs/team_setup.md`. Who runs what, week by week: `docs/schedule.md`.
**Since 2026-11-29** a run can save its hand-offs itself (`run_card.py --save-dataset <slug>`)
and always writes one `results_<label>.zip` to download; the remaining seed-0 runs use the cell
of `SESSIONS_2026-11-24_seed0_phase_b.md`, which does both (one-time setup and the layout test:
`docs/team_setup.md`, section 5b). The per-card cells and the notebook still work without it.

Since 2026-10-29 (D02 amendments 6 and 7) every model is scored on three tests:
- the test split: the filtered test, a "reduced-leakage" test (F = 0.86), co-primary;
- the unfiltered test: the filtered test with the removed test images added back;
- the external test from another centre, co-primary (RC-X2; not built yet).

The strict subset was dropped: at F = 0.86 it is the whole filtered test. The shared data of
every card are RC-D1 run 4b's private dataset `medcompress-data`: its `split_sha256` is pinned
in `configs/data/kvasir_vqa_x1.yaml` and checked when the data are attached.

Today the first two are scored as separate splits. In the runner, each step `test evaluation
<run>` is followed by `unfiltered test evaluation <run>`. Section 2b of a card may still list only the first. By hand, run each
`06_evaluate.py ... -o evaluation.split=test` again with `-o evaluation.split=test_unfiltered`.
Its rows go to `metrics_test_unfiltered.csv`, its outcomes to `outcomes_test_unfiltered.npz`.

## Queue

| Card | Stage | What | Who | Status |
|---|---|---|---|---|
| [RC-D1](RC-D1_data_preparation.md) | S03 | Data preparation: download, image-disjoint re-split of all images (70/15/15 by near-duplicate group), mask links, aggregate counts, the shared-data dataset; pass 2 recounts after the label values | Soheil | **done** (run 4b, 2026-10-29: shared data `medcompress-data`, `split_sha256` 54dfa70a...); pass 2 recounts after the label values; runs 1-4 not used |
| [RC-D1-embed](RC-D1-embed_embeddings_and_labelling_sheets.md) | S03 | Embeddings (proposal DINOv2-small, verified on the hub), candidate pairs, about 300 pairs to label on score-free sheets (CPU) | Soheil | **ready** |
| [RC-D1-label](RC-D1-label_rater_instructions.md) | S03 | Two raters label the pairs; kappa, every rule's sensitivity and precision, the joining rule chosen by the rule fixed in advance (CPU) | two raters; scoring Soheil | ready after RC-D1-embed |
| [RC-M1](RC-M1_model_smoke_test.md) | S04 | GPU smoke test: load pair, score probes, remove one layer | Soheil | done 2026-10-15 |
| [RC-TT0](RC-TT0_teacher_feasibility.md) | S05 | Our teacher: feasibility of one LoRA step of the 7B (fp16 on 2 x T4, QLoRA on 1 x T4), then rule 3 (setup and N) | Soheil | done 2026-10-19 (result file committed) |
| [RC-TT1](RC-TT1_teacher_training.md) | S05 | Our teacher: LoRA training on our training split (resumable), hand-off, validation | Soheil | done (2026-10-31: two sessions, 15.17 h of training; adapter `e0-teacher-adapter`) |
| [RC-E0a](RC-E0a_gate1_teacher_image_reliance.md) | S05 | Gate 1 (teacher image-reliance checks) and the E0 validation, with our teacher adapter | Soheil | done (2026-11-01: gate1_pass = 1; validation, 0.78 h) |
| [RC-E0b](RC-E0b_teacher_cache_and_E0_evaluation.md) | S05 | Teacher cache of the training pool (its first 100 answers are timed; stops and resumes between shards) | Soheil | done (2026-11-01: one session, 2.3 h projected; `e0-teacher-cache`, manifest d6ba0cb9...) |
| [RC-S0](RC-S0_student_feasibility.md) | S05b | Student checks: feasibility of Qwen2.5-VL-3B and the fallback Qwen3-VL-2B on one T4 | Soheil | done 2026-10-16 (both pass G1) |
| [RC-S0b](RC-S0b_image_size_measurement.md) | S05b | Image side: student and teacher at 448 / 560 / 672 on synthetic images, one process per step, LoRA step at micro-batch 1 / 2 / 4 with and without gradient checkpointing, stated adapter and processor settings | Soheil | done 2026-10-16 (run 2); side 672 decided 2026-10-17 |
| [RC-S1](RC-S1_round1_screen.md) | S05b | Round 1 screen, 10 candidates | all three | not used (D05 amendment) |
| [RC-S2](RC-S2_round2_recipe.md) | S05b | Round 2, top 5 rebuilt with the full recipe | all three | not used (D05 amendment) |
| [RC-S3](RC-S3_round3_e2_recipe.md) | S05b | Round 3, top 3 with the E2 recipe, 2 seeds | all three | not used (D05 amendment) |
| [RC-E1](RC-E1_student_answer_finetune.md) | S06 | Student on ground-truth answers, 3 seeds | Farzan (card); seeds 0 Soheil, 1 Farzan, 2 Amir | done (2026-11-06: 3 seeds; rule 3 passes; seed 0 adapter check and the operating-point rows open) |
| [RC-E2](RC-E2_student_offline_distillation.md) | S06 | Student with offline distillation, 3 seeds | Soheil (card); seeds 0 Soheil, 1 account 3 (Soheil), 2 Amir | in progress (2026-11-08: seed 0 done; seeds 1 and 2 on the fix commit, after the futility check; about 5.2 h per seed with the validation, measured on seed 0) |
| [RC-L1](RC-L1_training_length_check.md) | S06/S09 | Training-length check: E2 and E7 at B2 with 30,000 examples, seed 0 (pre-registration section 6) | Amir and Soheil (E2@30k Soheil, E7@30k Amir) | blocked (RC-E2, RC-E7 B2 seed 0, RC-B0, freeze; agent code first) |
| [RC-B0](RC-B0_e2_reference_footprint.md) | S06 | E2 reference footprint and byte split for the budgets (converts the frozen B1-B3 into GB) | Amir | done (2026-11-11; both readings 7,618,471,936 bytes; B1 / B2 / B3 = 6.786 / 5.954 / 5.121 GB) |
| [RC-Q0](RC-Q0_quantization_smoke_test.md) | S08 | Quantization toolchain smoke test: kernel classes, GPTQ and LLM.int8 on the student, versions | Soheil | done 2026-10-15 |
| [RC-E3](RC-E3_ptq.md) | S08 | E3: GPTQ w4, w8 and LLM.int8 w8a8 of E2, seed 0 (exploratory) | Amir (seed 0, 2026-11-11) | ready for seed 0 (2026-11-11; `w8` seeds 1 and 2 after the futility check) |
| [RC-E4](RC-E4_qakd.md) | S08 | E4: quantization-aware distillation (D08 option B), seed 0 (exploratory) | account 3 (after RC-E9; 2026-11-11) | ready for seed 0 (2026-11-11) |
| [RC-E9](RC-E9_teacher_ptq.md) | S08 | E9: the teacher at 4 bit (supplementary) | Soheil (account 3) | ready (2026-11-11) |
| [RC-E10](RC-E10_native_small_student.md) | S06/S11 | E10: native Qwen3-VL-2B (D05 fallback), E2 recipe (E1 if its tokenizer does not match the cache), seed 0, exploratory; matched memory against the nearest pruned 3B arm and at 4 bit against E8 (about 4 h, an estimate) | Soheil | step 1 done (2026-11-12: PASS, E2 recipe); training, validation and benchmark ready; the 4-bit E10 and its comparisons wait for agent code |
| [RC-CAL0](RC-CAL0_fp16_calibration_check_and_scan.md) | all | The fp16 calibration check of seed 0 (student 256, teacher 128; amendment of 2026-11-13) and the fp16 vision scan of every split (student and teacher encoders) | Soheil (account 1) | ready (2026-11-13) |
| [RC-SMOKE](RC-SMOKE_all_cards.md) | all | Every card still to run, its real stages end to end with tiny settings, one T4 x2 session (under 1.5 h, estimate); gated cards run only after it passed for them | Soheil (account 1) | ready (2026-11-13) |
| [RC-G2](RC-G2_gate2_pilot.md) | S09 | Gate 2 pilot at B2 (validation): E5 (3 criteria), E6, E7, and the 30-group check of E7's first-order estimate | Soheil (account 1) | ready (2026-11-11); four sessions (section 3, `--only`) |
| [RC-E5](RC-E5_generic_pruning_grid.md) | S09 | E5: magnitude, activation, Taylor x B1-B3, seed 0 (9 runs); the comparator at B2 also seeds 1, 2 | Amir (card); seeds 0 Amir / RC-G2, 1 account 3, 2 Amir | blocked (freeze, RC-E2, RC-B0, D07 section 1, RC-G2) |
| [RC-E6](RC-E6_output_similarity_grid.md) | S09 | E6: output-similarity layer pruning x B1-B3, seed 0 (3 runs); seeds 1, 2 at B2 if it is the comparator | Amir (card); seeds 0 Amir / RC-G2, 1 account 3, 2 Amir | blocked (as RC-E5) |
| [RC-E7](RC-E7_clinical_pruning_grid.md) | S09 | E7: clinical criterion x B2 x 3 seeds (main tier), B1 and B3 seed 0 (5 runs) | Amir (card); seeds 0 Amir / RC-G2, 1 account 3, 2 Amir | blocked (as RC-E5, weights frozen) |
| [RC-E8](RC-E8_clinical_pruning_plus_ptq4.md) | S09 | E8: E7 + 4-bit GPTQ x B1-B3, seed 0 (3 runs) | Amir (card); seed 0 | blocked (RC-E7, freeze; RC-Q0 met) |
| [RC-A1](RC-A1_unweighted_criterion.md) | S10 | A1: unweighted clinical criterion, B2, 3 seeds (secondary comparison E7 vs A1; re-weights E7's effects) | Amir (card); seeds 0 account 3, 1 account 3, 2 Amir | blocked (freeze, RC-E2, RC-B0, D07 section 1, RC-E7 at B2) |
| [RC-A2](RC-A2_rarity_only_weights.md) | S10 | A2: rarity-only weights, B2, seed 0 (exploratory) | Amir (card); seed 0 Soheil (proposal) | blocked (as RC-A1) |
| [RC-A3](RC-A3_random_removal.md) | S10 | A3: random removal, B2, seed 0 (exploratory) | Amir (card); seed 0 Soheil (proposal) | blocked (as RC-A1) |
| [RC-A4](RC-A4_calibration_size.md) | S10 | A4: 32 / 64 / 256 calibration images, B2, seed 0 (128 = E7) | Amir (card); seed 0 Soheil (proposal) | blocked (as RC-A1) |
| [RC-A5](RC-A5_delta_definition.md) | S10 | A5: KL effect, B2, seed 0 (log-prob drop = E7) | Amir (card); seed 0 Soheil (proposal) | blocked (as RC-A1; unit set depends on D07 section 1) |
| [RC-A6](RC-A6_unit_granularity.md) | S10 | A6: layers only / heads and channel groups, B2, seed 0 (exploratory) | Amir (card); seed 0 Soheil (proposal) | blocked (as RC-A1) |
| [RC-R1](RC-R1_reference_arms_test_split.md) | S11 | E0, E1, E2 on the test split (after the freeze); E0's validation first (2026-11-23) | Soheil | ready (smoke passed 2026-11-24) |
| [RC-EX1](RC-EX1_exploratory_analysis.md) | after Gate 2 | Exploratory analyses A and B (CPU); outcome completion and the E5R / E7U test evaluations (GPU) | any | done (2026-12-27) |
| [Phase B sessions](SESSIONS_2026-11-24_seed0_phase_b.md) | after Gate 2 | Seed 0 remaining cards in sessions of at most about 6 h: B1 / B3 of E5, E6, E7; E8; A1-A6; E4; E10's tests; E10Q; the phase-B smoke first | Soheil, Amir, account 3 | ready (the smoke first for E8, A1-A6, E4, E10Q) |
| [RC-FBR](RC-FBR_finding_balanced_recovery.md) | after Gate 2 | Finding-balanced recovery: diagnostic, E2 margin cache, smoke and timed trial, pilot (B2, seed 0, validation; amendment of 2026-11-22) | Soheil, account 3, Amir | ready (cells (i)-(iii)); (iv) after (iii) |
| [RC-C1](RC-C1_paired_comparisons.md) | S11 | Paired comparisons (H1-H4), tables, figures, verdicts; CPU only | Soheil | done (2026-12-27) |
| [RC-X1](RC-X1_external_test_endobench.md) | S11 | EndoBench part A: terms, format, overlap with our images (no GPU); part B written after it | Farzan | set aside (D02 amendment 7) |
| [RC-X2](RC-X2_external_test_other_centre.md) | S11 | External test from another centre, co-primary: **PolypGen** (CC BY 4.0 per Ali et al., Sci Data 2023, read 2026-11-08); the loader and the overlap check are written (`scripts/polypgen.py`); the download, `describe` and `overlap` steps, and the release-page terms | Amir | ready to download (the external-test evaluation split is still to be written by the agent) |
| [RC-T1](RC-T1_final_timing.md) | S11 | Final timing of every arm on the rented GPU (T5) | Soheil | ready (2026-12-27); the free dry run on Kaggle first |
| [RC-PH1](RC-PH1_post_hoc_polypgen.md) | after the results | The 12 post hoc models on PolypGen (amendment of 2026-12-27; exploratory) | Soheil | ready (part A); part B waits for RC-E3 seeds 1 and 2 |
| [Post hoc sessions](SESSIONS_2026-12-27_post_hoc.md) | after the results | E3 `w8` and `w4` at seeds 1 and 2 (account 3), RC-PH1, and the analyses A, B and C | account 3, Soheil | part A and C ready; the quantized seeds wait for Soheil's confirmation |

Statuses: `not written yet` -> `ready` -> `running` -> `done` (or `failed`, with the
reason in the card).
