# Pre-registration

**Status: FROZEN on 2026-11-08** by Soheil and Amir (section 9), at commit `18f1b47` (drafted
by the agent from 2026-10-12; last decisions on 2026-11-08, section 11 item 14). Nothing in it may be changed after the
freeze without approval from both authors (Soheil and Amir) and a dated entry in
`docs/decisions_log.md`.

Every compression run (E3-E9, A1-A6) starts only after the freeze: the stage scripts refuse
to run while `preregistration.frozen_on` in `configs/preregistration/finding_weights.yaml` is
open (`cli.require_frozen_preregistration`), and the test split is locked until then
(`evaluation/runner.py`).

How to read this draft:

- plain text = decided (the source is named);
- **[RC-D1]**, **[RC-S0]**, **[RC-B0]** = filled in by the stated rule from that run card's
  committed numbers, by the agent, before the team review;
- **[team]** = a decision for the team; the draft gives a proposal and the reason.

**Frozen on:** 2026-11-08 &nbsp;&nbsp; **Commit:** `18f1b47658eb188975dbbf3caa4b76e2e4d611fb` &nbsp;&nbsp; **Approved by:** Soheil and Amir (Amir's written approval received)

## 1. Domain, models and data

| Item | Value | Source |
|---|---|---|
| Domain | GI endoscopy | D02 |
| Teacher | Qwen2.5-VL-7B-Instruct, revision `cc594898`, with **our own** LoRA adapter, trained on our training split only at image side 672 (RC-TT1), merged. The published SimulaMet adapter (revision `79e77755`) was trained on the official train split, which holds almost every image of our test split: it is used only for the appendix item of section 6 | D01 amendment 2026-10-18 |
| Teacher training (rule 3) | recipe from the SimulaMet `args.json` where it applies (LoRA on the language model, vision tower frozen, lr 2e-5, cosine, 3 % warm-up, weight decay 0.1), 16 examples per update as micro-batch 1 x 16, fp16 with loss scaling. Setup: fp16 over 2 x T4 unless it runs out of memory or is more than 2x slower per example than QLoRA (NF4) on 1 x T4. N: the largest multiple of 1,000 training examples within 15 GPU hours from RC-TT0's warm step time, capped at one pass, drawn stratified by question type with seed 20261012. Quality: Gate 1 passes and validation macro balanced accuracy >= E1 seed 0 + 0.02, else one extension of +50 % of N, accepted and reported either way | D01 amendment, `configs/teacher_training.yaml` |
| Student | Qwen2.5-VL-3B-Instruct, revision `66285546d2b821cf421d4f5eb2576359d3770cd3` (pinned 2026-10-16 after RC-S0 passed); fallback Qwen3-VL-2B-Instruct; image side 672 for every model (decided 2026-10-17, RC-S0b) | D05 amendment |
| Tokenizer equality | `tokenizers_identical = 1` in `results/smoke/RC-M1.csv` | RC-M1 |
| Main data | Kvasir-VQA-x1, revision `61e41148`: all 6,449 images, with the questions of both official splits, re-split **by image** into train / validation / test = 70 / 15 / 15 % of the images, seed 20261012, stratified by finding answer value and Kvasir-SEG mask (`data/splits.py: assign_groups_stratified`). The official split is by question, so it is not used (data card `docs/data_cards/kvasir_vqa_x1.md`). After the split, the held-out filter of D02 amendment 6 removes from validation and test the images too similar to a training image (row Test sets) | D02 amendments 2026-10-18 and 6, RC-D1 run 4b |
| Near-duplicates | D02 amendment 3 (2026-10-19, before any model result): a pair of images is joined when the cosine of their embeddings reaches the rule chosen on human labels. Embeddings: DINOv2-small (`facebook/dinov2-small`, revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, licence apache-2.0 per the hub record; RC-D1-embed, 2026-10-19), two views (whole image; central 60 %), 224 x 224, L2-normalised. 298 candidate pairs (stratified, border zones oversampled, seed 20261012) are labelled by two raters on sheets without scores; each label file's SHA-256 is committed (`docs/runs/RC-D1-label_commitments.csv`) and the scoring refuses a changed file. Two raters, no third member (D02 amendment 4, 2026-10-22, before scoring; it records the deviations from blinding: rater 2 labelled pairs 1-10 after seeing rater 1's labels for them, rater 1 labelled pairs 1-10 and 291-298 after the files were exchanged). Cohen's kappa on pairs 11-290 (both blind; as scored) **0.428** (280 pairs, `labels:kappa`), reported only; no kappa threshold triggers anything. Amendment 4's primary truth (positive = `same_scene` for both raters; `unsure` is not `same_scene`) chose `full:0.93`; RC-D1 run 4 with it passed the automatic checks but failed the deciding check (same-scene pairs across splits on the final contact sheet: about 17, 4 and 13 of 24 in the three bands), so it is **not accepted** (D02 amendment 5, 2026-10-28). **Post hoc** (amendment 5, after that check): truth = `same_scene` for either rater; its rule by the same criterion (`labels:either_rater:rule:*`, `full:0.92` OR crop >= 0.80) starts a sweep fixed before any new sheet: `full:T` OR crop >= 0.80, T in {0.92, 0.90, 0.88, 0.86, 0.84}, each split built as `prepare` builds it, rules over the 10 % guard marked without a sheet; the rule used is the highest T within the guard whose three cross-split bands show no same-scene pair (judged by the team; counts per band per T recorded in `results/data/near_duplicate_sweep.csv`; no T was clean, so the sweep stopped and amendment 6 applies); if none is clean, stop. **Sweep result** (2026-10-28, D02 amendment 6): only `full:0.92` OR crop >= 0.80 stayed within the guard (largest group 447, 6.9 %), and its sheet was not clean (about 12, 3 and 1 of 24 same-scene pairs per band), so the sweep stopped. **Post hoc** (amendment 6, fixed before any new sheet): the groups of `full:0.92` OR crop >= 0.80, unchanged split, then the held-out filter (row Test sets). The paper reports the label-chosen rule, its failure, the sweep, the filter and its selection. Top-up (recorded 2026-10-19, before any label): if fewer than 30 labelled pairs lie within +-0.03 of the chosen threshold (chosen view), 100 more candidate pairs from that band (seed 20261013, labelled pairs left out) are labelled by both raters (no third member there either) and the rule is chosen again once on all labels by the same criterion. The rule, fixed in advance: of 450 rules (cosine 0.50-0.99 by 0.01; full, centre or larger view; alone or OR crop >= 0.65 / 0.80), the highest sensitivity with precision >= 0.5 on the labels and the largest group <= 10 % of the images; ties to the higher precision, the simpler rule, the lower threshold. Its sensitivity and precision with Wilson 95 % intervals, and weighted to all candidates: sensitivity 0.927 (0.806-0.975), precision 0.50 (0.39-0.61); weighted 0.980 and 0.421 (`labels:chosen:*`). Applied to all pairs; groups whole to one split. No validation or test image has a joined pair with a training image (checked: `val_test_confirmed_duplicates_of_train` = 0, RC-D1 run 4b). The deciding check is a contact sheet of the closest cross-split pairs (by cosine, crop and dHash). HyperKvasir has no patient IDs, so the splits are not patient-disjoint (a limitation) | D02 amendments, RC-D1-embed, RC-D1-label, RC-D1 run 4 (not accepted), the sweep and run 4b |
| Test sets (D02 amendments 6 and 7) | **Two co-primary tests** (D02 amendment 7, 2026-10-28, post hoc, before any model result): (1) the internal test after the held-out filter, reported as a **reduced-leakage** test, and (2) an **external test from another centre** (**PolypGen**, decided 2026-10-31 and 2026-11-08: CC BY 4.0 as stated in Ali et al., Sci Data 2023, research use allowed, citation and acknowledgement required; polyp masks; run card RC-X2; GastroVision not planned). The held-out filter removes from validation and from test every image whose nearest training image has a full-view cosine >= F, or a crop correlation >= 0.70, or lies within 4 dHash bits with a crop correlation >= 0.50; it never moves images between splits and never touches train; validation/test pairs are counted, not filtered. **F = 0.86**, the lowest F of the sweep that keeps >= 50 % of the test images (no F was clean; the residual same-examination pairs at F = 0.86 are about 4-6 of the 24 most similar by cosine, 0 by crop, 0 by dHash): the test keeps 512 of 968 images and 12,067 of 21,728 QA rows (`results/data/near_duplicate_filter_sweep.csv`). Limitation: same-examination pairs cannot be removed without patient or video ids. **Every model is scored on three tests**, and the conclusions (H1-H4) are reported for each: the filtered test, the unfiltered test (the filtered test with the removed test images added back, a second private test file, scored as `test_unfiltered`; comparisons in `results/comparisons_unfiltered/`), and the external test **[S11]**. The strict subset is no longer a separate analysis (2026-10-29): at F = 0.86 it is 100 % of the filtered test (its margin, 0.05 below 0.92, is above F). The split is RC-D1 run 4b's: `split_sha256` `54dfa70a9aa99ea86262447acfd16fe4d4e871272781a31f39c9f330f4f7d090`, `test_unfiltered_sha256` `adf50c68ee84f727329860ddbd17a6747d3b2e0e37e9e33dd4dcd6b36dc036cb` (pinned in `configs/data/kvasir_vqa_x1.yaml`). How the two co-primary tests combine in a verdict (decided 2026-11-08): **supported** only if supported on both (intersection-union, no alpha split), **partly supported** if on one; reported per test either way (section 6) | D02 amendments 6 and 7 |
| Unsure sensitivity analysis | for the chosen rule, `unsure` counted as not `same_scene` for the precision and as `same_scene` for the sensitivity (with two raters: positive when both say `same_scene` or `unsure`), and the rule this reading would choose: sensitivity 0.879 and precision 0.50 for the chosen rule, and the same threshold 0.93 (`labels:unsure_analysis:*`). Reported only; run 4 uses the primary rule | D02 amendments 3 (additions of 2026-10-19) and 4 |
| Strict-test sensitivity analysis | **dropped** (2026-10-29, D02 amendment 7 additions): at F = 0.86 the strict subset (most similar training image below 0.92 - 0.05 = 0.87 by cosine and 0.80 - 0.05 = 0.75 by crop) is 100 % of the filtered test, because the held-out filter already removes every test image at a cosine >= 0.86 or a crop >= 0.70; it would repeat the filtered-test results | D02 amendments 3 and 7 |
| Masks | Kvasir-SEG, linked to VQA images within 4 dHash bits; ambiguous links dropped (1,010 linked, 5 ambiguous dropped, 12 unmatched; `masks:*`) | D02, RC-D1 |
| Split hash | `54dfa70a9aa99ea86262447acfd16fe4d4e871272781a31f39c9f330f4f7d090` (RC-D1 run 4b, the filtered splits); the unfiltered test `adf50c68ee84f727329860ddbd17a6747d3b2e0e37e9e33dd4dcd6b36dc036cb`; pinned in `configs/data/kvasir_vqa_x1.yaml` and checked whenever the shared data are attached | RC-D1 run 4b, D02 amendments 6 and 7 |
| External test | **co-primary** (D02 amendment 7): **PolypGen** (Ali et al., Sci Data 2023; CC BY 4.0, research use allowed, citation and acknowledgement required; the paper's commercial-use wording is inconsistent, irrelevant for academic use; confirming the release page's terms is Amir's step at the download and does not block the freeze). Probes: polyp present / absent per image, the same template; size strata from its masks with **our** training q1-q3 (unchanged); the held-out filter of D02 amendment 6 against our training images with the same settings (F 0.86; `scripts/polypgen.py overlap`), removed images counted per centre; centre C4 (Oslo) reported apart, and the external test without C4 is a sensitivity analysis; the bootstrap clusters by **video sequence**, not by frame (a single frame is its own cluster). EndoBench (RC-X1) is no longer among the test sets | D02 amendment 7; section 11 item 14 |
| Training pool | one draw of `training.data_subset` training samples with seed 20261012 (`offline_kd.training_pool`), shared by E1, E2, E4 and every recovery (its first 2,500 examples); the teacher cache holds exactly this pool. Decided (iteration 36; confirmed 2026-11-08) | iteration 36 |

## 2. Findings

| Item | Rule | Value |
|---|---|---|
| Finding list C | every answer value of the source question "are there any abnormalities in the image" (label rule `abnormalities`, `configs/data/kvasir_vqa_x1.yaml`) with at least **20** positive training images and at least **10** positive images in each of validation and test. Instruments and landmarks are control questions, not findings (D02) | **Frozen 2026-10-31** (amendment, section 11): `polyp`, `ulcerative_colitis`, `oesophagitis`, images with the value train / validation / test 810 / 105 / 106, 691 / 85 / 98, 546 / 37 / 25 (`answer_count:abnormalities:<value>:<split>`, RC-D1 run 4b). Excluded, too few to test (a limitation): barretts 14 / 2 / 0, short-segment barretts 8 / 0 / 1, hemorrhoids 1 / 0 / 0 |
| Display names | the words put into the probe template; the finding's name in the source answers, lower case, with its own article where English needs one | **Frozen 2026-10-31** (wording fix the same day, section 11): "a polyp", "ulcerative colitis", "oesophagitis". Free-text answers are searched for the dataset's wording without the article (`domain.finding_names`: "polyp", "ulcerative colitis", "oesophagitis") |
| Prevalence | images with the value / training images (4,513) | **2026-10-31:** 17.9 %, 15.3 %, 12.1 % (computed from the committed counts, `data/summary.py`) |
| Prevalence groups | the draft cut points were common >= 10 %, rare < 2 % | **Frozen 2026-10-31:** all three findings are common; **no rare or medium group exists** in this dataset, so no cut point is set (`thresholds: null`). The rare-group analysis is dropped from the internal data (a limitation); the per-finding results stay. (The draft cut points would give the same groups.) |
| Mask findings | the findings Kvasir-SEG delineates (`image_reliance_check.mask_findings`) | **Frozen 2026-10-31:** `[polyp]` |
| Lesion-size strata | quartiles of the polyp mask area of training images with a linked mask (`lesion_area_threshold:q1..q3`); "small" = below q1 | **Frozen 2026-10-31:** q1 0.05676, q2 0.11336, q3 0.19932 (the committed values, full precision in `configs/domain/endoscopy.yaml`); the same cut points for the external test |
| Probe | "Is there {finding} in this image? Answer yes or no." (wording fix of 2026-10-31, before any model result; it was "Is there a {finding} ..."), one forward pass, log P(yes) against log P(no) | D02, S04, section 11 |

## 3. Finding weights (clinical criterion E7, E8, A2, A4-A6)

`w_c = min(1 / prevalence_c, cap) * tier_multiplier(tier_c)`, prevalence from the training
images. The table is `configs/preregistration/finding_weights.yaml`; the loader refuses an
incomplete or unfrozen table for a final run.

Decided 2026-11-08 (Soheil and Amir; section 11 item 14):

| Item | Value | Reason |
|---|---|---|
| Cap | 20 | every finding below 5 % prevalence gets the same rarity factor, so a finding with a handful of positives cannot dominate the score (none of the three reaches it) |
| Tiers | assigned **by rule from the finding names only**: **action** = 2.0, a treatment performed during the same examination (e.g. resection); **follow_up** = 1.5, changes treatment or follow-up but is not treated during the examination; **other** = 1.0 | a simple, explainable split fixed before any compression result |
| Normalisation | none | multiplying every weight by the same number does not change the removal order; reported weights are also shown rescaled to sum to the size of C |

Prevalence = training images with the value / 4,513 (`results/data/summary.csv`, RC-D1 run 4b):

| finding | prevalence | importance tier | cap | final weight |
|---|---|---|---|---|
| polyp | 0.179481 (810) | action (removed during the examination) | 20 | 5.5716 x 2.0 = **11.1432** |
| ulcerative_colitis | 0.153113 (691) | follow_up | 20 | 6.5311 x 1.5 = **9.7967** |
| oesophagitis | 0.120984 (546) | follow_up | 20 | 8.2656 x 1.5 = **12.3983** |

**A1 (uniform weights) and A2 (rarity only) are the pre-registered check of this choice**: if
the weights matter, E7 differs from them (E7 against A1 is the pre-specified secondary
comparison, section 5).

## 4. Budgets

| Item | Value | Source |
|---|---|---|
| Metric | peak GPU memory during inference (weights, activations, KV cache) | D07 |
| Tolerance | 3 % of the target, either side | D07 |
| Protocol | batch 1, free generation with `evaluation.max_new_tokens` (46 by the D04 rule, section 11), 3 warm-up and 5 timed passes, 32 validation images drawn with seed 0, the same for every arm | D07 |
| Reference | E2 seed 0, measured twice in fresh processes (RC-B0) | D07, RC-B0 |
| B1 / B2 / B3 | **remove 15 / 30 / 45 % of E2's decoder-layer bytes**: target = E2's measured peak minus that share of its `decoder_layers_bytes` (frozen 2026-11-08; RC-B0 only measures the two numbers, which turns the fractions into GB; `configs/budgets.yaml` `decoder_bytes_removed`) | D07 section 4; section 11 item 14 |
| Budget hardware | **Kaggle Tesla T4** (`budgets.measurement.hardware`, 2026-11-08): RC-B0 and every budget search | section 11 item 14 |
| Timing hardware (RC-T1) | the rented GPU type for the final timing numbers: **open, and it does not block the freeze** (timing is secondary; development numbers on the Kaggle T4 are labelled as such) | D07 |

## 5. Endpoints

**Primary** (at B2, 3 seeds, on each of the two co-primary tests of D02 amendment 7: the reduced-leakage internal test, i.e. the filtered test split at F = 0.86, and the external test from another centre; how the two combine: decided 2026-11-08, section 6 "Verdicts"):

1. **Small-finding recall:** recall of positive probes of the mask findings in the smallest
   lesion-area stratum, **at the model's operating point** (section 11 item 10: the probe-score
   threshold fixed on validation at specificity 0.95 for that finding, applied unchanged to
   every test; `op_small_finding_recall`).
2. **Lesion-mask effect:** flip rate with the lesion masked minus flip rate with an
   area-matched random region masked (mid-grey fill 128), on positive mask-finding probes.

**Comparator ("best of E5 and E6")** (section 11 item 12, amendment of 2026-11-08, Soheil and
Amir): chosen on **validation, seed 0, at B2**, among E5:magnitude, E5:activation, E5:taylor and
E6, by this ordering: (i) `op_small_finding_recall`; (ii) ties: the recall at the operating
point over all mask-positive polyps (86 on validation, `op_mask_positive_recall`); (iii) ties:
the mean, over the small-polyp probes, of the probe margin minus that arm's own
`op_threshold:polyp` (`op_small_margin_mean`); (iv) then the name (`seed_plan.rank_key`,
`scripts/choose_comparator.py`). Only the chosen arm runs seeds 1 and 2. The same arm is the
comparator for both endpoints. Reason: it is the strongest generic competitor on the primary
endpoint, chosen without the test split, so H3 cannot win against a weak comparator; (ii) and
(iii) exist because E1 and E2 both score 13 of 13 on the validation small-polyp recall, so (i)
alone can tie at the ceiling and leave the choice to the name. (Replaces "averaged over its 3
seeds".)

**Pre-specified secondary comparison** (section 11 item 13, 2026-11-08): **E7 against A1**
(uniform finding weights) at B2, on 3 seeds each, on the two primary endpoints (difference with
its image-bootstrap interval and unadjusted p) and McNemar per finding (`E7_vs_A1`). It asks
whether the clinical weights matter beyond probe effects alone. It is **not part of any
confirmatory verdict** and not in the Holm family of the primary endpoints. A1 re-weights E7's
per-finding effects of the same seed (no scoring of its own), and its seeds 1 and 2 run under
the same futility rule as the main tier.

**Headline accuracy for H1 and H4** (decided 2026-11-08): the overall probe accuracy is dominated by absent
findings (most images lack most findings), so a model that drifts towards "no" keeps a high
accuracy while losing recall, which would make H1 easy to support. H1 and H4 use the
**macro balanced accuracy** (per finding, the mean of sensitivity and specificity, averaged over
findings), **at the operating point** since 2026-11-06 (`op_macro_balanced_accuracy`, section
11 item 10); the plain yes/no macro balanced accuracy and the overall accuracy are still
reported, as secondary. (Rule 3's quality check of the teacher keeps the plain macro balanced
accuracy it was pre-registered with, and was read with it.)

**At the operating point** (section 11 item 10): per-finding sensitivity and specificity, the
small-finding recall and its strata, the headline accuracy, the flip analysis and the McNemar
answers. The AUROC is reported next to them.

**Secondary:** the plain yes/no metrics (the answer the model gives, "yes" when log P(yes) >
log P(no)): per-finding sensitivity and specificity, and next to them the per-finding
AUROC from the probe scores (image-bootstrap 95 % interval) and the per-finding "yes" rate
(added 2026-11-02, section 11 item 9), macro-F1, overall accuracy,
blank-image accuracy drop and other-image tests, ECE (15 equal-width bins), Brier score, AURC, hallucination /
omission / negation rates on 1,000 free-text answers, exact match and token F1, efficiency
(parameters, file size, peak memory, cold and warm latency, throughput, energy where measurable,
kernel check). The rare-finding recall by prevalence group is dropped (2026-10-31): the dataset
has no rare group (section 2). The flip analysis of section 11 is a secondary analysis too.

**Secondary analyses added 2026-11-08** (section 11 item 14; not in any confirmatory verdict):
(a) the recall at the operating point over **all mask-positive polyps**
(`op_mask_positive_recall`, 86 on validation), next to the small-polyp recall; (b) the
**headline accuracy without ulcerative colitis** (`op_macro_balanced_accuracy_without:
ulcerative_colitis`), because its scores barely separate the classes (E2 seed 0: operating-
point sensitivity 0.27, AUROC 0.80); (c) **E0 against E2**: the small-finding recall E2 minus
E0 (`E2_vs_E0`, paired image bootstrap) and the flips of E2 against E0: what distillation itself
forgets, which every compressed arm inherits.

## 6. Analysis plan

- **Bootstrap:** paired percentile bootstrap with 10,000 resamples (D06) that resamples
  **images**: all probes of one image are drawn together (`statistics.resample_indices` with
  `clusters`; iteration 35). Random seed of the bootstrap: 0. 95 % intervals.
- **Seeds** (section 11 item 12, amendment of 2026-11-08; replaces item 11): the **main-claim
  tier** has 3 seeds (0, 1, 2): E2, E7 at B2 and the comparator at B2. **Every other arm has
  seed 0 only** and is reported as exploratory / descriptive: the other E5 / E6 arms, every E3
  variant (`w8`, `w4`, `w8a8`), E4, E8, E9, every arm at B1 and B3, the ablations A1-A6 and the
  training-length check. E1 keeps the 3 seeds it ran before the amendment. A1 at B2 has 3
  seeds for the pre-specified secondary comparison E7 against A1 (item 13). **No arm has 2
  seeds** (the majority answer is "right in more than half of the seeds", so with 2 a 1-1
  split counts as wrong; `seed_plan.check_seed_count`). For a 3-seed arm the per-image outcomes
  are averaged over its seeds, then images are bootstrapped (`evaluation/compare_stage.py`);
  seed means and SDs are reported next to them. A single-seed arm is read against a yardstick:
  the spread of E7 at B2 over its 3 seeds; a single-seed difference smaller than that spread is
  reported as within run-to-run noise. **Futility-only stopping rule:** after seed 0, seeds 1
  and 2 of the main tier run unless E7 at B2 ranks **below** the comparator by the ordering of
  section 5 (validation, seed 0); then the study stops there and reports seed 0 as exploratory,
  with no confirmatory claim. Otherwise seeds 1 and 2 run, seed 0 stays in the final analysis
  and the test is unchanged.
- **Tests:** McNemar per finding (exact binomial below 25 discordant pairs, otherwise
  chi-square with continuity correction), Holm correction across findings; the two primary
  endpoints are Holm-corrected together.
- **Verdicts** (`evaluation/verdicts.py`, written to `docs/results/VERDICTS.md`):
  H1 supported if every arm's CI of (relative drop in small-finding recall minus relative drop
  in the headline accuracy, both at the operating point) is above 0, not supported if any is
  below 0, over the 3-seed arms of the main tier (E7 and the comparator at B2; confirmatory);
  the same rows of every seed-0 arm (`<arm>_vs_E2_seed0`, against E2 seed 0) are exploratory
  and not part of the verdict. H2 supported if the CI
  of (best pruning arm minus E3 `w8`) small-finding recall is below 0, not supported if above 0;
  **H2 is confirmatory** (decided 2026-11-08): E3 `w8` joins the 3-seed tier (seeds 0, 1, 2;
  each E2 seed quantized deterministically; about 5.4 GPU h more), compared with the best
  pruning arm at the budget nearest E3 `w8`'s measured peak (after RC-B0). If that budget is
  not B2, that arm needs seeds 1 and 2 too: the comparison step **flags it**
  (`choices.json` `h2.flag`), and until they exist H2 is exploratory
  (`best_pruning_vs_E3:w8_seed0`). E3 `w4` stays seed 0.
  H3 supported if both primary differences are above 0 with Holm-adjusted p < 0.05, not
  supported if either CI lies at or below 0; after a futility stop H3 is exploratory
  (`E7_vs_best_seed0`). **H4 is exploratory** (amendment of 2026-11-08): the Kendall taus
  between the accuracy ranking and each clinical ranking (both at the operating point), over
  seed 0 of every compressed arm at B2 and without a budget, are reported with their
  image-bootstrap CIs and no confirmatory claim. Otherwise inconclusive. The small-finding
  recall of H2 and H3 is at the operating point too.
  The verdicts are reported for each of the three tests (D02 amendment 7, with the strict
  subset dropped on 2026-10-29): the filtered test, the external test and the unfiltered
  test. **How the two co-primary tests combine** (decided 2026-11-08): a hypothesis is
  **supported** only if it is supported on both the internal filtered test and the external
  test (intersection-union: each test at the full alpha, no alpha split); **partly supported**
  if supported on one; reported per test either way (`verdicts.combine_tests`). The unfiltered
  test is a sensitivity analysis and does not enter the combination.
- **Comparison step** (`scripts/09_compare_arms.py`, `evaluation/compare_stage.py`): one
  sequence of image-level resamples (seed 0) is shared by every arm and every comparison. A
  main-tier arm is compared on its 3 seeds; with a seed missing it is read at seed 0 and
  reported as exploratory; an arm with 2 seeds is refused; every other arm is read at seed 0.
  - H1 for every arm of E3-E8 (each variant and budget): the relative drop against E2 of the
    small-finding recall minus that of the headline accuracy, at the operating point. The 3-seed
    arms of the main tier against the 3-seed E2 (confirmatory); every seed-0 arm against E2
    seed 0, reported apart (`_seed0`, exploratory). (The same with the rare-group
    recall is not computed: no rare group, 2026-10-31.)
  - H2 (decided 2026-11-08): E3 `w8` is compared at the budget whose target is nearest to its
    measured peak memory, against the generic pruning arm (E5 criteria, E6) that comes first at
    that budget by the comparator's ordering (section 5; validation, seed 0); both on 3 seeds
    (above).
  - H4 (exploratory): seed 0 of the compressed students E3-E8 at B2 and without a budget,
    ranked by the headline accuracy and by
    small-finding recall and ECE (negated, so higher is better in both); the rare-group ranking
    is dropped with the rare group (2026-10-31).
  - McNemar per finding (decided 2026-11-08): on each probe's majority answer over the 3 seeds
    (right in at least 2) at the operating point, for the 3-seed arms (E7 against the
    comparator, H2, E7 against A1); for a seed-0 arm the answer of seed 0. Never on 2 seeds.
- **Answer parsing:** probes are scored, never parsed, so they cannot be unparseable. Free-text
  answers count as "yes"/"no" only if they start with that word after leading punctuation
  (`clinical.parse_yes_no`); anything else is an error.
- **Exclusions:** a quantized run that fails the low-precision kernel check is not reported as
  quantized; a budget-matched run outside the 3 % tolerance is reported, marked, and the primary
  comparison is repeated without such runs as a sensitivity analysis; a run that crashes is
  rerun once with the same seed and otherwise reported as failed.
- **Appendix item: the published adapter** (secondary, pre-registered 2026-10-18). The
  published SimulaMet adapter (`configs/models/qwen2_5_vl_7b_teacher_simulamet.yaml`) is
  evaluated on our test split with the same suites as E0. It is labelled "has seen these images
  in training", because it was trained on the official train split, which holds almost every
  image of our test split. It is reported next to our teacher (E0), with the official split's
  overlap counts from the data card. It has no other use in the study.
- **Teacher quality rule** (rule 3, D01 amendment). Our teacher must pass Gate 1 and, once E1
  seed 0 exists, reach a validation macro balanced accuracy of at least E1 seed 0's + 0.02. If
  either fails, it is trained once more for +50 % of N (the next examples of the same order,
  from the trained adapter), re-checked, and accepted and reported either way. After that one
  extension, a failed Gate 1 stops the study as before (`docs/FINAL_GOAL.md`).
- **Gate 2** (reading only): E7 against the comparator at B2 on the validation split, seed 0
  (RC-G2), after the freeze. It decides which article shape is drafted first; it changes no
  setting.
- **Training-length check** (secondary, **not confirmatory**; added 2026-10-16, decision 3 of
  Soheil). E2 and E7 are run once more with **30,000** training examples, at one budget (**B2**)
  and seed 0, next to the main 10,000-example runs:
  - *Data:* the first 30,000 of the same seeded pool (`offline_kd.training_pool`, seed
    20261012). Every pool is a prefix of one shuffle, so the 30,000 contain the 10,000 of the
    main runs (`tests/test_training_config.py`): only the amount of data changes, together with
    what follows from it, the number of steps (`ceil(30,000 / 16)` = 1,875) and the order in
    which the examples are visited. Everything else is the D06 recipe.
  - *How E7 depends on E2, and what changes:* every pruning arm starts from the E2 student of
    its seed (adapter merged) for the scoring (stage 04), the removal and the recovery
    (stage 05) and the evaluation (the pruned model is rebuilt from it); the recovery runs on
    the first 25 % of the pool for 25 % of the E2 steps. For the check, E7 starts from the
    30,000-example E2 (E2@30k) and recovers for 25 % of the E2@30k steps on the first 25 % of
    its pool (7,500 examples, which lie inside the main 10,000), with the same rounding as the
    main recovery. Its B2 target is the same absolute footprint as in the main runs (a fraction
    of the main E2 reference, RC-B0; the merged 30k student has the same architecture).
  - *Reported (appendix), whatever it shows:* at 10,000 (the main seed-0 runs) and at 30,000,
    the two primary endpoints of E2 and of E7 at B2, the paired difference E7 - E2 with the
    image-level paired bootstrap 95 % interval (10,000 resamples, seed 0; seed 0 against seed 0
    at both sizes), and whether the order of E2 and E7 on each primary endpoint is the same at
    both sizes. It is not part of H1-H4, cannot change the main analysis, the comparator or a
    verdict, and no setting is changed because of it.

## 7. Compression settings (decided, frozen with this document)

| Area | Settings | Source |
|---|---|---|
| Training (E1, E2, E4) | LoRA rank 16, alpha 32, dropout 0.05 on all decoder projections; AdamW 1e-4, linear decay, 20 warm-up steps, 16 examples per update as micro-batch 1 x 16 accumulation steps without gradient checkpointing (D06 amendment, 2026-10-17), KD weight 0.5, temperature 2; one pass over the pool: 10,000 examples, 625 steps (decided 2026-10-16); the training-length check adds E2 and E7 at 30,000 examples (section 6) | D06 |
| Recovery (E5-E7, A1-A6) | the same adapter, optimiser and loss; **157 updates on the first 2,500 examples of the fixed pool** (25 % of the E2 examples, `ceil(2,500 / 16)` as the training steps; decided 2026-11-08); identical for every pruning arm (fingerprint logged): **the identical recovery is the fairness rule**, so the arms differ only in what they remove | D06; section 11 item 14 |
| Pruning | units: decoder layers, KV groups, MLP channel groups of 128; score per parameter; first 2 and last 1 layers protected; 128 calibration images; one-shot removal; 1 negative per positive; signed effects; probe batch 4; how a unit is switched off while scored: **exact** for decoder layers and KV groups (switched off and scored again), **first-order** for MLP channel groups (the gate derivative; basis: Molchanov et al., CVPR 2019, a correlation above 93 % between the Taylor estimate and the true importance), decided 2026-11-08; RC-G2's check on 30 channel groups is a **report**: below a rank correlation of 0.7 the agent stops and asks the team; channel groups are never scored exactly as a fallback (about 236 h per seed) | D07 |
| Quantization | E3 `w4`, `w8`: GPTQ, groups of 128, 128 calibration images, decoder linear layers only; `w8a8`: LLM.int8; E8, E9: the `w4` recipe; kernel class and versions from RC-Q0 | D08 |
| E4 | 4-bit learned step sizes (groups of 128), LoRA through the rounding, GRACE's confidence-gated decoupled distillation on the cached top-20 (alpha 1, beta 4, T 2) | D08 |
| Ablations (B2, seed 0 only, exploratory; amendment of 2026-11-08; A1 also seeds 1 and 2 for the secondary comparison, item 13) | A1 weights 1; A2 rarity only; A3 random order over E7's units, ranked **without** the per-parameter division (decided 2026-11-08; with it, whole layers would go first: an estimate from the student's unit sizes gives about 98 % of the removed parameters at a 30 % cut, so A3 would be random layer removal; without it about half); A4 32 / 64 / 128 / 256 nested calibration images; A5 KL effect (scored exactly; if D07 section 1 uses the first-order estimate for some units, both A5 variants run on the exactly scored unit types only); A6 layers only / KV and channel groups only | S10, iteration 42 |
| Reuse of E7 | decided 2026-11-08: `A4:n128` and `A5:logprob_drop` have exactly E7's settings (a test checks it), so E7's B2 runs are reported for them, and the methods say so (fewer runs). **A1 and A2 re-weight E7's per-finding effects** of the same seed (D07; implemented 2026-11-08, `pruning/stage.py`): the importance is linear in the weights, so no scoring of their own | iteration 42; item 13 |

## 8. Deviations from the methods we follow (declared in advance)

- E6 scores layers once and removes them in one shot like every other arm; the method it
  follows removes layers iteratively (D07).
- E4 is a reduced GRACE: no relational alignment of visual tokens, no adaptive loss weight, no
  full fine-tuning; the gate and the decoupled terms use the cached top-20 (D08).
- `w8a8` is LLM.int8 (dynamic, 16-bit outliers), not a calibrated static W8A8 (D08).

## 9. Freeze procedure

1. The agent fills every **[RC-D1]**, **[RC-S0]** and **[RC-B0]** item from the committed
   numbers by the rules above.
2. The team decides every **[team]** item (the tiers from the finding names only): all decided
   on 2026-11-08 (section 11 item 14).
3. **Soheil and Amir approve** (the authors; Farzan left the project on 2026-11-08 and is not an
   author); the agent writes the date, the commit hash and the approvers above and into
   `configs/preregistration/finding_weights.yaml` (`frozen_on`, `frozen_by`, `commit`), and
   logs the freeze in `docs/decisions_log.md`.
4. **Done on 2026-11-08** at commit `18f1b47`, approved by Soheil and Amir (Amir's written
   approval received). Accepted at the freeze, the three items the agent had decided: the C4
   sensitivity analysis (section 11 item 14.10), the estimate of about 239-246 GPU h
   (`docs/schedule.md`), and Soheil starting account 3's sessions (`docs/team.md`).

## 10. Deviations after the freeze

The document was frozen on 2026-11-08 at commit `18f1b47`. From now on **every change needs a
dated amendment here** (date, what changes, why, approved by both authors) and an entry in
`docs/decisions_log.md`; the freeze record itself is the only edit made at the freeze.

**Amendment of 2026-11-13 (Soheil and Amir; before any compression result).** Calibration images whose fp16 forward through the model gives any non-finite value are replaced by the next eligible image in the same seeded order, keeping the nested subsets (A4) and the finding stratification. The rule is applied once per seed, before any criterion or quantization, identically for every arm that uses the calibration set (pruning criteria, GPTQ, E4, E8, E11/E12). The replaced ids are listed in a committed file. *Why:* RC-E3 seed 0 stopped on a NaN Hessian; 2 of its 128 calibration images give a non-finite vision tower output in fp16 (the frozen Qwen2.5-VL vision encoder overflows on them; their pixel values are finite; `scripts/check_gptq_inputs.py`, Amir, commit 9113632). The saved validation outcomes of E2 seed 0 and E1 seed 2 have no NaN margin (681 each). No other setting changes; the vision tower stays fp16. *How:* `scripts/check_calibration.py` checks each candidate with the fp16 forward of the model being calibrated (E2 of the seed for the student arms, the teacher for E9) and writes `results/calibration/seed<k>_replaced.csv`; every stage that draws calibration images reads the cleaned set (`data/calibration.py`) and refuses to run without it. E4 trains on the teacher cache and draws no calibration set, so the rule does not change it.

**Amendment of 2026-11-13, second (Soheil and Amir; before any test evaluation and before the
RC-CAL0 scan results).** Any test image (the filtered or the unfiltered internal test, and later
PolypGen) whose fp16 vision tower output is non-finite for the student **or** the teacher is
dropped from that test for **every** arm before any test evaluation; the list is committed and its
count is reported next to the test sizes. *Why:* the fp16 vision encoder overflows on some images
(the amendment above); a non-finite probe has no defined answer. No student arm changes the vision
tower, so the student list holds for every student arm, and the union with the teacher's keeps one
test set for all arms. Dropping is decided before any result, from the encoders alone (no model
output of any arm is read). Scoring such an answer as wrong would treat the students and the
teacher differently (different encoders); running the encoder in fp32 for those images would change
the numerics the study measures. *How:* `scripts/scan_vision_finite.py` (RC-CAL0) finds the images;
the agent commits the list; the test evaluation leaves those images out (code before RC-R1).

**Clarification of 2026-11-13 (Soheil and Amir; before any compression result).** A5
`logprob_drop` runs on layers and KV groups only (exactly scored), as section 7 and D07 already
state for both A5 variants, as **its own B2 run on seed 0**. The reuse of E7 for A5
`logprob_drop` (freeze item 12, section 7 row "Reuse of E7") assumed identical settings, which is
false: E7 also scores and removes first-order channel groups. That reuse is withdrawn for A5 only;
`A4:n128` stays E7. A5 `logprob_drop` takes E7's exact scores of the layers and KV groups of the
same seed (an exact score does not depend on which other units are scored), so it needs no
scoring of its own; its removal, recovery and evaluation are its own (about 3 GPU h plus a budget
search, an estimate).

**Clarification of 2026-11-14 (Soheil and Amir; before any E10 or E10Q comparison).** E10's two
comparisons (section 11 item 14.3): "the pruned 3B arm nearest its footprint" is the arm among E5
(any criterion), E6 and E7, at any budget, seed 0, whose measured peak memory is nearest to E10's
(the ablations A1-A6 do not count). "At 4 bit against E8" compares E10Q (E10 quantized with the E3
`w4` recipe) with E8 at the budget whose measured peak memory is nearest to E10Q's. Both are
descriptive (differences with intervals on the test split, seed 0, no p-value) and outside H1-H4.
*Why:* item 14.3 named neither the arm set nor E8's budget. *How:* `nearest_by_memory` in the
comparison step (`E10_vs_matched_pruned_seed0`, `E10Q_vs_E8_seed0`); the chosen arms and their
peak memories go to `results/comparisons/choices.json`.

**Clarification of 2026-11-15 (research lead; agreed by Soheil and Amir; no setting changes;
before any pruned model).** "First 2 and last 1 layers protected" (section 7, D07 section 2) means
that decoder layers 0, 1 and the last are never removed **as whole layers**, for every arm. The
units inside them (KV groups, MLP channel groups) stay removable like any other unit, as the code
(`removal_order`, `validate_removal_set`), `configs/pruning.yaml` ("whole decoder layers that are
never removed (same rule for every arm)") and D07 ("never removed, for every arm") already do.
*Why:* this is what the configuration and D07 said before any scores existed; it treats every arm
the same; changing it after seeing that a unit of the last layer leads E7's removal order would be
a choice made on the results. *Reporting:* every pruning run records how many of its removed units
lie inside the protected layers (`removed_units_in_protected_layers`), and the paper's methods
text states that protection is of whole layers.

**Amendment of 2026-11-16 (research lead; agreed by Soheil and Amir; post hoc, disclosed;
supersedes the clarification of 2026-11-15).** "First 2 and last 1 layers protected" (section 7,
D07 section 2) now means that **no unit inside decoder layers 0, 1 and 35 is ever removed**: not the
whole layer, not a KV group, not an MLP channel group, for every arm: E5 (all criteria), E6, E7,
E8 and A1-A6. *What prompted it:* RC-G2 session 1 (E5 at B2, seed 0) under the clarification of
2026-11-15: magnitude put 171 of its 220 removed units inside layers 0, 1 and 35 (59.9 % of those
layers' 231.2 M parameters), activation 172 of its 281 (61.9 %); validation op macro balanced
accuracy fell to 0.598 and 0.572 (E2 0.836) and small-finding recall to 0. Per-parameter scores of
the first and last layers are on another scale than the rest, so a global ranking empties them,
which defeats the purpose of protecting them; for channel pruning the usual practice is to leave
the first and last layers out entirely (LLM-Pruner, Ma et al., NeurIPS 2023). It came after the
baselines' validation results but before any E7 pruned model and before any pruned model's test
result. *Why it is not a choice made on our method's results:* it applies identically to every
arm; it changes no score, weight, budget or recovery setting; it makes the comparison arms
stronger, which works against H1, not for it. *Reporting:* session 1's results stay committed,
moved unchanged to `results/superseded/inner_units_removable/` and marked superseded ("units of
protected layers removable, exploratory, outside H1-H4"); the paper reports them in an appendix
as what happens without full protection. *How:* `removal_order` leaves out every unit of a
protected layer, `validate_removal_set` refuses a removal set that touches one, stage 05 stops on
such a set, the protected layers are found from every unit type (an arm without whole-layer units,
A6 `heads_channels`, protected nothing before), and every pruning run writes the share of its
removed parameters per decoder layer (`removal_by_layer.csv`). E7's committed scores stay: the
units of protected layers are left out of the order, the rest keeps its order (per-parameter
normalisation is per unit).

**Amendment of 2026-11-17 (research lead; agreed by Soheil and Amir; post hoc, disclosed;
keeps the protection rule of 2026-11-16).** The pruning
design is locked as follows. Full reasons and sources: `docs/decisions/pruning_design_2026-11-17.md`.

1. *Protection, every arm.* No unit in decoder layers 0, 1 and 35 is ever removed: not the
   layer, not a KV group, not an MLP channel group. This keeps the amendment of 2026-11-16 and
   supersedes the clarification of 2026-11-15.
2. *E5 redesigned (magnitude, activation, Taylor).* Units: MLP channel groups of 128 only (no KV
   groups, no whole layers). Allocation: the same number k of groups is removed from every
   unprotected layer (2-34), the same-ratio scheme of LLM-Pruner. Within a layer the k
   lowest-scoring groups go. The scores are the committed ones for magnitude and activation;
   Taylor is scored in session 2. Budget: a search over k (0-85) keeps the smallest k whose
   measured footprint is at or below target x 1.03 (the band of +-3 % and the selection rule of
   2026-11-16, unchanged). One step of k removes 33 groups, about 52 MB.
3. *New arm E5R ("Random"; exploratory; B2, seed 0).* E5's design with seeded random scores (the
   existing `random` criterion, as A3), the same k search and the same recovery.
4. *New arm E7U ("E7-U"; exploratory; B2, seed 0).* E7's committed scores (session 3) with E5's
   design: the same units, the same k per layer, the lowest E7 importance per parameter within
   each layer first. It separates E7's criterion from E7's allocation.
5. *Unchanged.* E7 (global ranking over layers, KV groups and channel groups, now fully
   protected), E6, A1-A6 (global), the recovery, the budgets, the comparator rule. The comparator
   pool stays E5 magnitude, E5 activation, E5 Taylor and E6; E5R and E7U are not candidates.
6. *Session 1 stays committed, relabelled.* Its results in
   `results/superseded/inner_units_removable/` are "the original pre-registered E5 (global
   per-parameter ranking, inner units of protected layers removable); appendix; outside H1-H4".
7. *Session 2* (stopped at commit `d9039dc`) produced nothing to keep.

*Disclosure.* The change was made after E5 session 1's validation results (op macro balanced
accuracy 0.598 and 0.572 against E2's 0.836; small-finding recall 0), before any pruned E7 model
and before any test result. It applies to every generic arm alike and makes the comparison arms
stronger, which works against H1, not for it. E5R and E7U are additions fixed before any of their
results.

*Why.* A global per-parameter ranking compares scores across layers that are on different scales;
session 1 showed it emptying the first and last layers, and the literature reports the same
failure for global magnitude ranking (Molchanov et al., ICLR 2017; FLAP, An et al., AAAI 2024;
ECoFLaP, Sung et al., ICLR 2024). LLM-Pruner (Ma et al., NeurIPS 2023), the method E5's channel
criteria follow, removes the same ratio from every layer and protects the first and last layers.
Without protection, Taylor pruning collapses (Kim et al. 2024). E5R gives the random baseline that
Blalock et al. (MLSys 2020) ask for, on the same units and allocation. E7U shows how much of any
E7 effect comes from the clinical scores and how much from E7's global allocation.

*Offline estimate (not a result).* `scripts/replay_removal.py` runs stage 05's search on the
committed scores with an estimated footprint (E2's measured peak minus 2 bytes per removed
parameter; within 0.5 % of session 1's measured drops). E5 magnitude, E5 activation, E5R and E7U
reach B1, B2 and B3 at k = 13, 29 and 46 of 86 groups per layer (15.1 %, 33.7 % and 53.5 % of
each unprotected layer's MLP width). E7 reaches all three with no protected unit. Because the
search keeps the smallest k in the band, k lands at the band's upper edge (about +2 to +3 % above
the target); k = 33 would be the first at or below the target itself. The measured search can
differ by a step. `results/replay/removal_replay.md` has the per-layer table.

*How.* `pruning.removal.allocation` (`global` | `uniform_mlp`; `configs/pruning.yaml`), set to
`uniform_mlp` in `configs/experiments/E5.yaml`, `E5R.yaml` and `E7U.yaml`;
`budgets.search_uniform_budget` (the k search, reusing the measurer and the 1 % level check);
`recovery.search_budget` (both allocations, used by stage 05 and by the replay); `pruning.scores_from:
E7` for E7U (stage 04 only checks and reuses E7's file and never writes it); RC-G2 parts `E5R`
and `E7U` (session 5); every pruning run writes `removal_by_layer.csv` (36 rows), the units removed
by type and, for `uniform_mlp`, `uniform_k`. A recovery resume state saved for another removal set
is refused. E7's 30-group check also fits the exact effect on the first-order estimate (slope and
intercept with 95 % intervals) and re-runs E7's B2 selection with the 30 exact effects in place,
reporting how many of the 30 switch and whether a KV-group or layer decision changes.

**Amendment of 2026-11-20 (research lead): exploratory additions
after the futility stop, fixed before any test-split result of a pruned arm.** Written and
committed while the seed-0 B2 test evaluations (RC-E5, RC-E6, RC-E7) were running and before any
of their results was committed or opened. All three additions are **exploratory**: outside H1-H4,
no verdicts, no multiplicity correction, reported as such. No pre-registered metric, the
comparator choice (E5 magnitude) or the futility outcome changes. Full specification:
`docs/decisions/exploratory_additions_2026-11-20.md`.

*Why.* The futility stop removed the confirmatory claims. Gate 2 (`docs/results/GATE2.md`) showed
two things worth measuring on every arm: the plain answers of E5 magnitude, E5 activation and E6
say "no" to every mask-positive polyp probe, so their plain macro balanced accuracy is 0.500 while
E7's is 0.688; and E7 has the lowest calibration error (ECE 0.081, against 0.25-0.33). The
operating-point metrics re-tune a threshold per arm on validation, which hides both. (The *plain
answer* is the one-forward-pass yes/no decision, "yes" when log p(yes) >= log p(no), i.e. the
margin threshold 0; not a free-text generation.)

- **A. Silent collapse and re-calibration cost** (CPU, from saved outcomes). For every arm with
  saved validation and test outcomes (E2, E1, E10, E10Q, E3 `w4` / `w8` / `w8a8`, the AWQ arm, E4,
  E8, E9, E5 magnitude / activation / Taylor, E5R, E6, E7, E7U, the A-series, every budget; on what
  exists, rerun as arms arrive), on each test (filtered, unfiltered, external), per finding and
  macro: plain-answer yes rate, sensitivity, specificity and balanced accuracy; the
  operating-point ones; their gap; ECE. *Re-calibration curve:* the operating threshold refitted by
  the same rule (specificity 0.95 per finding) on n labelled validation images, n = 8, 16, 32, 64,
  128 and all, drawn stratified by finding presence, 1,000 draws per n (seed 0), each threshold
  applied to the test split; median and 2.5-97.5 % range of sensitivity, specificity and balanced
  accuracy per n; the smallest n whose median balanced accuracy is within 0.02 of the
  full-validation threshold's; n = 0 is the plain answer. *Lesion-mask audit at the operating
  threshold:* the flip-rate difference of primary endpoint 2 scored on operating-point decisions,
  next to the pre-registered plain-answer version, which stays as it is; the new one is labelled
  exploratory and states the yes-rate confound (an arm that always says "no" cannot flip).
- **B. What each method forgets** (CPU, from saved outcomes). Flips per arm against E2 seed 0, at
  the operating point and on plain answers: test images from correct to wrong (forgotten) and from
  wrong to correct (gained), by finding, size stratum (small / other polyps) and mask presence; the
  Jaccard overlap of the forgotten sets for every pair of arms and between families (pruning,
  quantization, distillation, native small model); "compression-identified exemplars" (after
  Hooker et al.; Holste et al., MICCAI 2023): the images forgotten by at least half of the
  compressed arms at B2 or the nearest budget, counted by finding, small-polyp share and mask area
  against all test images; an image-bootstrap 95 % interval (10,000 resamples, seed 0) for every
  count and rate.
- **C. AWQ as a second 4-bit post-training quantization arm** (GPU). E3 `awq_w4`, seed 0: AWQ (Lin
  et al., MLSys 2024) on E2, 4-bit weights, groups of 128, the same 128 calibration images as GPTQ,
  decoder linear layers only, everything else as E3 `w4`; then the same validation, tests and
  benchmark. Before the real run: a smoke and a full-size scale check of the quantization step (the
  first 4 layers, as RC-SCALE's `gptq` check).

*How.* A and B: `scripts/exploratory_analysis.py` (CPU, outcome hand-offs attached), writing
`results/exploratory/` (CSV and a summary markdown). The operating-threshold lesion-mask audit
needs the audit's per-probe margins, which the evaluation did not save before this amendment:
from now on it saves them, and for runs already evaluated a mask-audit-only rerun writes them (it
reproduces the saved plain-answer flips, which is checked). C: GPTQModel 7.6.0 (already pinned),
its AWQ path and its pure-PyTorch AWQ kernel; details in the decision file.

### Amendment of 2026-11-22 (research lead; recorded 2026-11-23): secondary study: finding-balanced recovery (FBR), developed after the futility stop from seed-0 validation results

*What informed it.* Seed-0 **validation** results at B2 only: Gate 2 (comparator E5 magnitude, E7
below it, futility stop); the plain-answer collapse (the plain answers of E5 magnitude, E5
activation and E6 say "no" to every mask-positive polyp probe: plain macro balanced accuracy
0.500, E7's 0.688); E5R's oesophagitis drop (operating-point sensitivity 0.89 to 0.24, AUROC
0.961 to 0.880 from E2 to E5R; E2's values are committed, E5R's as reported by the research lead,
its stage 06 not being committed). **No test-split or PolypGen result informed it**: the B2 test
files of E5 and E6 were committed on 2026-11-23 by SHA-256 and row counts, unopened.

*Status.* Exploratory, outside H1-H4: no verdicts, no multiplicity correction; no pre-registered
metric, the comparator or the futility outcome changes. PolypGen checks polyp endpoints only, so
rare-finding claims rest on the internal test alone. Committed before any FBR code was written.

*Specification* (full text and the values the agent set: `docs/decisions/fbr_study_2026-11-22.md`):

- **Diagnostic** (validation only; E2 and every B2 pruning arm; per finding): the yes-no margin by
  label, the ranks of the yes and no tokens, agreement of the margin sign with the decoded free
  answer, parse failures, AUROC and AP; an intercept-per-finding recalibration (ridge b_f^2 / 2 on
  the summed NLL) and one pooled temperature, both cross-fitted (image-grouped,
  finding-stratified, 3 folds, identical across arms; 2 folds when the label counts require);
  Brier, fixed-cutoff balanced accuracy, AUROC, cross-fitted sensitivity at specificity >= 0.95.
- **Recipe**, identical for every arm, from the arm's pruned model before recovery (rebuilt from E2
  and its committed `removal.json`, checked): the registered recovery's LoRA, optimiser, schedule,
  157 updates of effective batch 16, fp16 loss scaling, frozen vision tower, formatting and
  non-finite handling; each update is 10 ordinary examples with the registered loss
  L0 = 0.5 CE + 0.5 KL(T = 2) on the cached teacher top-20 and 6 labelled training probes (one
  positive and one negative per finding, training split, the evaluation template, negatives only
  from labels saying absent, unique images cycled per stratum, seed 0);
  L = (10/16) mean(L0) + (6/16) [mean probe CE + 0.25 mean_f Huber_1(d_f - d_f(E2))], d_f the
  paired margin difference m(x+) - m(x-), E2's margins cached offline. **Coefficients fixed, not
  tuned.** Control "sampling-only": the coefficient 0.25 set to 0.
- **Pilot** (B2, seed 0, validation): FBR on E5 magnitude, E5 activation and E7, sampling-only on
  E5 activation, each against its registered recovery, with cross-fitted operating points.
- **Gate** (percentage points, against each arm's registered recovery): mean rare cross-fitted
  sensitivity +5 or more; neither rare sensitivity -3 or worse, neither rare specificity -2 or
  worse; decoded free-answer macro balanced accuracy +3 or more on the collapsed arms (E5
  magnitude, E5 activation), no worse than -2 on the others; macro Brier no more than 0.01 worse;
  polyp operating-point recall no more than 3 lower. Pass = both E5 arms pass; E7 reported either
  way; a sampling-only control indistinguishable from FBR takes the credit. A failed gate is a
  result; nothing is searched.
- **Budget:** at most 30 T4 GPU hours for the pilot and its checks, estimated first from a timed
  20-update trial.
- **If the gate passes:** a second dated amendment freezes the recipe, checkpoint rule, thresholds
  and analyses before FBR is applied to every B2 pruning arm and evaluated once on the filtered
  and unfiltered tests and PolypGen (polyp endpoints only).

### Clarification of 2026-11-24 (research lead) to the amendment of 2026-11-22 (FBR), before any FBR training run

FBR's cell (ii) stopped as designed: on the schedule's 942 training probes E2 seed 0's greedy
first answer token was "No" 307 times, another token 635 times and a yes spelling never. This is
a finding about E2, recorded in the decision file (section 12): the plain answer is the sign of
the pooled first-position margin and parses no text, so E2's plain-answer metrics are low
(validation macro balanced accuracy 0.553, mask-audit yes-rate 0.209) while its ranking is good;
the pre-registered text parser would leave most of E2's answers unparsed. Changes: FBR's margin
m is exactly the evaluation's pooled margin (the empirical token choice and its stop are
removed); the cross-entropy target is the probe template's canonical answers "yes" / "no",
which must each be one single-token spelling (the check and its stop stay); decoded answers are
parsed by the pre-registered parser. Reading of the gate: FBR trains the answer format, so
plain-answer and decoded-answer changes are a format and readout result, not restored
knowledge; the primary gate quantity stays the cross-fitted rare-finding sensitivity. No
coefficient, batch or gate item changes. Details: `docs/decisions/fbr_study_2026-11-22.md`,
section 12.

### Note of 2026-11-25 (agent, at the research lead's request): non-finite masked images in the lesion-mask audit

Some masked images give a non-finite margin for the 3B student (E5R: 1 of 86 validation, 3 of
83 test and 15 of 144 unfiltered-test audit probes; every original margin finite), so the margin
effect is undefined for every 3B-student arm, and such a probe is counted as a flip exactly when
its original answer was "yes" (NaN margins give the answer "no"). The pre-registered audit stays
as reported. A **labelled sensitivity analysis** drops, per split, every audit probe with a
non-finite masked (or original) margin in any arm (the union over arms; both components; the
same probes for every arm) and recomputes the flip and margin effects with the same bootstrap.
Recorded before any effect size of this version is computed. Details:
`docs/decisions/audit_nonfinite_2026-11-25.md`.

### Note of 2026-11-25 (research lead): the yes/no readout and a native-format readout (exploratory)

FBR's cell (ii) showed that E2 never starts an answer with a yes spelling: it answers in the
dataset's style ("evidence of ..." / "No evidence of ..."; first token "e" or "No"). So the
plain answer (pooled first-token yes against no) is a valid ranking signal whose sign is not a
valid yes/no answer for this model, which explains E2's low plain metrics; Gate 2's "silent
collapse" may be partly a readout artifact, and E7's plain advantage may come from a criterion
that scores this very readout. Added, exploratory and committed before any use: a threshold-free
native-format parser of the decoded answers ("no ..." -> no; "evidence of ..." or "yes ..." ->
yes; else unparsed), checked against the training split's answer patterns; its readout and a
first-token table per arm, next to the pre-registered plain and operating-point readouts.
FBR's CE targets teach a format E2 never uses, so plain-readout changes after FBR are format
effects; FBR's recipe and gate are unchanged. Pre-registered metrics and parser unchanged.
Details: `docs/decisions/native_readout_2026-11-25.md`.

**Additions of 2026-11-29 to the note of 2026-11-25.** The training check stopped (44.9 % of the
answers to finding questions unparsed; mostly other question types). The check now uses the
one-part yes/no presence questions about the three findings (rule written before its result),
with a candidate parser extended from training patterns only; at most 5 % unparsed there, the
final parser is recorded in a further dated addition before the readout touches any evaluation
output; until then the readout is not computed. Observation (validation, exploratory): E7 and E7U
leave 0 of 681 probe answers unparsed by the pre-registered parser, E2 415 and the generic arms
296-501. `docs/decisions/native_readout_2026-11-25.md`.

**Addition of 2026-12-02 to the note of 2026-11-25 (research lead; recorded 2026-12-03): the final
native parser, before the readout touches any evaluation output.** The presence-question check
(RC-EX1 cell (3f), training answers only) passed: on 4,531 presence answers the candidate read
yes 202, no 4,311, unparsed 18 (0.4 %, at most 5 %). The final parser keeps the candidate's rules
with matches there, negation first: `no_word` -> no (4,311); `evidence_or_yes` (64),
`count_noun` (122), `noun_present` (16) -> yes. It adds **`presence_of`** -> yes (an answer
starting "presence of", only without a negation word in its first clause), taken from training
answers only: all 50 unparsed answers of the generic presence set (one-part yes/no questions about
abnormalities in general) start "presence of ...", all affirmative, and no other unparsed pattern
there has more than 2 answers. The six candidate rules with no match on the presence set are
dropped. Coverage (training): presence set unparsed 0.4 % (presence_of adds no match there);
generic presence set unparsed 1.3 % under the candidate (yes 2,137, no 1,774, unparsed 51),
expected 0.03 % (1 of 3,962) with `presence_of` if none of the 50 holds a negation word in its
first clause, exact counts from cell (3f)'s rerun. **Limitation:** the presence selection kept
polyp questions only (polyp 4,531; oesophagitis 0; ulcerative colitis 0): the training data have
no one-part yes/no presence questions about the two rare findings, so for oesophagitis and
ulcerative colitis the parser's coverage rests on the generic presence answers ("evidence of
..." / "no significant ..."), consistent with E2's decoded answers ("evidence of ulcerative
colitis", "No evidence of oesophagitis"); both sets' coverage is reported side by side. The
readout is unblocked; first use: FBR cell (i)'s validation answers. Pre-registered metrics and
parser unchanged; exploratory. `docs/decisions/native_readout_2026-11-25.md`.

### Note of 2026-11-26 (research lead): FBR implementation fixes before the pilot

Cell (iii)'s trial skipped updates 1-5: the paired term's margin gradient was taken at the full
loss scale and overflowed fp16 (a scaler warm-up, not bad images). Fixed: the margin gradient is
taken of `scale * w * m` and multiplied by the slope (the same gradient in exact arithmetic);
an update that overflows for the loss scale alone is retried at half the scale (up to 3 times,
logged), in FBR and its control alike, so only genuinely non-finite updates are skipped, as
registered; E2's four non-finite training probes are replaced by the next unused image of their
stratum (decided from E2's margin cache alone). The registered recovery skipped for the scale
alone only in E6 at B2 (updates 1-3); its results stand. No coefficient, batch or gate item
changes. `docs/decisions/fbr_study_2026-11-22.md`, section 14.

**Addendum of 2026-11-28 to the note of 2026-11-26.** Later registered runs also skipped updates
for the scale alone (skipped but not non-finite in `recovery_steps.json`; the loop logs no cause,
so the cause is inferred): E5 activation B3 updates 1 and 2, E5 Taylor B3 update 1, E7 B3 update
2; E5 magnitude B1 none. This supersedes "only in E6 at B2". The results stand as registered.
Addendum of 2026-11-29: E6 B3 (G8) updates 1, 2 and 3 as well.
Addendum of 2026-11-30: E5 magnitude B3 (G2) updates 1, 2 and 5 as well.
Addendum of 2026-12-05: A5 kl B2 (P8) update 6 and E6 B1 (G7) updates 1 and 2 as well.
Addendum of 2026-12-07: A5 logprob_drop B2 (P7) and A6 heads and channels B2 (P10) none. E4
seed 0 (QAT training, not a recovery; T1): at least 8 of its 9 skipped updates in updates 1-25
were for the scale alone (9 skipped, 1 non-finite); the update numbers are in the resume
state's `progress.json` (of `e4-seed0-s2`, after T2) and are added when read. No rule limits
them.
Addendum of 2026-12-17 (research lead; a clarification of what the code has always done, recorded
before F8's rerun, no F8 result exists): after the third failed scale-only retry the update is
skipped and logged as `scale_overflow`.

### Note of 2026-11-28 (research lead): stage-07 benchmark peaks just above target x 1.03

Recorded before any accuracy result of G4, G6 or G10 is read. The +-3 % band is applied to the
footprint the budget search measures (section 4; D07; amendment of 2026-11-17 item 2; the
selection rule of 2026-11-16), and every pruning arm is inside it on that measure. The stage-07
benchmark peak, measured with the same function and protocol on the recovered model, is above
target x 1.03 for E7 B1, E5 activation B3 and E5 Taylor B3, by at most 0.012 % (0.65 MB); the
difference between the two measures depends on the removal set (-1.9 to +1.8 MB so far). The
search rule stays unchanged for every remaining run; the three arms are kept and flagged
("benchmark peak above target x 1.03") in the budget-match table, the main table and the methods
text; they are not outside the tolerance, so section 6's sensitivity analysis is not run for
them. An excess above 0.1 % goes to the research lead first.
`docs/decisions/budget_band_2026-11-28.md`.
Addendum of 2026-11-29 (research lead): the dagger also marks these runs in every appendix table
that lists them (the updates and protected-layers tables), and E5 magnitude B3 if its benchmark
peak lands above the bound as well.
Addendum of 2026-12-05: A5 kl B2 (P8) is flagged as well (benchmark peak 34,120 bytes, +0.0006 %,
above target x 1.03; search footprint inside the band).

### Second amendment of 2026-12-03 (research lead) to the FBR study: the reading of the pilot and the follow-up, before the gate runs

**Applies only if the FBR gate passes.** Recorded and committed on 2026-12-03, before the
pilot's gate (RC-FBR cell (v-b)) has run: no cross-fitted gate quantity, interval or verdict has
been computed or read. The pilot's full-validation rows had been read, so the recipe choice is
made after seeing validation results and is reported as such.

1. **Which recipe goes forward.** From the paired 95 % interval of FBR minus sampling-only on
   delta R (E5 activation): contains 0, sampling-only (the locked rule); wholly below 0,
   sampling-only (a fortiori); wholly above 0, FBR. The carried recipe's own row against the
   registered recovery must pass every gate item; if not, nothing is carried forward and the
   research lead decides. Carrying sampling-only forward departs from the study's section 10
   ("FBR is applied to every B2 pruning arm"). FBR's results (margins closer to E2's, a higher
   lesion-mask effect) stay as pilot findings.
2. **Uncompressed reference (required):** E2 + the carried recipe, a new LoRA r16 on the
   unpruned E2 seed 0 with E5's recovery section, the same 157 updates and probe schedule; a
   smoke run measures its memory first. E2 + FBR only if FBR is the carried recipe (it is then
   this reference).
3. **Scope:** the carried recipe on the 7 B2 pruning arms (E5 x 3, E5R, E6, E7, E7U) plus the E2
   reference, seed 0; a CPU rebuild check for E6, E5R and E7U first; thresholds fitted on all
   validation images (specificity 0.95); each model evaluated once on the filtered and the
   unfiltered test, and on PolypGen (polyp endpoints only) when it arrives; every model saved as
   a hand-off (the adapter, with a reload check, or the merged model) so PolypGen needs no
   retraining. About 28 T4 GPU hours (an estimate).
4. **Framing:** the recipe is a second factor (the recovery data), not a fix of the audit;
   quantization arms get no recovery, so cross-family comparisons stay on the registered
   recovery; the probe-task and format confounds are stated plainly.

No pre-registered metric, rule, threshold or weight changes. Follow-up code is written only
after the research lead confirms the gate's result. `docs/decisions/fbr_study_2026-11-22.md`,
section 15.

### Confirmation of 2026-12-07 (research lead): the FBR gate passed; sampling-only goes forward; the follow-up is confirmed

Recorded and committed before any follow-up code or run. **The gate passed** (RC-FBR cell (v-b),
validation only): E5 magnitude and E5 activation pass every item of the decision file's section
7; all four pilot runs pass, each decidable, no probe answers missing. **Item 1 of the second
amendment of 2026-12-03:** the paired 95 % interval of FBR minus sampling-only on delta R (E5
activation) is [-30.2, -10.8] points, wholly below 0, so **sampling-only is carried forward (a
fortiori)**; its own row against E5 activation's registered recovery passes every gate item (the
extra condition). The mask audit's sensitivity version (1 probe dropped, none not evaluable) is
a report only. **Stated plainly:** carrying sampling-only forward departs from the study's section
10 wording ("FBR is applied to every B2 pruning arm"), and the reading of item 1 was written after
the pilot's full-validation rows had been seen. FBR's own results stay pilot findings.

**The follow-up (items 2-4) is confirmed with margin coefficient 0 (sampling-only):** the E2
reference and the 7 B2 pruning arms (E5 magnitude, activation, Taylor; E5R; E6; E7; E7U), seed 0,
exploratory, reported with the recovery data as a second factor. The code written after this
entry: the E2 path of the recovery script (a new LoRA r16 on the unpruned E2 seed 0, E5's recovery
section, schedule `f2209e77fd79f33c`, 157 updates, 10 ordinary examples and 3 probe pairs per
update); the test evaluation of a recipe model with thresholds fitted on all of validation
(specificity 0.95, `fit_thresholds`), applied unchanged to both tests; the adapter hand-off with a
reload check (it must reproduce the validation margins), the merged model as the fallback; the
CPU rebuild check for E6, E5R and E7U. Each model is evaluated once on each test; nothing is
retrained or re-thresholded after a test result is read. No pre-registered metric, rule,
threshold or weight changes. `docs/decisions/fbr_study_2026-11-22.md`, section 16.

### Amendment of 2026-12-13 (research lead; approved by Soheil and Amir): seed noise, H2's arm and the external test's scope

Recorded and committed before any run it allows starts and before any PolypGen file exists. No
test-split number was read by the research lead or the agent before it. **The futility stop
stands:** seed 0 stays exploratory, and nothing here makes any claim confirmatory again.

1. **Seed-noise yardstick (exploratory).** Seeds 1 and 2 of E2, E7 at B2 and the comparator E5
   magnitude at B2 run (the 3-seed set of section 11, item 12). Purpose: the yardstick of item
   12.6 (a single-seed difference smaller than E7 at B2's spread over its 3 seeds is reported
   as within run-to-run noise). The three arms also get their own 3-seed rows (per-image
   outcomes averaged over the seeds, image bootstrap, seed means and SDs beside them):
   exploratory, not used for any H1-H3 verdict.
2. **H2's pruning arm on the external test.** By the code's rule (`matched_budget`, `rank`), E3
   `w8`'s measured peak (4,915,454,496 bytes) is nearest the B3 target (5,121,177,395.2), and
   the best generic arm at B3 on validation, seed 0, is E5 activation (confirmed with the
   code's functions; ordering activation, Taylor, magnitude, E6, decided by (iii)). Its seed-0
   model was never saved: it runs again at seed 0 and the pruned model is saved. Its validation
   probe rows are compared with the committed ones (rows compared, largest difference). **Rule:**
   identical rows: the rerun's model is the seed-0 model; different rows: the committed internal
   rows stay, the rerun's model is used only for the external test, and the paper states the
   difference and its size. H2 stays single-seed on both sides and exploratory, read against the
   yardstick; the H2 flag in `choices.json` stays.
3. **The external test's scope (PolypGen): 28 models.** The 21 saved models (E0, E1, E2, E10,
   E3 `w4`, `w8`, `w8a8`, `awq_w4`, E9, E5 magnitude / activation / Taylor at B2, E6 B2, E7 B2,
   E5R B2, E7U B2, E7 B1, E7 B3, E8 B2, E10Q, E4), the 6 seed models (E2, E7 B2 and E5
   magnitude B2, seeds 1 and 2) and E5 activation B3 seed 0. **Deviation:** section 5 scores
   every model on the three tests; the models whose weights were never saved (E5 x 3 and E6 at
   B1 and B3 except E5 activation B3; A1-A6; E8 B1 and B3: 19 distinct models, A4 `n128` being
   E7 at B2) are scored on the internal tests only, listed in the paper as a limitation. The FBR
   follow-up models are not scored on the external test.
4. Every new model is saved as a hand-off; each run saves its own dataset.
5. **Not run:** A1 seeds 1 and 2, E3 `w8` seeds 1 and 2, E5 activation B3 seeds 1 and 2, E8 B1 /
   B3 rebuilt, E5 / E6 at B1 / B3 rerun (apart from item 2). None can be added once any
   external-test result exists.

Open, to be fixed before any seed-1 or seed-2 test outcome exists: the definition of item
12.6's "spread" (the agent's proposal is in the decision file, section 2). No pre-registered
metric, rule, threshold or weight changes. `docs/decisions/seed_noise_h2_external_2026-12-13.md`.

**Fixed on 2026-12-13 (research lead), before any seed-1 or seed-2 outcome existed: the
yardstick of item 12.6.** Per test (internal filtered, internal unfiltered, external) and per
metric (the headline accuracy, the small-finding recall, the rare-group recall, the ECE), the
spread is the range (largest minus smallest) of E7 at B2's three per-seed values; for the drop
gap, the per-seed value is E7 seed k against E2 seed k. A seed-0 difference of the same metric
on the same test is "within noise" when its absolute value is below that range. With three
seeds the range is a rough spread: the paper reports it as descriptive and attaches no test or
p-value to "within noise".

### Amendment of 2026-12-14 (Soheil and Amir; recorded by the research lead's request): a cap on the external test's image-reliance passes

Decided before any PolypGen file exists and before any RC-X2S run. No test-split number was
read before it. It changes the cost of the external test only; no metric, rule, threshold or
weight changes, and the internal tests are untouched.

1. **The probe pass has no cap.** It runs on every image of the frozen PolypGen set; every
   clinical and small-finding result on PolypGen uses all its images.
2. **The image-reliance passes (base, blank image, other image) and the lesion-mask audit run
   on a fixed subset of at most 1,000 images.** If the frozen set has 1,000 images or fewer,
   every image is in it.
3. **The subset is drawn once, at freeze time,** from the frozen set alone and before any model
   is scored: a fixed seed, stratified by centre and by label (positive or negative) in
   proportion. It is the same subset for every model. The other-image pass pairs images within
   the subset.
4. **The subset is frozen with the set:** its size and digest are committed, and each scoring
   run checks them.
5. **Reporting:** the reliance and mask-audit results on PolypGen are reported as computed on
   this subset, with its size. Their intervals still resample whole video sequences: the
   subset's own images grouped by sequence.
6. **Reason:** without the cap, the time formula gives up to about 5 h per 3B model (about 7 h
   for the teacher), about 140-150 GPU h for the 28 models; with it, about 1.5 h per model.
   Time per model: t x (N + 3 S + 3 P_S), with N the images of the frozen set, S the subset's
   images and P_S the masked positives in it.

`docs/decisions/polypgen_part_b_2026-12-13.md`, section 7.

### Amendment of 2026-12-18 (Soheil and Amir; recorded 2026-12-17 at the research lead's request): the centres and the clusters of PolypGen's sequences

Decided before any PolypGen file was downloaded and before the external set is frozen. No
test-split number was read before it. It concerns the external test only; no metric, threshold or
weight changes, and the internal tests are untouched.

**Why.** The design uses a centre for every image: the per-centre counts, the analysis without C4
(Oslo) and the strata of the image-reliance subset (amendment of 2026-12-14). By the release's own
folder tree (its Synapse page, read 2026-12-17) the single frames lie in one folder per centre, but
the 46 video sequences (23 with polyps, 23 without) are numbered only.

1. **If the authors give a sequence-to-centre map,** it is used, and its source is recorded.
2. **If they do not, or if there is no answer when the freeze is due:**
   - every image counts in the overall external analysis;
   - anything per centre (the per-centre counts, the analysis without C4, the centre part of the
     subset's strata) uses only images whose centre the release itself states: the single frames,
     and any sequence whose centre the release gives;
   - images of unknown centre form their own stratum, "centre unknown", in the subset's draw;
   - they are left out of the analysis without C4, because they might be from C4.
3. **Not used: the colours of the paper's Figure 7** (arXiv 2106.04463v3). They show 11 of the 23
   positive sequences, and they contradict the paper's counts (`seq11` has C3's colour; by the
   counts C3 has single frames only). **Not done: dropping the sequences.** Every negative image
   would go with them.
4. **Clusters.** Each sequence folder is its own bootstrap cluster. `seqN` and `seqN_neg` are two
   clusters unless the authors say they are the same video. A single frame stays its own cluster.
   This replaces the key `<centre>:<sequence>` of the external comparisons.
5. **Cost of item 2.** By the paper all 4,275 negative frames are sequence frames, so per-centre
   results have negatives only where a negative sequence's centre is known. Per-centre specificity
   may therefore not exist.

Readings of this entry, confirmed by the research lead, 2026-12-17 (recorded 2026-12-18; the
entry's text above is unchanged): (a) a sequence that the authors' map does not name counts as
unknown centre, as in item 2; (b) item 5 holds for every measure that needs both labels, and for
the analysis without C4: with no map it may hold positive images only. Where a group (a centre, or
the analysis without C4) has no negatives, a measure that needs both labels (balanced accuracy,
AUROC, specificity) is reported as "not estimable", with its reason; it is never computed on one
label alone and never filled with a default. Recall, small-polyp recall included, is still
reported for that group; (c) the single frames have a centre in the release's own folder tree, so
a single frame without one is a difference of the layout, and stops the check. Options and costs
as they were weighed: `docs/runs/RC-X2_external_test_other_centre.md`, section 3b.

Reading of this entry, research lead, 2026-12-20 (recorded before the freeze; the entry's text
above is unchanged): (d) "any sequence whose centre the release gives" (item 2) reads as follows.
The sources that count are the release's own files only: its folder paths, the file names of its
copies (`imagesAll_positive`, the concatenated copies), and its own text or CSV file lists. Not
Figure 7 (item 3), and nothing outside the release. A sequence gets a centre only if at least one
source names one and every source that names one agrees; any conflict means "centre unknown" for
that sequence, and the conflict is reported. Reported, counts only: how many of the 23 positive and
23 negative sequences get a centre, from which source(s), the frames this adds per centre, and the
number of conflicts. The centre per sequence goes in `results/data/polypgen_external.json`
(`centres.branch` = `release-internal`), with each source's file digest. This replaces item 2's
plain "no map" only where the release gives a centre; item 1 (the authors' map) is unchanged.
Two further readings, research lead, 2026-12-20 (recorded before the freeze, on the choices the
code had made, `docs/decisions_log.md`): (e) a frame's whole path counts as a path, its file name
included, but a centre is read only from an exact token `C1` to `C6` (uppercase) set off by `_`,
`-`, `.`, `/` or the start or end of the name; no substring match (so `c1` or `XC1Y` gives no
centre); (f) a line of the release's text or CSV files counts only if it names exactly one sequence
and exactly one centre, with the same token rule. The code's other choices ((a), (b), (e), (f),
(g) of the decisions log) are accepted.

#### Note of 2026-12-23 (research lead)

Recorded after the freeze and before any scoring. It concerns the check of the release's
concatenated copies (previews: image and mask side by side), a decision of 2026-12-20
(`docs/runs/RC-X2_external_test_other_centre.md`, section 6, second download, decision 1) that was
changed in code without a written reading. The entry above and its readings are unchanged.

- **What changed.** In commit `038b210` (2026-12-22, before the freeze; pushed from Amir's account and
  reviewed that day), the check of the previews of the pinned v3 archive became a byte-level receipt
  instead of the width rule (each preview's width a whole multiple, 2 or more, of its original's, at the
  same height). The receipt counts only when all of these hold: the archive is the pinned v3 (its id,
  version, bytes and MD5, and the inner zip's name, file count, bytes and CRC-32); the digest over the
  previews' paths and contents equals the one the download step wrote for that archive; and 3,761 of
  the 3,762 previews link to exactly one original each by exact stem, 1 has no link, none has several,
  and all 3,761 have their original's height and a width that is no whole multiple of it. Any other
  release still meets the width rule.
- **Why.** The rule's premise is false for this release: all 3,761 linked previews have a non-integral
  width ratio at the same height, so every one would have failed it and `layout` could only have stopped.
- **Why the frozen set is not affected.** The previews are never test images under either rule, and no
  label is read from them. Centres from their names still come only from exact-stem matches with exact
  tokens (readings (d) and (e) above). So the frozen images, labels and centres are the same.

#### Note of 2026-12-25 (research lead): per-centre performance, exploratory

The amendment above uses centres for the counts, the analysis without C4 and the strata of the
image-reliance subset only. It plans no performance per centre: reading (b) says how a group's
measures are handled when one is reported, and on 2026-12-20 the project wrote "No performance per
centre is planned" (`docs/runs/RC-X2_external_test_other_centre.md`, section 6). The analysis
below is therefore **not pre-registered**, and the paper says so.

- **When it was decided.** After all 28 models were scored on PolypGen, and before any per-centre
  value was computed: no committed result has a row per centre, and no code that computes one
  existed. No test value of the overall external analysis or of the analysis without C4 had been
  read, except the sign of one lesion-mask cell of T6, seen while its layout was checked
  (`docs/agent/ITERATION_LOG.md`, iteration 140).
- **What it is.** Exploratory and descriptive only. No test, no p-value, no Holm correction, no
  verdict. Nothing of H1 to H4 reads it, and it changes no pre-registered metric, rule, threshold or
  weight.
- **Models.** The 28 scored models. The per-centre table shows seed 0. Seeds 1 and 2 (E2, E7 at B2,
  E5 magnitude at B2) are shown seed by seed in a seed table only.
- **Groups.** C1, C2, C3, C4, C5, C6 and centre unknown; and, for reference, without C4 (C4 and the
  images of unknown centre left out, as in item 2).
- **Measures.** The four of the main table, computed as for the whole set, from the saved per-image
  outcomes: `overall_accuracy` (the plain answers); `op_macro_balanced_accuracy` and
  `op_small_finding_recall` (the answers at each model's own validation threshold, unchanged; small is
  below our training q1); and `lesion_mask_effect` (on the group's images of the image-reliance
  subset). Each group is shown with its counts: images, positives, negatives, small positives and
  subset images.
- **Not estimable.** By reading (b): a measure whose labels a group lacks is "not estimable", with its
  reason, never computed on one label alone and never filled in. C3 has no negatives, so its balanced
  accuracy is not estimable. Where that happens the group's recall at the same threshold
  (`op_sensitivity:polyp`) is reported in its place, named as recall. The accuracy of a group with
  positives only is itself a recall (of the plain answers), and the table says so.
- **Intervals.** 95% percentile intervals from 10,000 bootstrap draws of the group's clusters (item 4),
  seed 0, with the rule for undefined draws of 2026-12-18 as confirmed on 2026-12-19. Descriptive only:
  a centre has few clusters or few negatives, and nothing is corrected for the number of groups.

### Amendment of 2026-12-18 (research lead; recorded the same day): bootstrap draws where a measure is undefined

Decided before any value it affects is read. It changes how intervals are reported, not any
metric, threshold, weight or test; the point values, the number of draws (10,000), the percentile
interval, the 95% level and the bootstrap seeds are unchanged (section 6).

**Why.** A bootstrap draw can hold no image a measure needs: a recall with no positive drawn, an
AUROC or a specificity with no negative. Until now such a draw was dropped from the interval
without a word, so an interval could rest on fewer draws than stated.

**The rule, for every interval the analysis computes** (the per-arm rows of the internal tests
and of the external test, the comparisons of RC-C1 and of PolypGen, RC-EX1, and the FBR follow-up's
analysis RC-FU1):

1. For each interval, count the draws where the measure is undefined, and write that count beside
   the interval.
2. If at most 1% of the draws are undefined, the interval is reported from the defined draws, with
   the count.
3. If more than 1% are undefined, the interval is reported as "not estimable", with its reason.
   The point value stays.

**Readings to be confirmed by the research lead** (the rule above is the research lead's text,
unchanged): (a) a measure is undefined in a draw when it has no value there; a difference is
undefined when either side is, and a measure built from several arms (Kendall's tau, the drop
gap) when any value it needs is; (b) "at most 1%" includes 1% exactly: with 10,000 draws, 100
undefined draws are reported, 101 are not estimable; (c) a macro measure that leaves out a finding
lacking a class in a draw (macro balanced accuracy, macro-F1, as section 5 defines them) has a
value in that draw, so such a draw is not counted as undefined; (d) the count is written in a file
beside the rows file, and the rows keep their seven columns: a "not estimable" interval is empty
in its row and is named, with its reason and count, in that file; (e) intervals already committed
were computed on Kaggle before this entry and are not recomputed; (f) the bootstrap p-values of the
comparisons (the `p:` rows) drop undefined draws the same way; this entry concerns intervals, so
they are unchanged unless the research lead extends the rule to them.

While this entry was written (2026-12-18), a count check read only the label-count rows of the
committed test files (positives and negatives per finding, the smallest size stratum, the
mask-annotated positives) and printed names only; no metric value was read. It changes nothing
above.

Readings confirmed by the research lead, 2026-12-19 (the entry's text above is unchanged):
(a), (b) and (d) are confirmed as written. (c) is confirmed: a macro measure that leaves out a
finding lacking a class, as section 5 defines it, has a value in that draw. Added to (c): those
draws are counted too, as "reduced draws" (how many draws left a finding out, per finding), and
the count is written beside the interval, next to the undefined count. It does not affect whether
the interval is reported; it shows how often the macro mean was over fewer findings. (e) is
confirmed: the count check above shows that no committed per-arm interval comes near 1%; the
paper's methods state that intervals computed before this entry were not recomputed, and why that
changes nothing. Reading (f) as amended by the research lead, 2026-12-19: the rule extends to the
bootstrap p-values of the comparisons (the `p:` rows): the same count of undefined draws, the same
1% threshold, and "not estimable" above it. No comparison p-value had been computed when this was
decided (RC-C1 had not run), so it comes before any value it affects.

### Note of 2026-12-27 (research lead; approved by Soheil and Amir): H1's label after the futility stop

*What changes.* `verdict_h1` returns **exploratory** when no confirmatory three-seed row exists, as `verdict_h2` and
`verdict_h3` already do. Under it, it lists the seed-0 rows of the arms in H1's statement: E7 and the comparator, E5 magnitude,
at B2, each against E2 seed 0 (`diff:drop_gap` of `E7_vs_E2_seed0` and `E5:magnitude_vs_E2_seed0`). Until now H1 read
`pending`, because the code looked for the confirmatory rows only. No other seed-0 arm and no `_3seed` row is read. If one of
the two intervals is not estimable, H1 reads "not estimable: <reason>"; if one of the two rows is absent, it stays `pending`,
so a missing input is never hidden. Confirmatory rows, if they existed, would be read first, by the unchanged rule.

*When.* After the comparisons of both tests were computed and committed (`7df695e`, `b27fe63`), before the analysis freeze
and before the research lead's blinding ended. Those deciding had seen only the verdicts' status words. This note was
committed before the code.

*Why this is not a new rule.* Section 6 already says it: after the futility stop the study "stops there and reports seed 0 as
exploratory, with no confirmatory claim", and the `<arm>_vs_E2_seed0` rows "are exploratory and not part of the verdict". The
amendment of 2026-12-13 (item 1) keeps the three-seed rows out of every H1-H3 verdict. The code carried this out for H2 and H3
and not for H1.

*What it does not change.* No number, interval, threshold or rule. It cannot make H1 "supported", "partly supported" or "not
supported" on either test.

### Note of 2026-12-27 (Soheil): the final timing, RC-T1

*When.* After the analysis freeze (`analysis-freeze-2026-12-27`, `389a79e`), so the freeze rule applies: this entry was made
after the results of both tests had been computed and committed. It was decided **before the research lead read any test
result**, and before any timing existed. It concerns timing only; no accuracy result depends on it.

*What is decided.*

1. **GPU** (open in section 4 until now): one rented 24 GB card, an **NVIDIA L4**; the same machine for every run. If no L4 can
   be rented, the work stops and the authors are asked.
2. **Precision:** fp16, as in every accuracy result and every budget. No code changes for it.
3. **Models:** all 15 rows of table T5. E3 `awq_w4` was missing from the card and is added.
4. **File size:** the column leaves T5. It had 15 empty cells, because no step records the size. Parameters, peak memory, cold
   and warm latency, throughput and the kernel check stay as they are.
5. **Kernels OK:** "n/a" for the 8 models that are not quantized, and the caption says so.
6. **T4 and L4 numbers are never mixed.** T5's caption names the GPU and says that the budgets were set on the T4.

*What it does not change.* The timing protocol, the budgets and their 3 % tolerance, and every metric, threshold and verdict rule.

### Amendment of 2026-12-27 (research lead; decided by Soheil): three additions made after the results were seen

*When.* 2026-12-27, after the analysis freeze (`analysis-freeze-2026-12-27`, `389a79e`) and **after the research lead had read the
test results of both tests** (`docs/results/SEED0_VALUES.md`, `2c9ce22`). **All three additions are post hoc**, and the paper says so
wherever it shows them. Recorded and pushed before any code for them.

*Standing.* Exploratory. No p-value, no multiplicity correction, no verdict. They change no verdict, no input of H1 to H4, no
main table, no frozen number, and no pre-registered metric, rule, threshold or weight. The futility stop stands. Their files are
kept apart, and nothing that makes a frozen output reads them.

*Common to all.* A 95 % interval from 10,000 paired bootstrap draws, seed 0; on PolypGen a draw resamples clusters (by sequence).
Undefined draws follow the amendment of 2026-12-18. Every model keeps the thresholds already fitted on validation.

**A. The follow-up recipe on PolypGen.**

- *Prompted by:* on PolypGen every B2 pruning arm has a lower small-polyp recall at the operating point than E2 at seed 0 (0.46 to
  0.57 against 0.66). On the internal filtered test, which holds only 19 small polyps, the recipe raised it in 3 of the 7 arms (E5
  magnitude and E6 by 2 polyps, E5R by 3) and left the other 4, and E2, unchanged.
- *History:* the second amendment of 2026-12-03 (item 3) planned this scoring and had every follow-up model saved for it. The
  amendment of 2026-12-13 (item 3) dropped it: "The FBR follow-up models are not scored on the external test." That was before any
  PolypGen file existed, so before any PolypGen result. This entry takes it up again, after the results.
- *Models:* the 8 saved ones (`fbrf-*-seed0`): E2, and E5 magnitude, activation and Taylor, E5R, E6, E7 and E7U at B2, seed 0. Nothing
  is retrained.
- *Data:* the frozen set, drop list, image-reliance subset and passes of RC-X2S.
- *Differences:* the recipe minus the registered recovery of the same arm (7); the recipe arm minus the recipe E2 (7); the recipe E2
  minus the registered E2 (1).
- *Measures:* small-polyp recall, sensitivity, specificity, macro balanced accuracy, polyp AUROC, the plain "yes" rate and the
  lesion-mask effect.
- *Limits, stated in the caption:* the recipe trained on yes/no probes in the evaluation's own template. PolypGen has polyps only, so
  this says nothing about ulcerative colitis or oesophagitis.

**B. Seeds 1 and 2 of E3 `w8` and `w4`.**

- *Prompted by:* at seed 0 the quantized arms are nearly unchanged from E2, but they have one seed, while E7 and E5 magnitude at B2 have
  three.
- ***This conflicts with a written rule.*** Item 5 of the amendment of 2026-12-13, approved by Soheil and Amir, lists E3 `w8` seeds 1
  and 2 as not run and says: "None can be added once any external-test result exists." External results exist and have been read. The
  seed plan also keeps `w4` at seed 0. B therefore needs an exception to item 5, for exactly these four runs. The decision above did not
  name item 5, so **no run of B starts until Soheil confirms the exception with that rule in view**; the confirmation, and whether Amir
  agrees, are recorded below this entry. Item 5 stands for every other run it names, and the paper reports the exception.
- *Runs:* E2 seed 1 and E2 seed 2, each quantized to `w8` and to `w4` with seed 0's exact settings and calibration set. Evaluated on
  validation (thresholds), both internal tests and PolypGen.
- *Reported in the seed table only:* seed values, mean and SD; and three seeds against three seeds, E5 magnitude at B2 minus E3 `w8` and
  E7 at B2 minus E3 `w8`, on small-polyp recall and macro balanced accuracy. The memory differs between these arms; the table shows it.
- ***H2 is not touched.*** Its pruning arm (E5 activation at B3) has seed 0 only, and the futility stop stands. No H2 input reads these
  runs.

**C. Cautious or blind? (from the saved outcomes, CPU).**

- *Prompted by:* on PolypGen most pruned arms keep a polyp AUROC near E2's while their specificity is higher and their recall lower. A model
  that answers "yes" less often and a model that no longer sees the small polyps both lose recall; only the first gets it back when
  its threshold moves.
- *For every scored model, seed 0:* (i) the AUROC of small polyps against negatives, and of larger polyps against negatives; (ii)
  small-polyp recall with the threshold moved so that the specificity equals registered E2's. The threshold is fitted again inside
  each draw.
- *Differences:* each model minus E2, for (i) and (ii).
- ***(ii) is a diagnostic, never an operating point:*** it sets the threshold with the test's own labels. The caption says so.
- *Tests:* PolypGen, and the internal filtered test, whose 19 small polyps the table states.

**Readings to be confirmed by the research lead** (the agent's, written with the results known and before any value they affect; the
text above follows the research lead's specification):

1. *All.* The draws, the pairing and the percentile interval are those of the registered comparisons: images on the internal tests; on
   PolypGen each sequence folder is one cluster and each single frame its own; the lesion-mask effect has the draws of its own audit
   probes. "Small" is below our training q1; "larger" is q1 and above.
2. *A, measures.* Small-polyp recall, sensitivity, specificity and macro balanced accuracy are at the operating point; the "yes" rate and
   the lesion-mask effect are of the plain answers. With one finding, the macro balanced accuracy is the mean of that sensitivity and
   specificity.
3. *A, check.* A model is scored only after it reproduces its saved validation margins (the follow-up's own reload check).
4. *B, calibration set.* It is the 128 images of seed 0 after its check (`results/calibration/seed0_replaced.csv`), for both seeds. The
   spread of E3 then comes from E2's training seed alone, while E7's seeds also drew their own calibration images. If one of these
   images gives a non-finite value under E2 seed 1 or 2, the run stops and is reported; none is replaced, although the rule of
   2026-11-13 would replace it, because the set would no longer be seed 0's.
5. *B, table.* It also lists E2, E7 at B2 and E5 magnitude at B2, from their existing seeds, on the same two measures, at the operating
   point. The SD is over the seeds (n - 1). A side's value in the differences is the mean over its three seeds, recomputed in every
   draw. The differences are given on PolypGen and on both internal tests.
6. *B, memory.* The new runs are not timed. Their peak memory is shown as seed 0's: the same shapes and bit widths.
7. *C, models.* The 22 models scored on PolypGen at seed 0, on both tests. Not A's models, not B's seeds, and not the 19 models that were
   scored on the internal tests only.
8. *C, polyps without a mask* have no size and are in neither group (internal test only; every PolypGen positive has one).
9. *C(ii), rule.* The threshold is one of the model's own negative scores: the lowest at which the specificity is at least E2's (the rule
   of `fit_thresholds`). In every draw E2's specificity, at its registered threshold, is counted again. E2 goes through the same rule, so
   its difference is zero by construction; its registered recall is shown beside.

**Confirmed, 2026-12-27** (after the entry above, whose text is unchanged; before any run of A or B and before any value of C):

- *The exception to item 5 of the amendment of 2026-12-13.* **Soheil and Amir both confirm it**, for exactly E3 `w8` and `w4` at seeds 1
  and 2, knowing that external results already exist. Item 5 stands for every other run it names. The paper reports the exception.
- *The readings.* The research lead confirms readings 1 to 9 as written.

### Amendment of 2026-12-30 (research lead; agreed by Soheil and Amir): analysis D, a threshold set on some of the new images

*When.* Decided on 2026-12-30, after the analysis freeze (`analysis-freeze-2026-12-27`, `389a79e`) and **after all results of both tests, and
of analysis C, had been read.** Soheil and Amir both agree to it (passed on by Soheil, 2026-12-30). The analyses of A and B (notebook C2) had
not been run. Recorded and pushed before any code for it. Part name: `refit`.

*Standing.* **Post hoc and exploratory.** No p-value, no verdict, no change to a frozen number, a main table or an input of H1 to H4.

*Prompted by.* C(ii) moved each threshold with the test's own labels, so it is a diagnosis that no hospital could use. The paper recommends
fitting the threshold again where the model is used, but tested the cost of that on the internal data only.

*Question.* If the threshold is set on some labelled PolypGen images, does small-polyp recall come back on other PolypGen images, and how
many images does that take?

***The written rules it departs from.*** Section 11, item 10 applies the validation thresholds "unchanged to every test"; the entry of
2026-12-03 says of the follow-up that nothing is "re-thresholded after a test result is read"; PolypGen's data card says "never trained or
tuned on". D sets thresholds on PolypGen images after the results were read. That is an exception for D's own numbers only: every committed
threshold and every number read with one stays as it is, no model is retrained, and no new threshold is used outside D.

**Models.** Seed 0, registered recovery: E2, E3 `w8` and `w4`, and the seven B2 pruning arms (E5 magnitude, activation, Taylor; E5R; E6; E7;
E7U). Notebook C2 already attaches their outcomes: no GPU.

**Splits.**

- 1,000 random halves of PolypGen's clusters, seed 0: one half to set the threshold, the other to measure. No sequence is ever in both.
- The split is stratified by cluster type: single frame or sequence, each with or without a negative image. A sequence is a cluster with
  more than one scored image. The number of clusters in each of the four groups is printed. In a group with an odd number, chance decides
  which half gets the extra one.
- `seqN` and `seqN_neg` go into the same half, joined from the frozen set's own file (`stamir/polypgen-external-set`). This applies to D
  only; the registered clusters do not change. No name is printed.
- From the first half, n images are drawn at random without replacement: n = 64, 128, 256, 512 and all. The draws are nested. Every model
  gets the same halves and the same images. n counts all labelled images, although the rules use the negative ones only.

**Two rules for the threshold.**

- *Match* (main). Let s be registered E2's specificity on the drawn images, at its registered threshold. A model's new threshold is the
  lowest of its own negative scores there at which its specificity is at least s: C(ii)'s rule, on the drawn images. E2 goes through the
  same rule, as in C(ii), so two models with the same scores differ by exactly zero.
- *Registered rule* (secondary). Every model, E2 included, gets a new threshold by the registered rule (specificity 0.95) on the drawn images.

**Measures**, on the other half: small-polyp recall, specificity and macro balanced accuracy, each at three thresholds:

1. as shipped (the registered threshold);
2. set again on the n images;
3. set with the other half's own labels, the upper reference: by C(ii)'s rule under the match rule, by specificity 0.95 on the other half's
   own negatives under the registered rule.

For each, also the model minus E2, both at the same kind of threshold: shipped against shipped, set on the n images against set on the same n
images, set with the other half's labels against the same.

**Undefined.** A draw without a negative image, and a measuring half without a negative image or without a small polyp, are counted and left
out.

**Report.** Per model, rule, n and measure: the median and the 2.5 to 97.5 % range over the draws. It is called a range over random splits,
never a confidence interval. E2's recall at its registered threshold is shown beside its moved one. The table shows every n.

**The readings, fixed now, for the match rule.** Both are reported, whichever way they go.

- *n images are enough on average* for a model when both hold: (i) the median small-polyp recall is at most 0.02 below the median of the upper
  reference; (ii) the median specificity is at most 0.02 below E2's median at the same kind of threshold. Each is a comparison of two medians, in
  one direction; a gain in one that costs the other fails the other condition.
- *n images are reliable* when, besides, the model's small-polyp recall is more than 0.05 below the upper reference in at most 10 % of the
  draws, and its specificity is more than 0.05 below E2's in at most 10 % of the draws. Both shares are given.
- For each reading: the smallest n that passes together with every larger n, or "none".
- *What the paper does with it.* It changes its recommendation if n = all is not enough on average for at least four of the seven pruning
  arms. If it is enough on average but not reliable for at least four, the paper says that one new threshold can still miss, and gives the
  shares.

**Limits, for the caption.** The images that set the threshold come from the same collection and the same centres as the test half, so this
shows that a local threshold can work, not how it behaves over time or in a new hospital. PolypGen holds polyps only.

**Readings to be confirmed by the research lead** (the agent's, written before any code and before any value of D; the text above follows the
research lead's two prompts of 2026-12-30):

1. *The joined pairs are a precaution, not a finding.* The agent had reported that nobody had settled whether `seqN` and `seqN_neg` are one
   video. That was wrong: RC-X2 (section 6, research lead, 2026-12-20) records them as different videos, after the data paper's Methods, and notes
   that its Figure 7 gives five of the shared numbers different centres. Putting both in one half cannot leak anything between the halves; it leaves
   fewer sequence units to split, so the ranges can be wider.
2. *The unit that is split* is a registered cluster, or a joined pair. The four groups are formed on these units; a pair counts as a sequence,
   with a negative image if either folder has one. The number of registered clusters and of joined pairs is printed beside the four counts.
3. *An image* is one scored PolypGen image with its one polyp probe, after the 19 non-finite images are dropped.
4. *Randomness.* One generator with seed 0 makes all splits, one after the other: in each group the units in random order, then the images of the
   first half in random order. The first n of that order are the draw of size n. "All" is the whole first half; its size differs between the
   splits and is reported.
5. *Undefined.* An unusable measuring half drops the split for every n. A draw without a negative image drops the split for that n only. The
   medians and shares at one n use the same splits for all three thresholds. The shares are of the defined draws.
6. *The match rule's count.* The threshold is the k-th smallest negative score, k the number of drawn negatives that E2 answers "no" to at
   its registered threshold, and at least 1; "yes" means a score above it. This is C(ii)'s code rule.
7. *Which models are read.* The nine compressed models. E2 is the reference: against itself it meets (ii) by construction, so its values are
   shown without a reading. The registered rule is described and gets no reading.
8. *The check against C.* With the full set as both halves, the match rule must give C(ii)'s committed small-polyp recall for each of the ten models
   (`results/exploratory/post_hoc/cautious.csv`). It is checked on the real outcomes before anything is written; a difference stops the part.

**A date corrected, 2026-12-30** (after the entry above, whose text is unchanged): the sentence "nothing is retrained or re-thresholded after a
test result is read" stands in the confirmation of 2026-12-07, not in an entry of 2026-12-03. Nothing else changes.

**Confirmed, 2026-12-30** (after the entry above, whose text is unchanged; at about 02:54 UTC, before notebook C2 was started at about
03:26 UTC and before any value of A, B or D):

- *The readings.* The research lead confirms readings 1 to 8 as written.
- *When this line was added.* On 2026-12-31, after the run, because the confirmation was given outside the repository (decisions log,
  commit `98f7e11`).

## 11. Amendments before the freeze

### Amendment of 2026-10-31 (Soheil): evaluation settings frozen, before any model result

Recorded before any model result: RC-TT1 trained the teacher, and its validation and Gate 1
waited on these settings, so no model has been scored. Every count comes from the committed
`results/data/summary.csv` (RC-D1 run 4b, `split_sha256` `54dfa70a...`).

1. **Finding list** (`domain.findings`, label rule values): `polyp`, `ulcerative_colitis`,
   `oesophagitis`. Images with the abnormality answer value, train / test: 810 / 106,
   691 / 98, 546 / 25 (validation 105, 85, 37). They meet the draft rule of section 2 (at
   least 20 training and 10 validation and test images). Probe display names come from the
   dataset's own wording (see the wording fix, item 8).
   - Excluded: barretts, short-segment barretts and hemorrhoids (test images 0, 1, 0): too few
     to test. Stated as a limitation. An image whose only abnormality value is excluded is a
     negative for the three findings.
   - Negatives: the source answers hold no "none" value for this question (no
     `answer_count:abnormalities:none` row), so only images with at least one abnormality
     value are labelled; a finding's negatives are the images with another abnormality. The
     first validation run (E0) counts the probes; the team reads that count before the freeze.
2. **Prevalence groups:** all three findings are common (training prevalence 17.9 %, 15.3 %,
   12.1 % of the 4,513 training images). No rare group exists in this dataset.
   - The rare-finding analysis is dropped from the internal data (a limitation). The
     per-finding results stay (sensitivity, specificity and McNemar per finding).
   - The groups are set so the code reflects this: `common` holds the three findings,
     `medium` and `rare` are empty, `thresholds: null`. No cut point is invented. The
     evaluation no longer runs the rare-finding suite. The comparison step writes no
     `diff:drop_gap_rare` and no `tau:rare_recall` row when the rare group is empty, and says
     so in `choices.json` (`rare_group`).
3. **Small findings** (`small_findings.thresholds`): the committed training quartiles of the
   polyp mask area, q1 0.05676, q2 0.11336, q3 0.19932 (`lesion_area_threshold:q1..q3`);
   small = below q1.
   - The filtered test holds 86 masked images. If their areas follow the training quartiles,
     about 21 are small (86 / 4, an estimate). The real count is written by every test
     evaluation (`n_stratum:0`, with `n_mask_positives`), and is reported next to the
     small-finding recall and its image-bootstrap 95 % interval.
   - With about 21 small polyps that interval is wide: about +-0.17 at a recall of 0.8 (normal
     approximation, an estimate). The paired differences between arms are expected to be
     narrower, by an amount not known before the runs.
4. **Generation limit** (`evaluation.max_new_tokens`, E0's `teacher_cache.max_new_tokens`, and
   `budgets.measurement.max_new_tokens`): the D04 rule, `ceil(1.5 x p99 answer words) + 8`.
   The configs hold the rule's name (`d04_rule`); the code computes the number from the
   committed summary each time a run reads it (`data/summary.py`). With p99 = 25 words it is
   ceil(37.5) + 8 = **46**. No number is typed by hand.
5. **Mask findings** (`image_reliance_check.mask_findings`): `[polyp]`.
6. **External test** (D02 amendment 7, co-primary): **PolypGen first**, because it has masks
   and many polyps, so the small-polyp stratum also has enough cases there. Its card (RC-X2)
   checks the licence first (the exact licence, or stop), and plans:
   - image-level probes for polyp present / absent with the same probe template;
   - lesion-size strata from its masks, with **our** training quartiles above;
   - the same near-duplicate overlap check against our training images.

   Nothing is downloaded yet.
7. **Secondary analysis: what compression forgets** (after Hooker, Courville, Clark, Dauphin
   and Frome, arXiv:1911.05248). For each method and budget, the test items (probes) whose
   answer flips between E0 and the compressed model:
   - an item flips when the arm's answer differs from E0's answer: the majority over its 3
     seeds for a main-tier arm, seed 0's answer for every other arm (amendment of 2026-11-08);
   - reported: the number and rate of flips, and how they are distributed over the findings
     and over the lesion-size strata of the positive polyps (rate, share and the ratio of each
     group's flip rate to the overall one), and the flip rate of small polyps minus that of
     larger ones;
   - question: are small polyps over-represented among the flips (the interval of
     `flip_ratio:stratum0` above 1)?
   - 95 % image-level percentile bootstrap, the comparison step's resamples (seed 0);
   - descriptive: not part of H1-H4, no verdict, no multiplicity correction;
   - E3-E8 start from E2, which is distilled from E0, so their flips against E0 include those
     of the distillation. E2's own row (`E2_vs_E0`) is reported next to them;
   - no extra GPU: it reads the per-probe answers stage 06 already saves
     (`evaluation/flips.py`, run by the comparison step; RC-R1 also hands off E0's test
     outcomes).

8. **Probe wording fix** (Soheil, 2026-10-31, the same day, after the items above and
   **before any model result**: RC-E0a had not run, so no model had answered a probe). The
   template "Is there a {finding} in this image? Answer yes or no." made two of the three
   probes ungrammatical ("Is there a ulcerative colitis", "Is there a oesophagitis").
   - Template: **"Is there {finding} in this image? Answer yes or no."**
   - Display names carry their own article: `polyp` -> "a polyp", `ulcerative_colitis` ->
     "ulcerative colitis", `oesophagitis` -> "oesophagitis". The polyp probe reads as before.
   - Free-text answers are still searched for the dataset's wording without an article
     (`domain.finding_names`), so the hallucination, omission and negation rates do not change
     with the probe wording ("no polyps" is still found).
   - The external test (PolypGen) uses the same template and the display name "a polyp".

9. **Per-finding AUROC and "yes" rate** (Soheil, 2026-11-02; added after E0's validation was
   seen and **before any student or compressed result**). E0's validation showed a very
   conservative teacher: specificity about 1.0, sensitivity 0.68 (polyp), 0.46 (ulcerative
   colitis), 0.70 (oesophagitis). Sensitivity and specificity depend on the yes/no threshold,
   so a compression method that only shifts the bias cannot be told from one that loses
   discrimination. So, for **every model** (E0-E9, A1-A6) and every split, a secondary metric:
   - `auroc:<finding>`: the AUROC of the probe score (log P(yes) - log P(no), saved for every
     probe) against the label, with the image-level percentile bootstrap 95 % interval (10,000
     resamples, the run's seed, as for the other clinical metrics); left out when a finding has
     only one class;
   - `yes_rate:<finding>`: the share of that finding's probes answered "yes"; with
     `n_positives:<finding>` and `n_negatives:<finding>` to read it against;
   - reported next to sensitivity and specificity (`appendix_auroc.tex`,
     `appendix_yes_rate.tex`). Reading: the same AUROC with another "yes" rate is a shift of
     the bias; a lower AUROC is lost discrimination;
   - descriptive: not part of H1-H4, no verdict, no multiplicity correction;
   - no new GPU run: every later evaluation writes them itself. E0's validation rows could not
     be recomputed (2026-11-04): its saved outcomes were removed with the repository clone at
     the end of RC-E0a's session. They come with the next E0 evaluation (RC-R1 on the test
     splits; validation only if E0 is evaluated there again). `scripts/rescore_probes.py`
     stays for runs whose outcomes are kept.

10. **Probe operating point** (Soheil, 2026-11-06; decided after seeing E0 and E1 on
    validation, **before any compression result and before the freeze**). The students answer
    "yes" very rarely (E1 sensitivity: ulcerative colitis 0-6 %, oesophagitis 0-5 %) while
    their scores still rank the probes well (AUROC: polyp about 0.995, oesophagitis 0.92-0.93;
    ulcerative colitis only 0.58-0.67). The plain yes/no answer therefore mostly measures each
    model's bias, not what it can tell apart.
    - For each model (every run: each arm, variant, budget and seed) and each finding, a
      threshold on the probe score (log P(yes) - log P(no)) is fixed on **validation** at
      **specificity 0.95** on that finding's validation negatives: the k-th smallest negative
      score, k = ceil(0.95 x negatives); "yes" when the score is above it
      (`probe_suites.fit_thresholds`, `op_threshold:<f>`).
    - The thresholds are applied **unchanged** to every test (filtered, unfiltered, external):
      a test evaluation reads them from the run's committed validation rows and refuses to run
      without them.
    - Sensitivity, the small-finding recall (the clinical primary endpoint), the headline
      balanced accuracy, the flip analysis and the McNemar answers use this operating point
      (`op_*` rows, `probe_yes_op`); the AUROC is reported next to it; the plain yes/no metrics
      stay, as secondary. On validation the specificity is 0.95 by construction, so the
      validation op rows are descriptive; the comparisons are on the tests.
    - The lesion-mask effect (primary endpoint 2) and Gate 1 keep the plain answers and the
      margin effect, as pre-registered.
    - E0 and E1 get the new rows from their next evaluation: E0 needs its validation pass again
      (its saved outcomes were lost, 2026-11-04; about 0.8 h on T4 x2), E1 from its saved
      validation outcomes on CPU if they were kept (`scripts/rescore_probes.py`), else a
      validation pass per seed (about 0.5 h each). No training is repeated.
11. **Seeds per budget** (Soheil, 2026-11-06, before the freeze, to save GPU hours): 3 seeds
    (0, 1, 2) at the primary budget B2 for every compressed arm (and E3, E4 without a budget);
    **seed 0 only at B1 and B3**, reported as the trend and stated so in the paper. E1 and E2
    keep 3 seeds. The trend arms are compared with E2 seed 0, and they are not part of the
    verdicts (H1, H4). **Replaced by item 12** (2026-11-08).
12. **Seed plan** (pre-freeze amendment, **approved by Soheil and Amir on 2026-11-08**; written
    before any compression result, seed 0 included; `medcompress.seed_plan`).
    1. Main-claim tier, 3 seeds (0, 1, 2): E2, E7 at B2 and the comparator at B2.
    2. Everything else, seed 0 only, reported as exploratory / descriptive: the other E5 / E6
       arms, all E3 variants (`w8`, `w4`, `w8a8`), E4, E8, E9, every arm at B1 and B3, the
       ablations A1-A6 and the training-length check. (Item 14 since moved E3 `w8` into the
       3-seed tier for H2; E3 `w4` stays seed 0, decided 2026-11-08.)
    3. Never 2 seeds for any arm: the majority McNemar answer uses hits > 0.5, so a 1-1 split
       counts as wrong.
    4. Comparator: chosen on validation, seed 0, at B2, among E5:magnitude, E5:activation,
       E5:taylor and E6, by (i) `op_small_finding_recall`; (ii) ties: the operating-point
       recall over all mask-positive polyps (86 on validation); (iii) ties: the mean, over the
       small-polyp probes, of (probe margin minus that arm's own `op_threshold:polyp`); (iv)
       then the name. Reason: E1 and E2 both score 13 of 13 on the validation small-polyp
       recall, so (i) alone can tie at the ceiling and leave the choice to the name. Only the
       chosen arm runs seeds 1 and 2. Replaces "averaged over its 3 seeds" (section 5). The
       evaluation writes (ii) and (iii) as `op_mask_positive_recall` and
       `op_small_margin_mean` from the saved margins and the run's own thresholds;
       `scripts/choose_comparator.py` applies the ordering to the committed rows and writes
       `results/seed_plan/comparator_B2.json`.
    5. Stopping rule (futility only, written before any seed-0 compression result): after seed
       0, seeds 1 and 2 of the main tier run unless E7 at B2 ranks **below** the comparator by
       the ordering of item 4 (validation, seed 0). If it ranks below: stop, report seed 0 as
       exploratory, with no confirmatory claim. Otherwise seeds 1 and 2 run, seed 0 stays in
       the final analysis and the test is unchanged. A rule that can only stop for futility
       removes chances to claim an effect and never adds one, so it does not raise the
       false-positive rate. (A full tie on (i)-(iii) goes to the name, where E7 comes after
       every candidate, so it stops; written as the rule reads.)
    6. Single-seed arms are read against a yardstick: the spread of E7 at B2 across its 3
       seeds. A single-seed difference smaller than that spread is reported as within
       run-to-run noise. (After the futility stop, the amendment of 2026-12-13 in section 10
       runs these 3 seeds for the yardstick only; exploratory.)
    7. Hypotheses: H1-H3 (E7 against E2 and against the comparator, the primary endpoints)
       stay confirmatory on the 3-seed tier. H4 (the ranking of E3-E8) becomes exploratory, on
       seed 0, with image-bootstrap CIs and no confirmatory claim. (H2 stays confirmatory:
       E3 `w8` joined the 3-seed tier on 2026-11-08, item 14.)

    **Rationale** (Soheil's analysis and study doc, 2026-11-08):
    - E1's 3 seeds at the **default** cutoff: the small-polyp recall spread (SD 0.118 on 13
      polyps) is about what the 13 images alone produce (about 0.126). The AUROC spread is far
      below the sampling SE (polyp 0.0004 against 0.0048; oesophagitis 0.007 against 0.030;
      ulcerative colitis 0.049 against 0.039). The yes/no rate varies more (SD 0.104 against
      0.055), which the per-model operating point re-fits. The operating-point seed spread is
      pending E1 seeds 1 and 2's rescoring; seed 0 is at the ceiling (13 of 13).
    - Power simulation: more small polyps (the external test) does more than more seeds. One
      seed at 100 small polyps detects about 18-22 points; 3 seeds at 21 polyps about 22-23.
    - Sources: the NeurIPS paper checklist (answering "no" to the statistical-significance item
      with a compute justification is acceptable), Bouthillier et al. 2021, Jordan (ICLR 2024),
      Varoquaux and Cheplygina 2022, Hooker et al. 2020.
    - GPU cost (estimates; the recovery hours assume the distillation loop's measured 27.2 s
      per update): the extra seeds of the main tier are about 38 h (per seed: E2 5.2 h
      measured, E7 about 10.8 h, the comparator about 2.9 h). The whole plan is about 190 h,
      against about 360 h or more for 3 seeds everywhere at B2.
    - Agent's check against the committed E1 rows (2026-11-08): the SDs reproduce (small-polyp
      recall 0.1175; AUROC polyp 0.0004, oesophagitis 0.0074, ulcerative colitis 0.0491). The
      sampling SEs taken from the committed bootstrap intervals (width / 3.92) are 0.131-0.145
      for the small-polyp recall, 0.0023-0.0029 (polyp), 0.021-0.024 (oesophagitis) and
      0.037-0.038 (ulcerative colitis); the binomial SE at E1's mean recall (0.59, 13 polyps)
      is 0.136. Which "yes/no rate" the 0.104 refers to is not stated (the `yes_rate:polyp` SD
      is 0.048, `original_yes_rate` 0.115). The conclusion (the seed spread is within the
      sampling noise, except the ulcerative colitis AUROC) is the same either way.

13. **Pre-freeze additions** (approved by Soheil and Amir on 2026-11-08, delegated to the
    research lead; before any compression result).
    1. **Correction to the freeze list, item 2:** "if the check fails, channel groups are scored
       exactly" is dropped (about 236 h per seed, not feasible). D07's rule stays: RC-G2's
       check on 30 channel groups is a report; if its rank correlation with the estimate is
       below 0.7, the agent stops and asks the team. The basis of the first-order scoring of
       channel groups: Molchanov et al., CVPR 2019, report a correlation above 93 % between
       the Taylor estimate and the true importance.
    2. **A1 joins the 3-seed tier at B2** as a **pre-specified secondary** comparison, E7
       against A1 (section 5). Not part of the confirmatory verdicts. It re-weights E7's
       per-finding effects: recovery and evaluation only, about 6 GPU h for seeds 1 and 2 (an
       estimate). It runs under the same futility rule as the main tier.
    3. **E10, an exploratory baseline:** a natively small model at matched memory.
       Qwen3-VL-2B (the D05 fallback), trained once with the E2 recipe, seed 0, then evaluated
       like every arm. First, its tokenizer is checked against the teacher cache's top-20
       token ids (`scripts/check_tokenizer_match.py`: every id the cache uses maps to the same
       token, and at least 99 % of the cached answers are re-encoded exactly). If it fails, it
       is trained with the E1 recipe (answers only) and the paper says so. Compared at matched
       peak memory with the pruned 3B arm nearest its footprint (after RC-B0), and at 4 bit
       against E8. Run card RC-E10 (about 4 GPU h, an estimate). Descriptive, no verdict.
    4. **Positioning** (`docs/related_work.md`): the closest prior work, what is new here, and
       which methods are left out and why. The generic arms are re-implementations in one
       framework with identical recovery, named as such (magnitude, Taylor in the
       LLM-Pruner style, activation, and E6 in the ShortGPT / Khan et al. style), never as the
       original methods. A1 and A2 are the in-framework analogues of task-aware and
       long-tail-aware (LTAP-style) weighting.

14. **Pre-freeze decisions** (approved by Soheil and Amir on 2026-11-08; Soheil delegated the
    choices to the research lead and both approve; Farzan is not an author). Before any
    compression result. Each with its reason:
    1. **Finding weights** (section 3): `w_c = min(1 / prevalence_c, cap) * tier`, cap 20,
       normalisation none; tiers by rule from the finding names only (action 2.0: treated in
       the same examination, e.g. resection; follow_up 1.5: changes treatment or follow-up,
       not treated in the examination; other 1.0): polyp action, oesophagitis follow_up,
       ulcerative colitis follow_up. Reason: an explainable clinical priority fixed before any
       compression result. A1 and A2 are its pre-registered check.
    2. **Scoring method** (D07 section 1): exact for layers and KV groups, first-order for
       channel groups; RC-G2's 30-group check stays a report (below 0.7: stop and ask the
       team). Reason: about 7.9 h per seed, against about 236 h for exact scoring of every
       unit (estimates); Molchanov et al., CVPR 2019 support the first-order estimate.
    3. **Recovery:** 157 updates on the first 2,500 examples of the fixed pool, identical for
       every pruning arm. Reason: the identical recovery is the fairness rule; the same rounding
       as the training steps.
    4. **A3:** random scores not divided by the unit size (otherwise whole layers go first).
       **Reuse:** E7 stands for `A4:n128` and `A5:logprob_drop` (identical settings), stated in
       the methods.
    5. **Headline accuracy** for H1 and H4: the macro balanced accuracy at the operating point
       (already used). **McNemar:** per finding, on the majority answer over the 3 seeds for
       3-seed arms. Reason: with few positives the overall accuracy measures specificity.
    6. **H2 stays confirmatory:** E3 `w8` joins the 3-seed tier (seeds 0, 1, 2; deterministic
       quantization of each E2 seed; about 5.4 GPU h more); the matched pruning arm is the best
       pruning arm at the budget nearest E3 `w8`'s measured peak (after RC-B0); if that budget
       is not B2, that arm needs seeds 1 and 2 too, and the comparison step flags it. E3 `w4`:
       seed 0 only. Reason: H2 is a headline question and needs the same seeds as H1 and H3.
    7. **The two co-primary tests:** a hypothesis is supported only if supported on both the
       internal filtered test and the external test (intersection-union, no alpha split);
       partly supported if supported on one; reported per test either way. Reason: the
       internal test is reduced-leakage only, so a claim must also hold at another centre.
    8. **Budgets** (section 4): the fractions are frozen now (15 / 30 / 45 % of the decoder
       bytes removed); `budgets.measurement.hardware` = "Kaggle Tesla T4"; RC-B0 only converts
       the fractions to GB. The timing GPU (RC-T1) stays open and does not block the freeze.
       Reason: the rule does not depend on a measurement, only its conversion does.
    9. **Secondary analyses** (section 5; not in the confirmatory verdicts): (a) the
       operating-point recall over all mask-positive polyps; (b) the headline accuracy without
       ulcerative colitis (E2 seed 0: operating-point sensitivity 0.27); (c) E0 against E2,
       small-finding recall and flips (what distillation itself forgets).
    10. **PolypGen** (RC-X2, co-primary): licence read in Ali et al., Sci Data 2023: CC BY 4.0,
        research use allowed, citation and acknowledgement required (the paper's commercial-use
        wording is inconsistent; irrelevant for academic use); confirming the Synapse page
        terms is Amir's step at the download and does not block the freeze. The loader and the
        overlap check against our Kvasir images (centre C4 is Oslo) are written before any
        download is used (`data/polypgen.py`, `scripts/polypgen.py`); the bootstrap clusters by
        video / sequence, not by frame; the small-polyp threshold is our training q1, unchanged.
        Agent's addition, recorded before any result and accepted by Soheil and Amir at the
        freeze: C4 is reported apart, and the external test without C4 is a sensitivity
        analysis.
    11. **E1 seed 1** (final): its outputs were lost; it has no operating-point rows; E1's test
        evaluation (RC-R1) uses seed 0 only. E1 is a control outside the 3-seed tier; seed 1
        keeps its committed default-cutoff validation rows. Not waiting on anyone.
    12. **Team and approval:** section 9's freeze approval is Soheil and Amir; Farzan left the
        project. GPU quota: three Kaggle accounts x 30 h = 90 h per week (Soheil, Amir, and one
        lent by Farzan); every hand-off dataset is shared to Soheil's account.
        *Note of 2026-12-30: Soheil states that account 3 is Soheil's own, not lent; `docs/decisions_log.md`, "Correction of 2026-12-30 (Soheil)".*
    13. **Freeze-list item 19** (confirmed as this document states): A1 runs at B2 only; A6
        `heads_channels` holds no whole layers. Already settled: the fixed training pool
        (iteration 36), the finding list and no rare group (item 1-2 of the 2026-10-31
        amendment), the comparator (item 12), the headline accuracy (item 5 above).
    14. **Exploratory arms E11 and E12** (docs only; section 12).

## 12. Exploratory arms not yet built (E11, E12)

Documented 2026-11-08 (section 11 item 14.14); no code, config, registry entry or run card yet.

- **E11, clinical mixed-precision quantization** (exploratory, seed 0, from E2): for each decoder
  layer, quantize that layer alone to 4 bit and measure the clinically weighted drop in the
  correct answer (the same probes, weights and calibration images as E7). Keep the most
  sensitive layers at 8 bit and the rest at 4 bit, until the memory target is reached: the
  midpoint between E3 `w4` and E3 `w8`, measured like the budgets.
- **E12, its generic control:** the same procedure with an unweighted sensitivity.
- **Compared:** E11 against E12, and both against E3 `w4` and `w8`, at measured memory; no
  confirmatory claim.
- **Condition:** both run only if a later feasibility check shows that our evaluation stack
  (transformers, the Kaggle T4, the same evaluation and timing code) runs per-layer bit widths
  with real low-precision kernels (D08 notes that GPTQModel's "dynamic" per-layer setting may
  not be supported in transformers). If not, they are reported as "not run" and listed as
  future work.
- **Background:** HAQ and HAWQ (mixed-precision quantization, 2019).

**Frozen on 2026-11-08** (section 9). Open outside the document, none of it part of the
pre-registration: the timing GPU (RC-T1), and code the plan needs before its runs (the
external-test evaluation split, E10's 4-bit run and comparisons). The test split is open from
the freeze on; it is read only by the steps this document names.
