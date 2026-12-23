# PolypGen part B: the external test's evaluation (2026-12-13)

**Status:** written by the agent on 2026-12-13 at the research lead's request ("build them
next"), before any PolypGen file exists. Section 7 of RC-X2 (recorded 2026-10-31) is the plan;
this file records the choices it leaves open. **Items marked (lead) wait for the research
lead's yes before any scoring run.** No pre-registered metric, rule, threshold or weight
changes.

## 1. The external set, frozen once

Built on the CPU in three steps, after part A (licence, centres, masks) and before any model
sees it:

1. `scripts/polypgen.py overlap`: the held-out filter of D02 amendment 6 against our training
   split (as recorded in RC-X2; the removed images listed in a private folder only).
2. `scripts/polypgen.py freeze`: the **labelled** images (a mask, or a frame of a negative-only
   folder) minus those the filter removed. Writes the private list `external_test.csv` (id,
   image, mask, centre, sequence, cluster, area, label) and commits
   `results/data/polypgen_external.csv` (images, positives, negatives, small positives with our
   training q1 and clusters, in all and per centre; the images the filter removed and the
   unlabelled ones left out) and `results/data/polypgen_external.json` (the set's SHA-256
   digest over id, label, hashed cluster, centre and area, and its size; no file name).
3. `scripts/scan_vision_finite.py --model student|teacher --external <private folder>
   --external-images <PolypGen root>`: the fp16 vision scan of the second amendment of
   2026-11-13 on the frozen set; `make_drop_list.py ... --external` writes
   `results/data/nonfinite_drop_external.csv`, a file of its own so that a missing scan stops
   the scoring (an empty list means scanned, nothing dropped) and the internal list stays as
   committed.

Every scoring run reads the frozen list, checks its digest against the committed one, applies
the non-finite drop and stops on any mismatch. **Unlabelled frames** (no mask file and not in a
negative-only folder) are left out and counted (`polypgen:unlabelled:<centre>`).

## 2. Ids: no file name leaves the machine (lead)

A PolypGen probe's sample id is `pg-` and the first 16 hex digits of the SHA-256 of the image's
path relative to the dataset root (a hyphen, not a colon: an internal id is `<img_id>:<hash>`
and the strict-subset code reads the part before the colon as the image). The cluster labels
are hashed the same way before they reach a sample or an outcomes file (a single frame's
label is its own path). Outcomes files, results rows and the non-finite list carry
only these ids; the map from id to file stays in the private `external_test.csv`. **To
confirm:** the amendment of 2026-11-13 commits the non-finite list; with hashed ids it can be
committed for PolypGen too without any file name (RC-X2 forbids file names in git). The code
commits it; if the lead prefers, the external rows go to the private folder instead.

## 3. What is scored on it (lead)

- **Finding:** polyp only (the other two findings have no labels there). The rare group is
  empty, as on the internal test.
- **Suites:** clinical (with each model's own validation operating point), small findings (our
  training quartiles, unchanged), image reliance (blank image, other image, the lesion-mask
  audit) and calibration. Not the free-text suites (no question-answer text on PolypGen).
- **Caps:** none, as on the internal test (`max_probes_per_finding` and `max_mask_probes` stay
  null: every labelled image). If the time formula (section 6) shows a model cannot be scored
  in a session, a cap needs an amendment before any scoring run, and the same cap applies to
  every model.
- **Thresholds:** each model's operating point from its committed internal validation rows. H2's
  arm (E5 activation B3 seed 0): if the rerun's validation rows differ from the committed ones,
  the rerun's own validation rows (`results/exploratory/rerun/E5_activation_B3_seed0/`, chosen
  by the committed `check.json`, never by a flag).

## 4. Inference on it

- **Clusters:** every bootstrap on PolypGen (per-model intervals, the paired comparisons, the
  mask audit, the flip analysis) draws whole video sequences (`<centre>:<sequence>`; since the
  amendment of 2026-12-18 the sequence folder, without the centre, and `seqN` and `seqN_neg` two
  clusters unless the authors say one video); a frame outside a sequence is its own cluster. The outcomes file carries `probe_clusters`,
  `audit_clusters` and the centres. The internal tests keep the image as the cluster
  (unchanged: their outcomes carry no clusters).
- **Memory:** the image-reliance passes and the mask audit now open the images one scoring
  batch (64) at a time instead of all at once; every batch holds the same probes as before, so
  every answer is unchanged (tested), and PolypGen's thousands of images fit in memory.
- **C4 (Oslo):** the comparisons are repeated without C4 (`comparisons_external_noC4/`), a
  sensitivity analysis.
- **Comparisons:** the same comparisons as on the internal tests (`comparisons_external/`), on
  the 28 models of the amendment of 2026-12-13 only; the comparator, the matched budget and H2's
  arm come from internal validation (nothing is chosen on PolypGen). The stage stops if a
  compared model of the 28 has no external outcomes, and `choices.json` lists the compared arms
  whose weights were never saved. The yardstick and the
  `_3seed` rows come per test, as fixed on 2026-12-13.
- **Verdicts per test:** H1-H4 on the internal filtered test and on the external test
  separately, and their combination by `verdicts.combine_tests` (D02 amendment 7). H4 on PolypGen
  ranks only the arms scored there (a deviation of the amendment of 2026-12-13, item 3).

## 5. The scoring card

`RC-X2S` (`docs/runs/RC-X2S_external_test_scoring.md`) scores one saved model per call
(`--only <model>`, e.g. `E7-B2-s1`), from the committed list of exactly the 28 models of the
amendment's item 3 (`src/medcompress/external_models.py`); any other model is refused. Each
call attaches the model's own hand-offs (those `runner.load_run_model` reads: E2's adapter of
the seed and the pruned model for a pruning arm, E7's pruned model and the codes for E8, ...),
the PolypGen images (`--external-images`) and the private frozen set (`--external-set`), and
writes the hand-off `<model>_external_outcomes`. For H2's arm the committed `check.json`
selects the thresholds root and the `removal.json` root (`evaluation.thresholds_root`,
`evaluation.removal_root`); without it the card refuses that model. `--only compare` runs the
comparisons with and without C4 and the aggregation on CPU.

## 6. Time per model (before the cap of 2026-12-14; section 7 replaces the formula)

Forward passes per image with the suites of section 3 (counted in `score_probes`,
`reliance_metrics` and `mask_audit`): the probe (1), the image-reliance base, blank and
other-image passes (3; the other-image pass only for images paired with an opposite label), and
for a positive image with a mask the audit's original, lesion-masked and random-masked passes
(3). With N images after the drop, of which P are positives with a mask:

    T(N, P) = t x (4 N + 3 P) + load time

`t` is one yes/no probe at image side 672 on a T4, measured in RC-S0b run 2 (synthetic probes;
D05, D07): 0.414 s for the 3B student and 0.584 s for the base teacher (E0 adds its adapter
and runs on both T4s; E9 is the teacher quantized: neither is measured as such). Not measured
for the 2B arms (E10, E10Q) or the quantized students; their sessions report their own
`evaluation_seconds`, and the first scored model of each kind gives its `t`. The count
4N + 3P (an upper bound: the other-image pass covers only paired images) is tested by counting
the images the synthetic run asks a model to score. H2's arm: the model scored on PolypGen is
always the rerun's (the only saved one); its `metrics_external.csv` sits in the original run's
folder beside that model's internal rows, and the paper says so.

## 7. The research lead's answers and the cap (2026-12-14)

- **Answers (research lead, 2026-12-14):** the PolypGen non-finite list with hashed ids is
  committed, as the internal `nonfinite_drop.csv` (section 2); no free-text suites on PolypGen
  (section 3).
- **The cap (Soheil and Amir, 2026-12-14; pre-registration section 10, amendment of
  2026-12-14), replacing "Caps: none" of section 3:**
  - the probe pass runs on every image of the frozen set (no cap): every clinical and
    small-finding result uses all images;
  - the image-reliance passes (base, blank, other image) and the lesion-mask audit run on a
    fixed subset of at most 1,000 images (every image if the set has 1,000 or fewer);
  - the subset is drawn once at freeze time, from the frozen set alone, before any model is
    scored: a fixed seed (0), stratified by centre and label in proportion (largest remainders),
    the images of each stratum drawn after sorting by id; the same subset for every model;
  - its size and digest are committed with the set's (`results/data/polypgen_external.json`)
    and each scoring run checks them;
  - the reliance and audit results are reported as computed on the subset, with its size; their
    intervals resample the subset's images grouped by sequence.
- **The code takes the cap for every pass.** The other-image pass pairs each probe with an
  opposite-label probe from the probes it is given, so on the subset every partner is in the
  subset; the stratification by label keeps both labels in it. Images dropped by the
  non-finite list after the freeze leave the subset too; the size reported is the one scored.
- **Time per model:** `T = t x (N + 3 S + 3 P_S) + load time` (N the images of the frozen set
  after the drop, S the subset's, P_S its masked positives; at most, as the other-image pass
  covers only paired images). It replaces the formula of section 6 for PolypGen.

## Reading of the freeze: an image without its mask (research lead, 2026-12-20; recorded before the freeze runs)

An image in a positive folder (not under a `negative*` folder) with no exactly matching mask, by the
mask rule of `src/medcompress/data/polypgen.py` (the same stem, optionally with `_mask`, in the
folder whose path replaces `images` by `masks`), is excluded from the external set and counted, and
the mask left without an image (its orphan) is counted too. The excluded image is listed by hashed
id in the committed record (`results/data/polypgen_external.json`). It is never paired by a similar
name. If more than 0.5 % of the images fall under this, `layout` stops instead. With the release
as the second download read it (RC-X2 section 6: one such image among 8,037), the expected set is
8,036 images before the held-out filter.

## Reading of 2026-12-23 (research lead, before any scoring): frozen images within 4 dHash bits of a training image

The first scoring session counts the frozen images within 4 dHash bits of one of our training images.
**The count and its share of the frozen set are reported; they never stop the session.** This replaces
the research lead's instruction of the same day, which expected 0 and stopped otherwise.

- The pre-registered held-out filter removes an image within 4 dHash bits of a training image only if
  that pair's crop correlation is also at least 0.50 (or the image falls under another of its rules:
  cosine at least 0.86, or crop correlation at least 0.70). dHash alone is the weakest signal, which is
  why the filter pairs it with the crop correlation.
- So a non-zero count means "close in dHash but below every pre-registered threshold". It does not mean a
  missed duplicate: the filter's rule decides what is removed.
- No image is removed for it, and there is no new analysis. The paper reports the count as a property
  of the filter, in the limitations, next to the count for our validation and test images.
- The checks still stop on anything they could not check or count.
