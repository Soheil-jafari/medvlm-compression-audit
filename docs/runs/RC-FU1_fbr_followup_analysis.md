# Run card RC-FU1: the FBR follow-up's analysis, with paired intervals (Kaggle CPU)

## 1. What and why

- Stage: after the follow-up (FBR decision file `docs/decisions/fbr_study_2026-11-22.md`,
  sections 15.4 and 16.3; pre-registration section 10, second amendment of 2026-12-03 and
  confirmation of 2026-12-07)
- Experiments: the recipe carried forward (sampling-only, margin coefficient 0) on the 7 B2 pruning
  arms (E5 magnitude, E5 activation, E5 Taylor, E5R, E6, E7, E7U) and the E2 reference (E2 +
  recipe); seed 0; **exploratory**: no verdict, no multiplicity correction, nothing enters H1-H4
- Purpose: the recovery data as a **second factor**, reported beside the registered recovery,
  never in its place (section 15.4)
- Status: `done` (2026-12-27; section 9). Specification written 2026-12-18, **before any test value of the follow-up is
  read** and before the code (commit `a14d99d`); the code (`scripts/fbr_followup_analysis.py`,
  `src/medcompress/evaluation/fbr_followup_analysis.py`, tests
  `tests/test_fbr_followup_analysis.py`, synthetic rows only) and the cell followed. It first ran
  on the committed files on 2026-12-27.
- **Paired intervals (research lead, 2026-12-18).** Section 5 was rewritten on 2026-12-18, before
  any value of the follow-up was produced or read and before their code. The step then became a
  Kaggle CPU step: it reads the per-probe outcomes in the follow-up's hand-offs and the registered
  arms' outcomes datasets (section 2b). Its output is still rows, committed with a SHA-256 check
  and row counts, and it still prints no value.

**Why a card of its own, not a step of RC-C1.** RC-C1 is the registered comparison step: it stops
unless all 28 arms have seed-0 test outcomes, and its rows feed the summary, the paper's tables and
the verdicts. The follow-up's rows were given names the aggregator does not read (decision file
section 16.4), and section 15.4 keeps cross-family comparisons on the registered recovery. A step
inside RC-C1 would mix the two. RC-EX1 does not fit either: it reads per-probe outcomes from
Kaggle datasets, and this analysis reads committed rows only. Its own CPU card keeps it apart and
lets it run as soon as its inputs are in git (they are, since 2026-12-18). The paired intervals
(section 5) need per-probe outcomes, which are never in git, so it now runs on Kaggle (CPU); it
reads the same datasets as RC-C1 and RC-EX1, and writes rows apart from both.

## 2. Inputs (all committed; nothing from Kaggle)

| Side | Files |
|---|---|
| Recipe (follow-up) | `results/exploratory/fbr_followup/<label>/followup_metrics.csv` (validation), `followup_metrics_test.csv`, `followup_metrics_test_unfiltered.csv`; labels `E2`, `E5_magnitude`, `E5_activation`, `E5_taylor`, `E5R`, `E6`, `E7`, `E7U` |
| Registered recovery | `results/E5/magnitude/B2/seed0/`, `results/E5/activation/B2/seed0/`, `results/E5/taylor/B2/seed0/`, `results/E5R/B2/seed0/`, `results/E6/B2/seed0/`, `results/E7/B2/seed0/`, `results/E7U/B2/seed0/`; registered E2: `results/E2/nobudget/seed0/`; each `metrics.csv`, `metrics_test.csv`, `metrics_test_unfiltered.csv` |

Not read: notebook A's summary and the rebuild checks (records only), the follow-up's training
files, any other arm (E0, E1, E3, E4, E8, E9, E10, E10Q, A1-A6, the B1 / B3 grid), any seed but 0.

## 2b. Kaggle inputs, for the paired intervals (added 2026-12-18)

Per-probe outcomes, seed 0, found by their run paths inside the attached datasets (never by a
dataset's name), as RC-EX1 finds them. Run on Soheil's account: every dataset below is his or is
shared with him.

| Side | Validation | Filtered and unfiltered test |
|---|---|---|
| Recipe, each of the 8 labels | `.../fbr_followup/<label>/val/outcomes.npz`, in the hand-off `FBRF_<label>_seed0_model` | `.../fbr_followup/<label>/test/outcomes_test.npz`, `outcomes_test_unfiltered.npz`, in `FBRF_<label>_seed0_tests` |
| Recipe datasets | `soheiljafarifard/fbrf-e2-seed0`, `soheiljafarifard/fbrf-e5-activation-seed0`, `stamir/fbrf-e5-taylor-seed0`, `stamir/fbrf-e7-seed0`, `stamir/fbrf-e7u-seed0`, `stamir/fbrf-e6-seed0`, `alexbd79/fbrf-e5-magnitude-seed0`, `alexbd79/fbrf-e5r-seed0` | the same |
| Registered E2 | `ex1-passes-soheil-a` (PS1) | `r1-e1-e2-test-outcomes` |
| Registered E5 magnitude and activation at B2 | `fbr-registered-val-outcomes` | `soheiljafarifard/e5-mag-act-b2-test-outcomes` (X3d, 2026-12-25) |
| Registered E5 Taylor at B2 | `alexbd79/ex1-passes-acc3-b2a` (PC1) | `alexbd79/e5-tay-b2-test-outcomes` (X3d, 2026-12-25) |
| Registered E6 at B2 | PC1 | `alexbd79/e6-b2-test-outcomes` (X3d, 2026-12-25) |
| Registered E7 at B2 | `fbr-registered-val-outcomes` | `stamir/e7-b2-test-outcomes` (X3d, 2026-12-18) |
| Registered E5R, E7U at B2 | PC1 (`alexbd79/ex1-passes-acc3-b2a`; corrected 2026-12-27: PC2 made no validation file) | `e5r-b2-test-outcomes`, `e7u-b2-test-outcomes` (X3c) |

**A missing input does not stop the step.** A difference whose two sides' outcomes are not both
attached keeps its point value from the committed rows and gets, in place of an interval, "not
computed: no per-probe outcomes for <side> on <split>", naming what is missing. An outcomes file
written before the operating-point answers (2026-11-06; no `probe_yes_op`) is no input for the
`op_` metrics: its pairs read "not computed" with that reason, and the step goes on (added with
the code, 2026-12-19; no interval rule changes). The step stops (exit
5) only when both sides are there and do not match: different probes, different labels, different
audit probes, two different copies of one run's file, or a point value recomputed from the outcomes
that differs from the committed row by more than 1e-9 (`OUTCOMES_TOLERANCE`, as `check_outcomes.py`).

**Different probes on one split stop that split only (research lead, 2026-12-19; replaces the
stop of the whole step for this case).** When the sides of one split do not hold the same probes,
labels or audit probes, every difference of that split reads "not computed: probes differ between
<side> and <side>" (counts only, never a sample id), and the other splits go on. The script still
exits 5 at the end, so the stop is seen. Two different copies of one run's file, or a point value
off its committed row, still stop the whole step.

## 3. What it compares (point differences)

Each comparison is made on each of the three splits: the filtered test, the unfiltered test and
validation. Validation is labelled in-sample: every model's operating thresholds were fitted on
all of its own validation images (section 15.3), so its validation `op_` rows are not a test.

| # | Comparison | Arms | What it shows |
|---|---|---|---|
| C1 | recipe minus registered recovery, the same pruned model | each of the 7 B2 arms | the recovery data's effect on that arm |
| C2 | recipe arm minus E2 + recipe | each of the 7 B2 arms | the compression gap under the recipe |
| C2r | registered arm minus registered E2 | each of the 7 B2 arms | the same gap under the registered recovery, beside C2 |
| C3 | E2 + recipe minus registered E2 | E2 | the recipe on an unpruned model: the size of the probe-task confound |

Nothing crosses families: no quantization arm, no E8, no E9, no E10 (section 15.4).

## 4. Metrics

Read by name from the rows; a row that is missing on either side gives "not available" with the
file and the metric named, never a default or a zero (E5 magnitude's validation file has 110 rows,
the others 113: its three missing rows are `reliability_*:7`, which no metric below uses).

- **Primary (section 15.4: the operating-point rare-finding sensitivity):** `R`, the mean of
  `op_sensitivity:oesophagitis` and `op_sensitivity:ulcerative_colitis`, computed from the two rows
  (the pilot's R of section 7, here at the operating point fitted on all of validation, section
  15.3, not cross-fitted); the two sensitivities themselves; and beside
  them `op_specificity:oesophagitis`, `op_specificity:ulcerative_colitis`. With their
  denominators: `n_positives:oesophagitis`, `n_positives:ulcerative_colitis`,
  `n_negatives:oesophagitis`, `n_negatives:ulcerative_colitis` (no difference is taken of them).
- **Secondary:** `op_sensitivity:polyp`, `op_specificity:polyp`, `op_small_finding_recall`,
  `op_macro_balanced_accuracy` (the headline at the operating point), `ece`, `lesion_mask_effect`.
- **Format results (section 15.4, section 12):** `macro_balanced_accuracy`, the plain answer (the
  margin's sign), labelled "format result". The decoded readout and the native-format readout are
  **not available** for the follow-up: its models decoded validation answers only, which are not
  committed, and no follow-up test answers were decoded. The native readout committed in
  `results/exploratory/native_readout_val/` covers the registered recoveries, on validation only;
  it is named in the output, not read.

## 5. Intervals (specified 2026-12-18, before any value and before the code)

- **Per model:** the 95 % interval each committed row already carries (`ci_low`, `ci_high`, from
  the evaluation's own bootstrap), shown unchanged beside its value. The rows carry intervals for
  `op_small_finding_recall`, `op_macro_balanced_accuracy`, `macro_balanced_accuracy` and
  `lesion_mask_effect`, and **none** for the per-finding sensitivities and specificities, `ece` or
  `R`. Those are reported with their denominators and no per-model interval.
- **Differences: a paired bootstrap over images.** For every comparison (C1, C2, C2r, C3), every
  split and every metric of section 4 except the four denominators (no difference is taken of
  them), a 95 % interval of the difference a - b:
  - **the same resampled images for both sides.** Each draw resamples images with replacement, and
    all probes of a drawn image come together, for the probe metrics as for the lesion-mask audit
    probes. Images are the clusters, as in the internal tests' comparisons (RC-C1:
    `ProbeTable.images`, the probe's `sample_id`). Both sides must hold the same probes with the
    same labels (section 2b);
  - **the lesion-mask audit in a bootstrap of its own (research lead, 2026-12-19; replaces the
    audit probes moving with their image in the probe draws).** As RC-C1 does: the audit images
    are resampled on their own (`statistics.resample_indices` over the audit probes, the audit
    image as cluster, `ProbeTable.audit_images`), with RC-C1's draws, seed and percentile interval,
    and `lesion_mask_effect` is the mean of the lesion flip minus the random flip on each draw. A
    follow-up's lesion-mask interval is then built exactly like the paper's main ones;
  - **reduced draws** (reading (c) as confirmed 2026-12-19): for `macro_balanced_accuracy` and
    `op_macro_balanced_accuracy`, the draws where the macro mean left a finding out (it lacked a
    positive or a negative there) are counted per finding and written beside the interval, next to
    the undefined count. They do not affect whether the interval is reported. No p-value is
    computed here, so reading (f) does not apply;
  - **as RC-C1's internal comparisons**, taken from its code, not restated: the number of draws
    `evaluation.bootstrap_resamples` (10,000), the draws of `statistics.resample_indices`, its seed
    `compare_stage.BOOTSTRAP_SEED` (0), and the percentile interval at `evaluation.ci_level` (95 %,
    the 2.5th and 97.5th percentiles). Every difference of one split uses the same 10,000 draws;
  - **each metric recomputed in every draw from the per-probe outcomes, by the evaluation's
    definitions:** the operating-point answers (`probe_yes_op`) for the `op_` metrics and `R`,
    the plain answers (`probe_yes`) for `macro_balanced_accuracy`, the confidence of the plain
    answer in 15 equal-width bins for `ece`, the lesion and random flips of the audit probes for
    `lesion_mask_effect`, the smallest lesion-size stratum of the mask-annotated polyps for
    `op_small_finding_recall` (the frozen size thresholds);
  - **undefined draws** (pre-registration section 10, amendment of 2026-12-18): a draw where either
    side's metric has no value (a sensitivity with no positive drawn, a specificity with no negative)
    is undefined for the difference. The count is written beside the interval. At most 1 % of
    draws undefined: the interval from the defined draws, with the count. More than 1 %: "not
    estimable", with its reason; the point difference stays;
  - **validation:** the same intervals, and the rows keep the "in-sample" label: the thresholds of
    the `op_` metrics were fitted on those images;
  - **no multiplicity correction.** The analysis is exploratory and the intervals are
    descriptive: they show how far each difference could move under resampling. They are not
    tests, and no difference is called significant or not.

## 6. Stated in the output, every time (fixed text, checked by the tests)

- **Second factor:** the recipe changes the recovery data; its effect is reported beside the
  registered recovery's, never in its place, and only within the pruning family and against E2.
- **The probe-task confound:** the recovery data contain the probe task (yes / no questions about
  the three findings); a recipe model beating the uncompressed parent shows that part of the gain
  is task supervision, not restored knowledge. C3 measures it on the unpruned model.
- **The format confound:** the recipe trains a direct "yes" / "no" answer, so the plain and decoded
  readouts gain through the format alone; they are format results, and the native-format readout
  is not available for the follow-up.
- **In-sample validation:** each model's thresholds were fitted on its own validation images.
- **Seed 0 only, exploratory;** the follow-up models are not scored on PolypGen (amendment of
  2026-12-13, item 3).

## 7. Outputs and blinding

`results/exploratory/fbr_followup_analysis/`: `followup_comparisons.csv` (one row per comparison,
arm, split and metric: both sides' values and intervals, the difference, a status, and since
2026-12-18 the difference's interval, `diff_ci_low` and `diff_ci_high`, with `draws`,
`undefined_draws` and `diff_interval`: "reported", "not estimable: ..." or "not computed: ...";
since 2026-12-19 also `reduced_draws`, for the two macro measures only: per finding, the draws
that left it out, written `finding=count` separated by `;`, empty for every other metric)
and `NOTES.md` (the text of section 6, every "not available" and "not computed" entry, and the
bootstrap settings used). Names the aggregator does not read.
The script prints file names and row counts only, never a value. Its outputs hold test values: they
are committed with a SHA-256 check and row counts, and no one reports their values before the
research lead says so.

## 8. The cell (Kaggle CPU notebook, Soheil's account; no GPU, no Secrets; inputs: section 2b)

**It can run in one notebook with RC-C1 and RC-EX1: `SESSIONS_2026-12-25_analyses.md`, section 3.** Alone:

Attach the datasets of section 2b (those that exist; a missing one leaves its pairs "not
computed"). About 10 minutes with setup (estimate: 3 splits x 10,000 draws of up to 16 models,
computed as weighted sums). Measured with the code, on synthetic outcomes on a laptop CPU:
about 7 s per split for 2,000 images and 16 models at 10,000 draws, so the bootstrap is well
under a minute and the setup takes most of the time. Send `/kaggle/working/followup_analysis.zip` and the
printed lines (file names and counts). The cell keeps the script's exit code (2026-12-19): 5 when
an input does not match (a split whose probes differ is written as "not computed" first, the other
splits complete), so the zip is made only after a clean run. Without `--outcomes` the script runs as before, from the
committed rows only, and every interval of a difference reads "not computed".

```bash
%%bash
cd /kaggle/working && rm -rf medvlm-compression-audit
for TRY in 1 2 3; do                                             # GitHub can fail briefly (a 504)
  git clone -q -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git && break
  rm -rf medvlm-compression-audit
  [ $TRY -lt 3 ] && echo "clone failed (try $TRY of 3); retrying in 30 s" && sleep 30
done
[ -d medvlm-compression-audit/.git ] || { echo "STOP: git clone failed 3 times (GitHub unreachable); nothing ran; rerun the cell"; exit 1; }
cd medvlm-compression-audit && echo "commit: $(git log -1 --format=%H)"
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
python scripts/fbr_followup_analysis.py --outcomes /kaggle/input; C=$?   # names and counts only
[ "$C" = 0 ] || { echo "exit code: $C"; exit "$C"; }                     # keeps the script's own code
cd /kaggle/working/medvlm-compression-audit && zip -q -r /kaggle/working/followup_analysis.zip results/exploratory/fbr_followup_analysis
ls -l /kaggle/working/followup_analysis.zip
```

Committed unchanged (SHA-256 of the zip, file list and row counts); no value is reported before
the research lead says so.

## 9. Run report

- Run by / date: Soheil, 2026-12-27, in RC-C1's notebook (`soheiljafarifard/notebook-a1-final-comparison`), so from the same
  clone, commit `c19a212`
- Summary lines: `fu1: exit 0`; `1056 comparison rows; 0 not available (named in NOTES.md); 48 input files read, 0 missing;
  difference intervals not computed in 0 rows (named in NOTES.md)`
- Committed unchanged (`b27fe63`), equal to the zip's files byte for byte (zip `followup_analysis.zip`, SHA-256
  `8546c05d31603c4f80c0765119f12e1682d3414e17eaf12d33294be1a8be26e0`): `followup_comparisons.csv` (1,056 rows,
  `4fdf05d1f79d29ec01ea9fba46a84a0503b71200ee1bc4aaafa93465203748a7`) and `NOTES.md`
  (`79bdb35427c2dbe67f2302cacf69f0b43b9d98bad5e5bbd408080ff7c0d128fa`)
- No value was read
