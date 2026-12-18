# Run card RC-FU1: the FBR follow-up's analysis, from its committed rows (CPU)

## 1. What and why

- Stage: after the follow-up (FBR decision file `docs/decisions/fbr_study_2026-11-22.md`,
  sections 15.4 and 16.3; pre-registration section 10, second amendment of 2026-12-03 and
  confirmation of 2026-12-07)
- Experiments: the recipe carried forward (sampling-only, margin coefficient 0) on the 7 B2 pruning
  arms (E5 magnitude, E5 activation, E5 Taylor, E5R, E6, E7, E7U) and the E2 reference (E2 +
  recipe); seed 0; **exploratory**: no verdict, no multiplicity correction, nothing enters H1-H4
- Purpose: the recovery data as a **second factor**, reported beside the registered recovery,
  never in its place (section 15.4)
- Status: `ready`. Specification written 2026-12-18, **before any test value of the follow-up is
  read** and before the code (commit `a14d99d`); the code (`scripts/fbr_followup_analysis.py`,
  `src/medcompress/evaluation/fbr_followup_analysis.py`, tests
  `tests/test_fbr_followup_analysis.py`, synthetic rows only) and the cell followed. It has not
  run on the committed files.

**Why a card of its own, not a step of RC-C1.** RC-C1 is the registered comparison step: it stops
unless all 28 arms have seed-0 test outcomes, and its rows feed the summary, the paper's tables and
the verdicts. The follow-up's rows were given names the aggregator does not read (decision file
section 16.4), and section 15.4 keeps cross-family comparisons on the registered recovery. A step
inside RC-C1 would mix the two. RC-EX1 does not fit either: it reads per-probe outcomes from
Kaggle datasets, and this analysis reads committed rows only. Its own CPU card keeps it apart and
lets it run as soon as its inputs are in git (they are, since 2026-12-18).

## 2. Inputs (all committed; nothing from Kaggle)

| Side | Files |
|---|---|
| Recipe (follow-up) | `results/exploratory/fbr_followup/<label>/followup_metrics.csv` (validation), `followup_metrics_test.csv`, `followup_metrics_test_unfiltered.csv`; labels `E2`, `E5_magnitude`, `E5_activation`, `E5_taylor`, `E5R`, `E6`, `E7`, `E7U` |
| Registered recovery | `results/E5/magnitude/B2/seed0/`, `results/E5/activation/B2/seed0/`, `results/E5/taylor/B2/seed0/`, `results/E5R/B2/seed0/`, `results/E6/B2/seed0/`, `results/E7/B2/seed0/`, `results/E7U/B2/seed0/`; registered E2: `results/E2/nobudget/seed0/`; each `metrics.csv`, `metrics_test.csv`, `metrics_test_unfiltered.csv` |

Not read: notebook A's summary and the rebuild checks (records only), the follow-up's training
files, any hand-off, any other arm (E0, E1, E3, E4, E8, E9, E10, E10Q, A1-A6, the B1 / B3 grid).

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

## 5. Intervals

- **Per model:** the 95 % interval each committed row already carries (`ci_low`, `ci_high`, from
  the evaluation's own bootstrap), shown unchanged beside its value. The rows carry intervals for
  `op_small_finding_recall`, `op_macro_balanced_accuracy`, `macro_balanced_accuracy` and
  `lesion_mask_effect`; they carry **none** for the per-finding sensitivities and specificities,
  `ece` or `R`. Those are reported with their denominators and no interval.
- **Differences:** **no interval.** A paired interval needs the per-probe outcomes of both models
  on the same images; the committed rows hold aggregates only. It is not derived from the two
  per-model intervals. A paired image-cluster bootstrap would read the follow-up's test hand-offs
  (`FBRF_<label>_seed0_tests`, in `fbrf-<label>-seed0` on Kaggle) and the registered arms' test
  outcomes (as RC-C1 does): a later step, if the research lead asks for it.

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
arm, split and metric: both sides' values and intervals, the difference, a status) and `NOTES.md`
(the text of section 6, and every "not available" entry). Names the aggregator does not read.
The script prints file names and row counts only, never a value. Its outputs hold test values: they
are committed with a SHA-256 check and row counts, and no one reports their values before the
research lead says so.

## 8. The cell (Kaggle CPU notebook, any account; no GPU, no input, no Secrets)

About a minute. It reads only the clone's own files. Send `/kaggle/working/followup_analysis.zip`
and the printed lines (file names and counts).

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
python scripts/fbr_followup_analysis.py || exit 1                # names and counts only
cd /kaggle/working/medvlm-compression-audit && zip -q -r /kaggle/working/followup_analysis.zip results/exploratory/fbr_followup_analysis
ls -l /kaggle/working/followup_analysis.zip
```

Committed unchanged (SHA-256 of the zip, file list and row counts); no value is reported before
the research lead says so.
