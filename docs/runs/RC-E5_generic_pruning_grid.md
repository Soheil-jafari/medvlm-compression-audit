# Run card RC-E5: generic structured pruning (E5), 3 criteria x B1-B3, seed 0; the comparator at B2 also seeds 1, 2

## 1. What and why

- **Design (amendment of 2026-11-17; `docs/decisions/pruning_design_2026-11-17.md`):** E5 removes
  only MLP channel groups of 128, the same number k from every unprotected layer (2-34; LLM-Pruner's
  allocation), the k lowest-scoring groups within each layer; the budget search runs over k (0-85,
  the smallest k at or below target x 1.03). No unit of layers 0, 1 and 35 is removed. The earlier
  global per-parameter ranking (RC-G2 session 1) is superseded and kept in the appendix only. Every
  run writes `uniform_k`, `removal_by_layer.csv` and the units removed by type. Methods text:
  "magnitude, activation (Wanda-sp) and first-order Taylor importance of 128-channel MLP groups,
  removed in equal number from every unprotected layer (LLM-Pruner's allocation)". The exploratory
  E5R (random scores, the same design, B2 seed 0) runs in RC-G2 session 5.
- **Seeds (seed plan, pre-registration section 11 item 12, Soheil and Amir, 2026-11-08):** every run is seed 0 (exploratory), except the **comparator**: if it is an E5 criterion, that criterion at B2 also runs seeds 1 and 2 (main tier). The comparator is chosen on validation, seed 0, at B2 by the ordering of pre-registration section 5 (`scripts/choose_comparator.py`, after RC-G2); seeds 1 and 2 run only if the futility rule does not stop the study. The plan refuses a seed 1 or 2 session until `results/seed_plan/comparator_B2.json` is committed, and when the comparator is not an E5 criterion. This replaces the seed counts written below.
- Stage: S09
- Experiments: E5 with the criteria `magnitude`, `activation` (Wanda-style) and `taylor`, budget B2 with seeds 0, 1, 2, and B1 and B3 with seed 0 only (the trend, pre-registration section 11 item 11; decided 2026-11-06). The cell of a seed 1 or 2 session runs B2 only
- Runs: 27. Each run is scored on the **validation** split and on the **test** split
  (compression runs come after the freeze, so the test split is open), and timed with the
  budget protocol.
- Purpose: the pruning arms of the audit at every budget, with the shared recovery.
- Status: `ready` (2026-11-20) for seed 0: every requirement of section 2 is met (RC-G2 read: `docs/results/GATE2.md`). The B2 runs are RC-G2's: with their datasets attached they are skipped and only the two test evaluations run. Seeds 1 and 2 do not run: the futility rule stopped the study after seed 0 (`results/seed_plan/comparator_B2.json`; the plan refuses them), except as the amendment of 2026-12-13 (`configs/preregistration/amendment_2026-12-13.yaml`; sessions: `docs/runs/SESSIONS_2026-12-13_amendment.md`) allows: E5 magnitude at B2, seeds 1 and 2 (exploratory; the pruned model and the outcomes saved), and E5 activation at B3, seed 0 again with its model saved (`--seed 0 --variant activation --budget B3`: the run, then `scripts/h2_rerun_check.py`, which compares the rerun's validation rows with the committed ones, moves the rerun's files to `results/exploratory/rerun/` and restores the committed ones; the internal tests are not repeated)

## 2. Requirements

Blocked until all of these are true; the agent sets the status to `ready` when they are:

- The pre-registration is frozen (`preregistration.frozen_on` set); the stage scripts refuse
  compression runs before that.
- RC-E2 done for the seeds you run, RC-B0 done and B1 to B3 set from it (D07 section 4).
- D07 section 1 answered (how a unit is switched off while scored) and
  `pruning.clinical.ablation_method` set.
- RC-G2 read (the Gate 2 pilot runs first; it does not stop this card).
- `training.steps`, `training.data_subset` (and so the recovery length), `evaluation.max_new_tokens`,
  `inputs.image_longest_side` and `budgets.measurement.hardware` are set.

Platform: Kaggle notebook, one T4, Internet on. Dataset access: your own copy of Kvasir-VQA-x1
and Kvasir-SEG, the private RC-D1 outputs, the teacher cache and the E2 adapters attached as
private datasets. Nothing from those goes into the repository.

Runtime: the scoring of a (criterion, seed) is done once and reused for all three budgets; each
budget then needs a footprint search, a recovery training and two evaluation passes. The agent
fills in the estimate when it sets the card to `ready` (from the RC-M1 and RC-E2 speeds); until
then any number is a guess. Every run is independent: split the runs over sessions and team
members freely.

## 2b. Shared data, hand-offs and the unattended run (2026-10-17)

- **Who:** card owner Amir; seed 0: B2 in RC-G2 (Soheil), B1 and B3 Amir; seeds 1 and 2 only for the comparator: seed 1 Soheil on account 3 (lent by Farzan), seed 2 Amir.
- **Kaggle settings:** GPU T4 x2 (the runner uses one T4); Internet on.
- **Attach (Add Input), all private datasets:** the shared data of RC-D1; E2 seed<k> adapter; teacher cache.
  Seed 0 also attaches the pruned models of RC-G2 (one dataset per RC-G2 session since 2026-11-16: `g2-b2-seed0-pruned-s1` E5 magnitude and activation, `-s2` E5 taylor and E6, `-s4` E7; each model is found by its manifest): its B2 runs are then not run again, only their test evaluation.
- **Checks before anything runs:** every stage command takes `--data-root $DATA` and one `--from` per hand-off, found by their manifests, never by fixed paths: `DATA=$(python scripts/find_inputs.py data) || exit 1` (the folder of a `bundle_manifest.json` with `private/` next to it) and `X=$(python scripts/find_inputs.py handoff <name>) || exit 1` (the folder of a `bundle_manifest.json` whose path contains the hand-off's name); a missing input stops the cell with a clear message. The SHA-256 of every file is compared with the dataset's manifest; if one differs, or a hand-off the card needs is missing, the run stops before a model is loaded.
- **Unattended (Save & Run All):** `notebooks/run_card.ipynb` with `CARD = "RC-E5"` and `SEED = <k>` (`DATA` and `FROM` stay empty); it runs `python scripts/run_card.py --card RC-E5 --seed <k>`, which finds the shared data and every attached hand-off by their manifests. The runner checks the library versions (torchao 0.16.0 or newer, optimum 1.24.0 or newer, the pins of `requirements/`) and the GPUs, runs the steps below, and prints section 6 (also saved as `/kaggle/working/run_report_<card>.md`). Steps:
  - run E5 magnitude B1 seed<k>
  - test evaluation E5 magnitude B1 seed<k>
  - run E5 magnitude B2 seed<k>
  - test evaluation E5 magnitude B2 seed<k>
  - run E5 magnitude B3 seed<k>
  - test evaluation E5 magnitude B3 seed<k>
  - run E5 activation B1 seed<k>
  - test evaluation E5 activation B1 seed<k>
  - run E5 activation B2 seed<k>
  - test evaluation E5 activation B2 seed<k>
  - run E5 activation B3 seed<k>
  - test evaluation E5 activation B3 seed<k>
  - run E5 taylor B1 seed<k>
  - test evaluation E5 taylor B1 seed<k>
  - run E5 taylor B2 seed<k>
  - test evaluation E5 taylor B2 seed<k>
  - run E5 taylor B3 seed<k>
  - test evaluation E5 taylor B3 seed<k>
- **Hand-offs it writes** (each folder under `/kaggle/working/handoff/` becomes ONE private dataset, shared with the team only; manifest with SHA-256, commit, config hash, experiment, seed, budget): `E5_seed<k>_pruned`, `E5_seed<k>_outcomes`.
- **Results to commit:** the copies under `/kaggle/working/results_to_commit/` (`docs/team_setup.md`).
- **Session limits:** a T4 x2 session counts **once** against the weekly quota (measured 2026-10-19: a 17-minute T4 x2 session used 16 minutes). The session time limit is unknown here (TODO: the team checks on Kaggle). A training run saves its state every 50 updates and continues from it in a new session (`docs/team_setup.md`, "If a session stops").

## 3. Commands

One cell (Kaggle settings and inputs of section 2b; **Save Version -> Save & Run All**). It finds the shared data and the attached hand-offs by their manifests (`scripts/find_inputs.py`), stops with a clear message if the shared data are missing, and runs the steps of section 2b with `scripts/run_card.py`, which also checks that every hand-off the card reads is there. Then it writes the hand-offs under `/kaggle/working/handoff/` and the files to commit under `/kaggle/working/results_to_commit/`.

```bash
%%bash
SEED=0   # this session's seed: 0, 1 or 2 (section 2b says who runs which)
cd /kaggle/working && rm -rf medvlm-compression-audit
for TRY in 1 2 3; do                                             # GitHub can fail briefly (a 504)
  git clone -q -b research-loop https://github.com/Soheil-jafari/medvlm-compression-audit.git && break
  rm -rf medvlm-compression-audit
  [ $TRY -lt 3 ] && echo "clone failed (try $TRY of 3); retrying in 30 s" && sleep 30
done
[ -d medvlm-compression-audit/.git ] || { echo "STOP: git clone failed 3 times (GitHub unreachable); nothing ran; rerun the cell"; exit 1; }
cd medvlm-compression-audit && echo "commit: $(git log -1 --format=%H)"
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone,
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints  # so removing the clone keeps
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache              # every output
python - <<'PY' || pip uninstall -y -q torchao   # peft needs torchao 0.16.0 or newer, or none
import sys
from importlib import metadata
try:
    version = tuple(int(x) for x in metadata.version("torchao").split(".")[:2])
except metadata.PackageNotFoundError:
    sys.exit(0)
sys.exit(0 if version >= (0, 16) else 1)
PY
pip install -q -r requirements/base.txt -r requirements/train.txt && pip install -q -e . --no-deps
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
python scripts/find_inputs.py handoffs                          # the hand-offs found by their manifests
python scripts/run_card.py --card RC-E5 --seed $SEED 2>&1 | tee /kaggle/working/run_card_RC-E5_seed${SEED}.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
```

The runner runs score (04), remove and recover (05), evaluate (06) and benchmark (07)
and stops at the first stage that fails; a repeated command reuses existing scores. If a stage
stops with "configuration incomplete", tell the agent through the inbox instead of filling a
setting in. Pruned models go to `checkpoints/` and per-probe answers to `outputs/` (never
committed): keep both as private datasets, the paired comparisons of S11 need the
`outcomes*.npz` files.

## 4. What to commit back

For every run (`<run>` = `E5/<criterion>`):

- `results/<run>/<budget>/seed<k>/metrics.csv`, `metrics_test.csv`, `efficiency.csv`,
  `efficiency_setup.json`, `removal.json` and `budget_search.csv`
- `results/<run>/nobudget/seed<k>/unit_scores.csv`, `unit_scores.settings.json` and
  `metrics.csv` (numbers per unit and the scoring settings, no images; a later run reuses the
  scores only when the settings file matches)
- This card with section 6 filled.

Check before committing: `git status` shows no images, adapters, checkpoints or
`outcomes*.npz`.

## 5. Pass criteria (decided before the run)

| Check | Where | Pass if |
|---|---|---|
| Budget met | `budget_within_tolerance` in `metrics.csv` | 1 (a run outside the 3 % band is reported and marked, never hidden or re-tuned) |
| Weights really removed | `parameters_after` < `parameters_before` | always |
| Identical recovery | `recovery_fingerprint` in `removal.json` | the same for every run of every pruning arm |
| Protected layers kept | `removal.json` | no unit of a whole protected layer (first 2, last 1) |

## 6. Run report (filled by the person who ran it)

- Run by / date / seeds and budgets run:
- Commit actually used:
- Hardware and library versions (`pip freeze | grep -E "torch|transformers|peft"`):
- Per run: wall time of scoring / search / recovery / evaluation, peak GPU memory:
- Names of the private datasets with the pruned models and `outcomes*.npz` files:
- Anything unusual (errors, retries, changed settings):

**Seed-0 B2 test evaluations, received 2026-11-23 (committed unchanged, SHA-256 checked; no
test number is read in this record).** The runs were skipped (stages 05-07 committed from RC-G2);
only the two test evaluations ran.

- Magnitude and activation (Soheil, commit 2ecf302, 2026-11-21): four files,
  `results/E5/{magnitude,activation}/B2/seed0/metrics_test.csv` and
  `metrics_test_unfiltered.csv`; about 32 and 50 min per evaluation; report
  `docs/runs/reports/run_report_RC-E5_seed0_test_mag_act.md`.
- Taylor (account 3, commit ba77598, 2026-11-21): two files,
  `results/E5/taylor/B2/seed0/metrics_test.csv` and `metrics_test_unfiltered.csv`; report
  `docs/runs/reports/run_report_RC-E5_seed0_test_taylor.md`. The same session ran RC-E6; its
  `results_to_commit/` repeated the Taylor files byte for byte.
- Activation's files have 15 fewer rows than magnitude's: the empty reliability-diagram bins
  (`reliability_*:7` to `:11`), which are not written when no probe falls in them.
- Both sessions wrote an outcome bundle named `E5_seed0_outcomes` (magnitude and activation in one,
  Taylor in the other). See the decisions log of 2026-11-23: bundle names now carry the runs, and
  the analysis keys outcome files by their run path, so the two existing bundles can be attached
  together.

**G3: E5 activation at B1, seed 0 (commit be4a28b, 2026-11-25; committed unchanged,
SHA-256 checked; no test number read).** All steps ok: run 145.9 min (the committed B2 unit
scores reused), test 29.6 min, unfiltered test 46.7 min. 10 files under
`results/E5/activation/B1/seed0/` (`metrics.csv` 135 rows; both test files 119 rows). k = 12 per
layer (396 channel groups, layers 2-34), exactly the 12 lowest committed activation scores in
every layer (checked); within the band (at its top, as the search rule picks); the shared
recovery fingerprint; 5 non-finite steps skipped. Hand-off `E5_seed0_activation_B1_outcomes`
(dataset `e5-act-b1-seed0`); the analysis keys it by its run path `E5/activation/B1/seed0`, apart
from the B2 bundles. Report `docs/runs/reports/run_report_RC-E5_seed0_act_B1.md`.

**G1, G4, G6 (received 2026-11-28; committed unchanged, SHA-256 checked; no test number read).**
All steps ok in each; the shared recovery fingerprint; level check -0.08 %; the five non-finite
recovery steps (22, 30, 58, 106, 117) skipped.

- **G1: E5 magnitude at B1** (commit 0d8feb1): run 144.2 min, test 29.3 min, unfiltered test
  46.5 min. 10 files under `results/E5/magnitude/B1/seed0/` (`metrics.csv` 135 rows; both test
  files 119 rows). k = 12 per layer (396 channel groups, layers 2-34), exactly the 12 lowest
  committed magnitude scores in every layer (checked); within the band on both measures; no
  scale-only skip. Hand-off `E5_seed0_magnitude_B1_outcomes` (dataset `e5-mag-b1-seed0`).
  Report `docs/runs/reports/run_report_RC-E5_seed0_mag_B1.md`.
- **G4: E5 activation at B3** (commit 6d3336d): run 144.4 min, test 27.4 min, unfiltered test
  43.6 min. 10 files under `results/E5/activation/B3/seed0/` (`metrics.csv` 120 rows; both test
  files 107 rows: reliability bins with no probe are not written, every other metric name as in
  G6). k = 45 per layer (1485 channel groups, layers 2-34), exactly the 45 lowest committed
  activation scores in every layer (checked). Within the band on the search footprint; the
  stage-07 benchmark peak is 653,683 bytes (0.0124 %) above target x 1.03, flagged (note of
  2026-11-28). Updates 1 and 2 also skipped for the scale alone (addendum to the note of
  2026-11-26). Hand-off `E5_seed0_activation_B3_outcomes` (dataset `e5-act-b3-seed0`). Report
  `docs/runs/reports/run_report_RC-E5_seed0_act_B3.md`.
- **G6: E5 Taylor at B3** (commit 6d3336d): run 141.2 min, test 26.2 min, unfiltered test 41.5
  min. 10 files under `results/E5/taylor/B3/seed0/` (`metrics.csv` 135 rows; both test files 119
  rows). k = 45 per layer (1485 channel groups, layers 2-34), exactly the 45 lowest committed
  Taylor scores in every layer (checked). Within the band on the search footprint; the benchmark
  peak is flagged as G4's (the same 1485-unit shape, the same peak). Update 1 also skipped for the
  scale alone. Hand-off `E5_seed0_taylor_B3_outcomes` (dataset `e5-tay-b3-seed0`). Report
  `docs/runs/reports/run_report_RC-E5_seed0_taylor_B3.md`.

**G2: E5 magnitude at B3, seed 0 (commit 7fa9690; received 2026-11-30, committed unchanged,
SHA-256 checked; no test number read).** All steps ok: run 133.1 min, test 26.7 min, unfiltered
test 42.3 min. 10 files under `results/E5/magnitude/B3/seed0/` (`metrics.csv` 135 rows; both test
files 119 rows). k = 45 per layer (1485 channel groups, layers 2-34), exactly the 45 lowest
committed magnitude scores in every layer (checked). Search footprint and benchmark peak equal to
G4's and G6's (5,273,622,176 and 5,275,466,400): inside the band on the search footprint, the
benchmark peak 653,683 bytes (0.0124 %) above target x 1.03, flagged (note of 2026-11-28). Updates
1, 2 and 5 also skipped for the scale alone (addendum to the note of 2026-11-26). Hand-off
`E5_seed0_magnitude_B3_outcomes` (dataset `e5-mag-b3-seed0`). Report
`docs/runs/reports/run_report_RC-E5_seed0_magnitude_B3.md`.

**G5: E5 Taylor at B1, seed 0 (commit b03c69f; account 3; received 2026-12-02, committed
unchanged 2026-12-03, SHA-256 checked; no test number read).** All steps ok: run 146.1 min, test
29.6 min, unfiltered test 47.1 min. 10 files under `results/E5/taylor/B1/seed0/` (`metrics.csv`
135 rows; both test files 119 rows). k = 12 per layer (396 channel groups, layers 2-34), exactly
the 12 lowest committed Taylor scores in every layer (checked; a subset of B2's and B3's removal).
Search footprint 6,987,762,848, benchmark peak 6,987,470,496 (-292,352): inside the band on both
measures, no flag. Only the five non-finite recovery updates (22, 30, 58, 106, 117) skipped; no
scale-only skip. Recovery fingerprint a4c937ef3607ccad, as every pruning arm. Hand-off
`E5_seed0_taylor_B1_outcomes` (dataset `e5-tay-b1-seed0`). Report
`docs/runs/reports/run_report_RC-E5_seed0_taylor_B1.md`. With G5 the E5 grid of seed 0 is
complete (three criteria x B1 / B2 / B3).

**E5 activation B3, seed 0 again (H2's arm; amendment of 2026-12-13, item 2; received
2026-12-15; committed unchanged, SHA-256 checked).** Soheil, commit f305149, all steps ok. Only
`results/exploratory/rerun/E5_activation_B3_seed0/` is committed (`check.json` and the rerun's
`metrics.csv` 120 rows, `efficiency.csv` 13, `budget_search.csv` 8, `environment.json`); nothing
under `results/E5/activation/B3/seed0/` changed. `check.json`: IDENTICAL (77 validation rows, every
probe row of the committed file, largest difference 0; `removal.json` byte-identical), so the
rerun's model is the seed-0 model. Benchmark peak 5,273,623,712 bytes, under the B3 target x 1.03.
Its dataset `e5-act-b3-seed0-pruned` was not saved (a 401 from Kaggle; fixed): it is saved by hand
from the notebook's output (the amendment's session page, section 6).

**E5 magnitude at B2, seeds 1 and 2 (amendment of 2026-12-13; received 2026-12-17, committed unchanged,
SHA-256 checked; no test number read).** 14 files each; rows and datasets:
`docs/runs/SESSIONS_2026-12-13_amendment.md`, section 8.
