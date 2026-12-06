# Run card RC-A4: calibration set size (A4), 32 / 64 / 256 images x B2, seed 0

## 1. What and why

- **Design (amendment of 2026-11-17):** as E7: the global allocation (`pruning.removal.allocation:
  global`), and no unit of layers 0, 1 and 35 is removed (amendment of 2026-11-16).
- **Seeds (seed plan, pre-registration section 11 item 12, Soheil and Amir, 2026-11-08):** seed 0 only, reported as exploratory / descriptive (no confirmatory test); the plan (`scripts/run_card.py`) refuses seeds 1 and 2. This replaces the seed counts written below. A single-seed difference is read against E7's spread over its 3 seeds at B2: smaller than that spread = within run-to-run noise.
- Stage: S10
- Experiment: A4: the clinical criterion scored on 32, 64, 128 or 256 calibration images
  (nested: the 32 images are the first 32 of the 64, and so on).
- Runs: 9 (variants `n32`, `n64`, `n256` x seeds 0, 1, 2 at B2); `n128` is E7 itself and is run
  only if the team decides not to reuse E7 (pre-registration, section 7). Each run is scored on
  the **validation** split and on the **test** split (ablations come after the freeze, so the
  test split is open), and timed with the budget protocol.
- Purpose: how many calibration images the criterion needs (the appendix curve).
- Status: `ready` for seed 0: the phase-B smoke passed at a304754 (2026-11-25; sessions, cells and estimates in
  `docs/runs/SESSIONS_2026-11-24_seed0_phase_b.md`). Before: `blocked` (see section 2)

## 2. Requirements

Blocked until all of these are true; the agent sets the status to `ready` when they are:

- The pre-registration is frozen (`preregistration.frozen_on` set); the stage scripts refuse
  compression runs before that.
- RC-E2 done for the seeds you run, RC-B0 done and B2 set from it (D07 section 4).
- D07 section 1 answered (how a unit is switched off while scored) and
  `pruning.clinical.ablation_method` set.
- RC-E7 (or at least its B2 runs) done: the ablations are read against E7 at B2.
- `training.steps`, `training.data_subset` (and so the recovery length), `evaluation.max_new_tokens`,
  `inputs.image_longest_side` and `budgets.measurement.hardware` are set.

Platform: Kaggle notebook, one T4, Internet on. Dataset access: your own copy of Kvasir-VQA-x1
and Kvasir-SEG, the private RC-D1 outputs, the teacher cache and the E2 adapters attached as
private datasets. Nothing from those goes into the repository.

Runtime: each run needs a scoring pass, a footprint search, a recovery training and two
evaluation passes. The agent fills in the estimate when it sets the card to `ready` (from the
RC-M1, RC-E2 and RC-E7 times); until then any number is a guess. Every run is independent: split
the runs over sessions and team members freely.

## 2b. Shared data, hand-offs and the unattended run (2026-10-17)

- **Who:** card owner Amir; seed 0: `n32` Soheil, `n64` and `n256` Amir (docs/schedule.md section 7, 2026-11-08); no seeds 1 and 2.
- **Kaggle settings:** GPU T4 x2 (the runner uses one T4); Internet on.
- **Attach (Add Input), all private datasets:** the shared data of RC-D1; E2 seed<k> adapter; teacher cache.
- **Checks before anything runs:** every stage command takes `--data-root $DATA` and one `--from` per hand-off, found by their manifests, never by fixed paths: `DATA=$(python scripts/find_inputs.py data) || exit 1` (the folder of a `bundle_manifest.json` with `private/` next to it) and `X=$(python scripts/find_inputs.py handoff <name>) || exit 1` (the folder of a `bundle_manifest.json` whose path contains the hand-off's name); a missing input stops the cell with a clear message. The SHA-256 of every file is compared with the dataset's manifest; if one differs, or a hand-off the card needs is missing, the run stops before a model is loaded.
- **Unattended (Save & Run All):** `notebooks/run_card.ipynb` with `CARD = "RC-A4"` and `SEED = <k>` (`DATA` and `FROM` stay empty); it runs `python scripts/run_card.py --card RC-A4 --seed <k>`, which finds the shared data and every attached hand-off by their manifests. The runner checks the library versions (torchao 0.16.0 or newer, optimum 1.24.0 or newer, the pins of `requirements/`) and the GPUs, runs the steps below, and prints section 6 (also saved as `/kaggle/working/run_report_<card>.md`). Steps:
  - run A4 n32 B2 seed<k>
  - test evaluation A4 n32 B2 seed<k>
  - run A4 n64 B2 seed<k>
  - test evaluation A4 n64 B2 seed<k>
  - run A4 n256 B2 seed<k>
  - test evaluation A4 n256 B2 seed<k>
- **Hand-offs it writes:** none (its results reach the others through git).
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
python scripts/run_card.py --card RC-A4 --seed $SEED 2>&1 | tee /kaggle/working/run_card_RC-A4_seed${SEED}.txt
echo "run_card exit code: ${PIPESTATUS[0]}"
```

The runner runs score (04), remove and recover (05), evaluate (06) and benchmark (07)
and stops at the first stage that fails; a repeated command reuses existing scores when their
settings file matches. If a stage stops with "configuration incomplete", tell the agent through
the inbox instead of filling a setting in. Pruned models go to `checkpoints/` and per-probe
answers to `outputs/` (never committed): keep the `outcomes*.npz` files as a private dataset,
the paired comparisons of S11 need them.

## 4. What to commit back

For every run (`<run>` = `A4/<variant>`):

- `results/<run>/B2/seed<k>/metrics.csv`, `metrics_test.csv`, `efficiency.csv`,
  `efficiency_setup.json`, `removal.json` and `budget_search.csv`
- `results/<run>/nobudget/seed<k>/unit_scores.csv`, `unit_scores.settings.json` and
  `metrics.csv` (numbers per unit and the scoring settings, no images)
- This card with section 6 filled.

Check before committing: `git status` shows no images, adapters, checkpoints or
`outcomes*.npz`.

## 5. Pass criteria (decided before the run)

| Check | Where | Pass if |
|---|---|---|
| Budget met | `budget_within_tolerance` in `metrics.csv` | 1 (a run outside the 3 % band is reported and marked, never hidden or re-tuned) |
| Weights really removed | `parameters_after` < `parameters_before` | always |
| Identical recovery | `recovery_fingerprint` in `removal.json` | the same as in every E5-E7 run |
| Protected layers kept | `removal.json` | no unit of a whole protected layer (first 2, last 1) |
| Calibration size | `scoring_calibration_images` in `results/A4/<variant>/nobudget/seed<k>/metrics.csv` | 32, 64 or 256 as the variant says |

## 6. Run report (filled by the person who ran it)

- Run by / date / seeds and variants run:
- Commit actually used:
- Hardware and library versions (`pip freeze | grep -E "torch|transformers|peft"`):
- Per run: wall time of scoring / search / recovery / evaluation, peak GPU memory:
- Names of the private datasets with the `outcomes*.npz` files:
- Anything unusual (errors, retries, changed settings):

**P5: A4 n64 at B2, seed 0 (commit b03c69f; account 3; received 2026-12-02, committed unchanged
2026-12-03, SHA-256 checked; no test number read).** All steps ok: run 213.0 min (scoring
included: 2,850 s on 64 calibration images, 3,204 units, peak 8.28 GB), test 30.0 min,
unfiltered test 47.4 min. 15 files: `results/A4/n64/nobudget/seed0/` (unit scores and per-finding
effects with their settings, `metrics.csv`: `scoring_calibration_images` 64) and
`results/A4/n64/B2/seed0/` (`metrics.csv` 134 rows; both test files 119 rows). 885 units (874
channel groups, 11 KV groups, no whole layer; layers 2-34, none protected), exactly the lowest
per-parameter n64 scores (global ranking as E7; checked). Search footprint 6,131,638,944,
benchmark peak 6,129,488,544 (-2,150,400): inside the band on both measures, no flag. The shared
recovery fingerprint a4c937ef3607ccad; level check -0.08 %; only the five non-finite steps
skipped. Hand-off `A4_seed0_n64_outcomes` (dataset `a4-n64-b2-seed0`). Report
`docs/runs/reports/run_report_RC-A4_seed0_n64.md`. Pass criteria of section 5: all met.

**P4: A4 n32 at B2, seed 0 (commit 0767a40; received 2026-12-05, committed unchanged, SHA-256
checked; no test number read).** All steps ok: run 181.5 min (scoring included: 1,476 s on 32
calibration images, 3,204 units, peak 8.27 GB), test 28.8 min, unfiltered test 46.0 min. 15 files:
`results/A4/n32/nobudget/seed0/` (unit scores 3,204 rows and per-finding effects 9,612 rows with
their settings; `metrics.csv` 4 rows: `scoring_calibration_images` 32) and
`results/A4/n32/B2/seed0/` (`metrics.csv` 134 rows; both test files 119 rows). 879 units (867
channel groups, 12 KV groups, no whole layer; none in a protected layer). Search footprint
6,131,000,992, benchmark peak 6,132,164,768 (+1,163,776): inside the band on both measures, no
flag. The shared recovery fingerprint a4c937ef3607ccad; level check -0.08 %; only the five
non-finite steps skipped. Hand-off `A4_seed0_n32_outcomes` (dataset `a4-n32-b2-seed0`). Report
`docs/runs/reports/run_report_RC-A4_seed0_n32.md`.

**P6a: A4 n256 scoring only (session page cell; Amir; at 45884b9; received 2026-12-03 as
`results_P6a.zip`, committed unchanged, SHA-256 checked).** Exit 0: 108 exact units plus 3,096
first-order units, 3,204 scored in 10,204 s on 256 calibration images, peak 8.29 GB. 5 files under
`results/A4/n256/nobudget/seed0/` (`unit_scores.csv` 3,204 rows, `unit_effects.csv` 9,612 rows,
both settings files, `metrics.csv`: `scoring_calibration_images` 256). Its settings equal P5's
except the calibration size and the variant name (the same criterion settings and E2 seed-0
adapter digest). **P6b reuses them:** at this commit stage 04 computes the same fingerprint for
`--variant n256` (checked on CPU with the stored adapter digest standing in for the attached
adapter, which is on Kaggle only) and prints "reusing ... (same settings)" instead of scoring, as
long as `e2-seed0-adapter` is attached. P6b's cell (below) also stops at once if the scores were
missing from the clone.

**P6b: A4 n256 at B2, seed 0** (Amir, after P6a is committed; about 4.0 h by estimate: the run
without scoring took 141-164 min in RC-G2, plus the two test passes about 32 + 50 min). Inputs
**D** `medcompress-data`, **A** `e2-seed0-adapter`, **C** `e0-teacher-cache`; GPU T4 x2 (the
runner uses one); Internet on; the Kaggle Secrets attached. **Save Version -> Save & Run All**.
The run saves `handoff/` as the private dataset `a4-n256-b2-seed0`.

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
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone,
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints  # so removing the clone keeps
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache              # every output
[ -f results/A4/n256/nobudget/seed0/unit_scores.csv ] && [ -f results/A4/n256/nobudget/seed0/unit_scores.settings.json ] \
  || { echo "STOP: P6a's n256 scores are not committed yet; the run would score again (about 3 h more)"; exit 1; }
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
pip install -q "kaggle==2.2.5" six                              # the Kaggle client save_dataset.py is tested with
python scripts/find_inputs.py data > /dev/null || exit 1        # stops if the shared data are not attached
python scripts/find_inputs.py handoffs                          # the hand-offs found by their manifests
ARGS="--card RC-A4 --seed 0 --variant n256"
SLUG=a4-n256-b2-seed0
python scripts/run_card.py $ARGS --save-dataset "$SLUG"
echo "exit code: $?"
grep -h "reusing" /kaggle/working/card_log_*.txt 2>/dev/null | head -3   # the n256 scores were reused
ls -l /kaggle/working/results_*.zip
```

Download `/kaggle/working/results_RC-A4_seed0_n256.zip`. The card log should show "reusing
.../results/A4/n256/nobudget/seed0/unit_scores.csv (same settings)"; if it scored instead (a
`scoring_seconds` of about 10,000 s in `results/A4/n256/nobudget/seed0/metrics.csv`), say so.

**P6b: A4 n256 at B2, seed 0 (Amir; commit 0796190, 2026-12-04; received 2026-12-06 and
committed unchanged, SHA-256 of `results_RC-A4_seed0_n256.zip` checked; no test number read).**
All steps ok: run 165.9 min (P6a's scores reused: the log prints "reusing ... (same
settings)"), test 30.9 min, unfiltered test 49.3 min. 10 files under `results/A4/n256/B2/seed0/`:
`metrics.csv` (134 rows), `metrics_test.csv` and `metrics_test_unfiltered.csv` (119 rows each),
`budget_search.csv` (13 rows), `efficiency.csv` (13 rows), `efficiency_setup.json`,
`environment.json`, `recovery_steps.json`, `removal.json`, `removal_by_layer.csv`; report
`docs/runs/reports/run_report_RC-A4_seed0_n256.md`. 880 units (868 channel groups, 12 KV groups,
no whole layer; layers 2-34, none protected); parameters 3,754,622,976 -> 3,015,361,536. Search
footprint 6,130,201,760, benchmark peak 6,132,157,600, 59,576 bytes under target x 1.03: inside
the band on both measures, no flag. The shared recovery fingerprint a4c937ef3607ccad; level check
-0.08 %; 5 skipped updates (22, 30, 58, 106, 117), all non-finite, so no scale-only skip. The run's
dataset save failed (no Kaggle Secrets); Amir saved `handoff/` by hand as `a4-n256-b2-seed0`.
**Pass criteria of section 5: all met for seed 0** (`budget_within_tolerance` 1; weights
removed; the shared fingerprint; no protected-layer unit; `scoring_calibration_images` 256).
With P4, P5 and P6b, RC-A4's seed-0 runs are complete (`n128` is E7); seeds 1 and 2 do not run
(the futility stop). Nothing in the card's pass criteria is open.
