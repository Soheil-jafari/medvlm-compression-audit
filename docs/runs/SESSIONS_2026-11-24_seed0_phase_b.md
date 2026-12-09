# Seed 0, phase B: the remaining cards in sessions of at most about 6 h (2026-11-24)

After the futility stop every remaining run is seed 0 and exploratory. This page groups them into
sessions of at most about 6 h, so the three accounts (Soheil, Amir, account 3) can run in
parallel. **Every hour here is an estimate** from measured passes: a B2 pruning run without its
scoring (budget search, recovery, validation, benchmark) took 141-164 min in RC-G2 (E7 157.8 min
with its scores reused); the two test passes about 32 + 50 min; E7's clinical scoring 5,908 s on
128 calibration images; E2's update 27.2 s. About **115 T4 hours** in all.

## 1. Order and the smoke

1. **No smoke needed:** the B1 / B3 runs of E5 (three criteria), E6 and E7 (the same stages as
   their B2 runs, which ran at 2e795a9 / 3aa4ecb; RC-G2's smoke covers them), and E10's test
   evaluation (the evaluation path the other arms ran).
2. **Smoke first (one session, cell S0):** RC-E8, RC-A1-A6, RC-E4, RC-E10Q. A1, A5 and E10Q have
   never passed it (`run_card.py` refuses them until they are in `smoke_passed.yaml`); E8, A2,
   A3, A4, A6 and E4 passed at 9113632 / a237c5c, before the pruning design of 2026-11-16/17, the
   streamed pruned-model load of 2026-11-18 and the quantization fixes, so they smoke again before
   their runs. The smoke now prints, for every job, the hand-offs it was given and any it lacks.
3. Then the sessions of section 3 in any order across the accounts.

## 2. The cell (every session)

**Clone retried (2026-12-03):** every cell now tries `git clone` up to three times, 30 s apart,
and stops at once with "STOP: git clone failed 3 times (GitHub unreachable); nothing ran; rerun the
cell" instead of running on without the repository (P1 lost its session to a GitHub 504).

Kaggle settings: GPU T4 x2 for S0 (the smoke's lanes), one T4 is enough for the others (T4 x2
costs the same quota, so keep it); Internet on; the Kaggle Secrets `KAGGLE_USERNAME`,
`KAGGLE_KEY` (and `MEDCOMPRESS_SHARE_WITH`) attached (one-time setup: `docs/team_setup.md`,
section 5b). Attach the inputs of the session's row, then run this cell with the row's `ARGS`
and its dataset name in `SLUG` (and the `export` line when the row has one):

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
ARGS="--card RC-E5 --seed 0 --variant magnitude --budget B3"     # the row's ARGS
SLUG=e5-mag-b3-seed0                                             # the row's "Save handoff/ as"
python scripts/run_card.py $ARGS --save-dataset "$SLUG"
echo "exit code: $?"
ls -l /kaggle/working/results_*.zip
```

**Afterwards (2026-11-29):** download the one file `/kaggle/working/results_<label>.zip` (for
example `results_RC-E5_seed0_magnitude_B3.zip`): it holds `results_to_commit/`, the run report
and the card log. The run saved `/kaggle/working/handoff/` itself as the private dataset `SLUG`
(shared with `MEDCOMPRESS_SHARE_WITH`); the report's line "Saved as a dataset" says
`<user>/<slug>` or why not. A failed card skips the upload (the report says so). **Fallback** when
the line reads FAILED or not saved: save `handoff/` by hand (team setup, section 5b, last step).
Until the account's layout test (section 5b) has run once, keep using the fallback for the
pruned hand-offs other accounts read (`e5-*-b2`, `e7-*`).

**S0, the smoke** (Soheil, T4 x2, about 2.5 h; inputs `medcompress-data`, `e2-seed0-adapter`,
`e0-teacher-cache`; not the pruned datasets: E8's and A1 / A5's jobs use the smoke's own E7
job, so their "NOT ATTACHED: E7 B2 seed0 pruned" line is expected), instead of the
`run_card.py` line:

```bash
python scripts/smoke_cards.py --card RC-E8 --card RC-A1 --card RC-A2 --card RC-A3 --card RC-A4 \
  --card RC-A5 --card RC-A6 --card RC-E4 --card RC-E10Q 2>&1 | tee /kaggle/working/smoke_phase_b.txt
echo "exit code: ${PIPESTATUS[0]}"
grep -E "hand-offs|NOT ATTACHED|PASS|FAIL" /kaggle/working/smoke_phase_b.txt
```

Send `smoke_report.md`; the agent adds each passing card to `smoke_passed.yaml`.

**S0 passed (2026-11-25, a304754, 60 min, every card PASS):** E8, A1-A6, E4, E10Q (and the
E7 and E10 jobs they read) are in `smoke_passed.yaml`; every session below can run.

## 3. Sessions

Inputs: **D** = `medcompress-data`, **A** = `e2-seed0-adapter`, **C** = `e0-teacher-cache`.

**Done and committed:** G3, G9 (2026-11-25); G1, G4, G6, G10 (2026-11-28); G8, Q1 (2026-11-29); G2, P2, P3, P9 (2026-11-30); G5, P5, P6a (scores only; 2026-12-03); P8, P4, G7, X1, P1 (2026-12-05; P1 after the 504 of 2026-12-02 and P9's accidental repeat of 2026-12-01, a repeat-run check recorded in the RC-A6 card). Z1 (RC-E10Q, Amir), P6b (2026-12-06). P7, P10 (account 3, 2026-12-05; committed 2026-12-07). **Next (2026-12-06): every remaining seed-0 run, by account, with cells: `SESSIONS_2026-12-06_seed0_completion.md`** (X1b, E4 T2 onwards, E8 B1 and B3, P7, P10, the RC-EX1 passes, FBR cells (v-a) and (v-b), then RC-C1 and RC-EX1).

| # | Account | ARGS | Inputs | Estimate | Save handoff/ as |
|---|---|---|---|---|---|
| G1 | account 3 | `--card RC-E5 --seed 0 --variant magnitude --budget B1` | D, A, C | 4.0 h | `e5-mag-b1-seed0` |
| G2 | account 3 | `--card RC-E5 --seed 0 --variant magnitude --budget B3` | D, A, C | 4.0 h | `e5-mag-b3-seed0` |
| G3 | Amir | `--card RC-E5 --seed 0 --variant activation --budget B1` | D, A, C | 4.0 h | `e5-act-b1-seed0` |
| G4 | Amir | `--card RC-E5 --seed 0 --variant activation --budget B3` | D, A, C | 4.0 h | `e5-act-b3-seed0` |
| G5 | account 3 | `--card RC-E5 --seed 0 --variant taylor --budget B1` | D, A, C | 4.0 h | `e5-tay-b1-seed0` |
| G6 | Amir | `--card RC-E5 --seed 0 --variant taylor --budget B3` | D, A, C | 4.0 h | `e5-tay-b3-seed0` |
| G7 | account 3 | `--card RC-E6 --seed 0 --budget B1` | D, A, C | 4.2 h | `e6-b1-seed0` |
| G8 | Amir | `--card RC-E6 --seed 0 --budget B3` | D, A, C | 4.2 h | `e6-b3-seed0` |
| G9 | Soheil | `--card RC-E7 --seed 0 --budget B1` | D, A, C | 4.3 h | `e7-b1-seed0` (6-7 GB: E7's pruned model and outcomes) |
| G10 | Soheil | `--card RC-E7 --seed 0 --budget B3` | D, A, C | 4.3 h | `e7-b3-seed0` |
| X1 | any | E10's test evaluation (cell below) | D, `e10-seed0-adapter` | 1.8 h | `/kaggle/working/outputs/` as `e10-test-outcomes` |
| X1b | any (CPU) | E10's test outcomes re-packed as a hand-off (cell below, 2026-12-06) | `e10-test-outcomes` only | a few minutes | `/kaggle/working/handoff/` as `e10-seed0-outcomes` |
| Q1 | Amir (after S0) | `--card RC-E8 --seed 0 --budget B2` | D, A, `g2-b2-seed0-pruned-s4` | 3.5 h | `e8-b2-seed0` |
| P1 | account 3 (after S0) | `--card RC-A1 --seed 0` | D, A, C | 4.0 h (E7's effects re-weighted) | `a1-b2-seed0` |
| P2 | Soheil (after S0) | `--card RC-A2 --seed 0` | D, A, C | 4.0 h (re-weighted) | `a2-b2-seed0` |
| P3 | Amir (after S0) | `--card RC-A3 --seed 0` | D, A, C | 4.0 h (random scores) | `a3-b2-seed0` |
| P4 | account 3 (after S0) | `--card RC-A4 --seed 0 --variant n32` | D, A, C | 4.4 h (scoring 0.4 h) | `a4-n32-b2-seed0` |
| P5 | Soheil (after S0) | `--card RC-A4 --seed 0 --variant n64` | D, A, C | 4.8 h (scoring 0.8 h) | `a4-n64-b2-seed0` |
| P6a | Amir (after S0) | A4 `n256` scoring only (cell below) | D, A | 3.3 h (scoring on 256 images) | nothing; send `results_to_commit/` |
| P6b | Amir (P6a committed 2026-12-03) | `--card RC-A4 --seed 0 --variant n256` | D, A, C | 4.0 h (its scores reused; the cell in RC-A4 section 6 stops while they are not committed) | `a4-n256-b2-seed0` |
| P7 | account 3 (after S0) | `--card RC-A5 --seed 0 --variant logprob_drop` | D, A, C | 4.0 h (E7's exact scores reused) | `a5-logprob-b2-seed0` |
| P8 | Soheil (after S0) | `--card RC-A5 --seed 0 --variant kl` | D, A, C | 5.6 h (every unit scored exactly, about 1.6 h) | `a5-kl-b2-seed0` |
| P9 | Amir (after S0) | `--card RC-A6 --seed 0 --variant layers_only` | D, A, C | 4.5 h | `a6-layers-b2-seed0` |
| P10 | account 3 (after S0) | `--card RC-A6 --seed 0 --variant heads_channels` | D, A, C | 5.1 h | `a6-heads-b2-seed0` |
| T1-T4 | Soheil, one after another (after S0) | `--card RC-E4 --seed 0`, with `export MEDCOMPRESS_STOP_AFTER_HOURS=3.8` before it; from T2 on also attach **only** the previous session's dataset `e4-seed0-s<n-1>` (it holds `handoff/E4_seed0_resume`; two attached resume bundles would be two states) | D, C (+ the previous session's dataset) | about 4.2 h each; 2-4 sessions (training 7.1-14.1 h by estimate); the last adds export, validation, benchmark and the tests (about 2 h) | `e4-seed0-s<n>` for session n, as `SLUG` (2026-11-29: the name is set before the run; the report says PAUSED or done) |
| Z1 | account 3 (after S0); ran on Amir's | `--card RC-E10Q` | D, `e10-seed0-adapter` | 5.0 h (check, GPTQ, validation, benchmark, tests); took 1.4 h | `e10q-seed0` (the quantized model and the outcomes) |

**E4, session T2 onwards (2026-12-05).** Soheil's account, GPU T4, Internet on, Secrets attached.
Attach `medcompress-data` (D), `e0-teacher-cache` (C) and only the previous session's dataset:
for T2 `e4-seed0-s1` (T1's `handoff/`, which holds `E4_seed0_resume` when T1's report says
PAUSED). About 4.2 h. The card finds the resume state by its manifest and continues from it; if it
pauses again it saves its own `handoff/` as `SLUG`, and the next session attaches that one only.
For T3 and T4 change `SLUG` to `e4-seed0-s3` / `e4-seed0-s4` and attach `e4-seed0-s2` / `e4-seed0-s3`.
**From T3 on (research lead, 2026-12-07): `export MEDCOMPRESS_STOP_AFTER_HOURS=9.5`** (the stop
is not part of the recipe's fingerprint; RC-E4 card). T3 (attach `e4-seed0-s2`, `SLUG=e4-seed0-s3`)
then trains to about update 512; the final session (attach `e4-seed0-s3`, `SLUG=e4-seed0-s4`,
the same 9.5) finishes training, exports the model, and runs validation, the benchmark and the
tests (about 6 h). T2 keeps 3.8.
**Corrected 2026-12-08 (research lead): T2 is the long session.** T2's first attempt (at b3947b1)
stopped before training: the card copied the resume state and stage 02 refused the copy (a bug,
fixed 2026-12-08; RC-E4 card). T2 reruns on the fix with `MEDCOMPRESS_STOP_AFTER_HOURS=9.5`,
attaching only `e4-seed0-s1`, `SLUG=e4-seed0-s2`; then the final session (attach `e4-seed0-s2`,
`SLUG=e4-seed0-s3`, the same 9.5); one more (`e4-seed0-s3`, `e4-seed0-s4`) only if the final
session's report says PAUSED. Run each as a fresh session (Save & Run All), so `/kaggle/working`
starts empty.
The session cell above, with these lines in place of its `ARGS` and `SLUG` lines:

```bash
export MEDCOMPRESS_STOP_AFTER_HOURS=9.5                          # the long session (2026-12-08)
ARGS="--card RC-E4 --seed 0"
SLUG=e4-seed0-s2                                                 # this session's dataset (T2)
```

The E5 / E6 B1 and B3 runs export their outcomes (validation and both tests; the analyses
need the validation file too), not their pruned models (only B2's and E7's are read later).
The A-series now export their outcomes too (2026-11-24). E4 pauses itself on the limit: the
card stops as "paused", exports the resume state, and the next session continues from it.

**X1, E10's test evaluation** (E10's validation and benchmark are committed; this runs only the
two test passes, so the committed benchmark is not measured again):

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
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
export HF_HOME=/kaggle/temp/hf CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
for SPLIT in test test_unfiltered; do
  python scripts/06_evaluate.py --exp E10 --seed 0 --data-root "$DATA" $FROM \
    -o evaluation.split=$SPLIT 2>&1 | tee -a /kaggle/working/e10_test.txt
  echo "$SPLIT exit code: ${PIPESTATUS[0]}"
done
mkdir -p /kaggle/working/results_to_commit/results/E10/nobudget/seed0
cp results/E10/nobudget/seed0/metrics_test*.csv /kaggle/working/results_to_commit/results/E10/nobudget/seed0/
python scripts/save_dataset.py --name e10-test-outcomes --src /kaggle/working/outputs \
  2>&1 | tee -a /kaggle/working/e10_test.txt                      # never stops the cell
cd /kaggle/working && zip -qr results_X1_E10_test.zip results_to_commit e10_test.txt
```

**X1b ran (Soheil, 2026-12-08, at b3947b1):** `check_outcomes.py` passed (test and
test_unfiltered: 92 rows compared each, largest difference 0; the rows recomputable without the
model, not the image-reliance, mask-audit, free-text or timing rows); `E10_seed0_outcomes`
exported and verified (2 files). Only the save failed (`DATASET ERROR: no Kaggle login`: the
notebook's Secrets were not switched on); Soheil reruns it with them on, no code change.

**X1b, E10's test outcomes re-packed (CPU; 2026-12-06).** X1 saved its outputs folder, which
has no `bundle_manifest.json`, so RC-C1 cannot attach it. This cell first recomputes the
probe-suite rows of both test files from X1's `outcomes_test*.npz` and compares them with the
committed `metrics_test.csv` and `metrics_test_unfiltered.csv` (`scripts/check_outcomes.py`:
it prints only the number of rows compared and the largest difference, never a metric, and
stops above 1e-9), then writes the outcomes hand-off `E10_seed0_outcomes` and saves it. Any
account, no GPU, Internet on, Secrets attached; attach only `e10-test-outcomes`.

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
pip install -q "kaggle==2.2.5" six                              # the Kaggle client save_dataset.py is tested with
FOUND=$(find /kaggle/input -path '*/E10/nobudget/seed0/outcomes_test.npz')
[ "$(echo "$FOUND" | grep -c .)" = 1 ] || { echo "STOP: need exactly one E10 seed-0 outcomes_test.npz under /kaggle/input; found: $FOUND"; exit 1; }
RUN_DIR=$(dirname "$FOUND")
[ -f "$RUN_DIR/outcomes_test_unfiltered.npz" ] || { echo "STOP: outcomes_test_unfiltered.npz is missing in $RUN_DIR"; exit 1; }
ls -l "$RUN_DIR"                                                 # names and sizes only
mkdir -p "$MEDCOMPRESS_OUTPUT_ROOT/E10/nobudget" && cp -r "$RUN_DIR" "$MEDCOMPRESS_OUTPUT_ROOT/E10/nobudget/seed0"
python scripts/check_outcomes.py --exp E10 --seed 0 || exit 1   # counts and the largest difference only
python scripts/handoff.py export --kind outcomes --exp E10 --seed 0 --out /kaggle/working/handoff/E10_seed0_outcomes || exit 1
python scripts/handoff.py verify /kaggle/working/handoff/E10_seed0_outcomes --kind outcomes || exit 1
python scripts/save_dataset.py --name e10-seed0-outcomes --src /kaggle/working/handoff
```

Send back the cell's output (the two `rows compared` lines, `OK`, the export line and
`DATASET OK`); nothing to commit.

**P6a, A4 `n256` scoring only** (the card's run would take about 7.3 h; its scores are reused
once committed):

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
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
export HF_HOME=/kaggle/temp/hf CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
python scripts/04_score_pruning_units.py --exp A4 --variant n256 --budget B2 --seed 0 \
  --data-root "$DATA" $FROM 2>&1 | tee /kaggle/working/a4_n256_scoring.txt
echo "exit code: ${PIPESTATUS[0]}"
mkdir -p /kaggle/working/results_to_commit/results/A4/n256
cp -r results/A4/n256/nobudget /kaggle/working/results_to_commit/results/A4/n256/
cd /kaggle/working && zip -qr results_P6a_A4_n256_scoring.zip results_to_commit a4_n256_scoring.txt
```

## 4. PolypGen (RC-X2)

Status: blocked on the download (Amir's Synapse access). Written and waiting: the loader and the
overlap check (`src/medcompress/data/polypgen.py`, `scripts/polypgen.py describe` / `overlap`).
Once access arrives, Amir runs RC-X2 part A (CPU, minutes): record the licence and the Synapse
terms as the release states them; `describe` (centres, masks, counts; numbers only); `overlap`
against our splits; then the fp16 vision scan of PolypGen's images (non-finite images dropped
for every arm, as the second amendment of 2026-11-13 requires). After that the agent writes the
`external_test` split in the evaluation and part B (the per-test comparisons; centre C4, Oslo,
reported apart). Then every arm's model is evaluated on it (polyp endpoints).

## 5. What to send back

Per session: the one `results_*.zip` (results, report, log; the report names the saved
dataset). The agent commits the files unchanged (SHA-256, file list and row counts) and reads no
test number.
