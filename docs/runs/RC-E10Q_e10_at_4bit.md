# Run card RC-E10Q: E10 at 4 bit (exploratory)

## 1. What and why

- Stage: S08 (exploratory baseline; pre-registration section 11 item 14.3)
- Experiments: E10Q, the merged E10 (Qwen3-VL-2B with its E2-recipe adapter, seed 0) quantized
  with the E3 `w4` recipe (GPTQ, groups of 128, the frozen settings of E8 and E9), evaluated on
  validation and timed with the budget protocol.
- Purpose: E10 "at 4 bit against E8" (item 14.3). The code was open at the freeze (section 12
  note) and was written on 2026-11-14. Descriptive, no verdict.
- **2026-11-25:** the phase-B smoke passed at a304754 (`smoke_passed.yaml`); ready.
- **2026-11-24:** the card also runs both test evaluations and exports `E10Q_seed0_outcomes`;
  cell Z1 of `docs/runs/SESSIONS_2026-11-24_seed0_phase_b.md`, after the phase-B smoke.
- Status: `ready` **after RC-SMOKE passed for RC-E10Q** (`scripts/run_card.py` refuses it
  before; the smoke job quantizes the smoke's own 2-step E10).

## 2. Requirements

- RC-E10 done (account 3, c6c7cbd, 2026-11-14): its adapter is the private dataset
  `e10-seed0-adapter`.
- The calibration set: 128 training images of seed 0, cleaned by the **2B's own** fp16 check
  (amendment of 2026-11-13: "the model being calibrated"; the 2B has its own vision encoder). The
  card runs that check first (`scripts/check_calibration.py --exp E10Q --seed 0 --size 128`); it
  adds the rows of model `e10` to `results/calibration/seed0_replaced.csv` and keeps the student's
  and the teacher's rows.
- Runtime (estimate): the check about 10 min, GPTQ on the 2B's 28 decoder layers under 1 h, the
  validation pass about 1.7 h, the benchmark about 0.1 h (`docs/schedule.md`); peak GPU memory
  well under one T4 (the 2B's weights are 4.26 GB in 16 bit).

## 2b. Shared data, hand-offs and the unattended run (2026-11-14)

- **Who:** any account `e10-seed0-adapter` is shared with (Z1 ran on Amir's, 2026-12-06).
- **Kaggle settings:** GPU T4 x2 (the card uses one T4); Internet on (the 2B is downloaded at its
  pinned revision 89644892).
- **Attach (Add Input), all private datasets:** `medcompress-data`, `e10-seed0-adapter`.
- **Unattended:** `python scripts/run_card.py --card RC-E10Q` runs, each in its own process: the
  2B's calibration check, the quantization (skipped when `E10Q_seed0_quantized` is attached), the
  validation pass and the benchmark.
- **Hand-offs it writes:** `E10Q_seed0_quantized` and `E10Q_seed0_outcomes`; the run saves
  `handoff/` as one private dataset (Z1: `e10q-seed0`, holding both).
- **Results to commit:** the copies under `/kaggle/working/results_to_commit/`, among them
  `results/calibration/seed0_replaced.csv` with the 2B's rows, `results/E10Q/nobudget/seed0/`.

## 3. Commands

One cell (**Save Version -> Save & Run All**):

```bash
%%bash
set -euo pipefail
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
python scripts/run_card.py --card RC-E10Q 2>&1 | tee /kaggle/working/run_card_RC-E10Q.txt
```

## 4. What to commit back

`results_to_commit/` (the calibration file with the 2B's rows, E10Q's `metrics.csv`,
`efficiency.csv`, `efficiency_setup.json`, `environment.json`) and the run report. The test
evaluations of E10 and E10Q run with the other test evaluations (RC-R1's schedule), then the
comparison step.

## 5. How the result is read

Exploratory and descriptive. The comparison step (`scripts/09_compare_arms.py`) writes, on the
test split at seed 0, `E10_vs_matched_pruned_seed0` (E10 minus the pruned 3B arm, E5 / E6 / E7 at
any budget, whose measured peak memory is nearest to E10's) and `E10Q_vs_E8_seed0` (E10Q minus
the E8 budget whose measured peak memory is nearest to E10Q's): differences with intervals for
the headline accuracy, the small-finding recall, the rare-group recall and the ECE, no p-value.
The arms chosen and their peak memories are in `results/comparisons/choices.json`. Both rules
(E5, E6, E7 only, not the ablations; E8 at the budget nearest E10Q's peak memory) were confirmed
by Soheil and Amir on 2026-11-14 (pre-registration section 10, clarification of 2026-11-14). Both
rows are descriptive, outside H1-H4.

**Z1, 2026-12-05 (Amir, commit b82fbf9): stopped at the input check, nothing ran (exit 5).**
Attached `medcompress-data` and `e10-seed0-adapter`; the card refused the adapter: "E10 seed 0
adapter was made with other settings: student: 'models/qwen3_vl_2b_student.yaml' there,
'models/qwen2_5_vl_3b_student.yaml' here" (and the revisions). Cause: `run_card.py` checked every
attached hand-off against `base.yaml`, which names the 3B; E10's and E10Q's configs both name
the 2B, so each step of this card would have accepted it. Fixed on 2026-12-06: the card checks
each hand-off against the config of every step that reads it (decisions log of that date).
Z1 reruns unchanged on the fix commit: the same cell, the same two inputs.

## 6. Run report (filled by the person who ran it)

- Run by / date / commit:
- The 2B's calibration check (images checked, replaced):
- GPTQ wall time, damping retries, peak GPU memory:
- Name of the private dataset with the quantized model:
- Anything unusual:

**Z1: E10Q seed 0 (Amir; started 2026-12-06 01:24 UTC; report commit b82fbf9; received and
committed unchanged 2026-12-06, SHA-256 of `results_RC-E10Q.zip` checked; no test number
read).** All six steps ok: the 2B's calibration check 1.7 min, quantization 13.3 min,
validation 18.9 min, benchmark 6.9 min, test 18.4 min, unfiltered test 27.0 min. Files:
`results/E10Q/nobudget/seed0/` `metrics.csv` (121 rows: the evaluation's 115 and the 6
quantization rows), `metrics_test.csv` and `metrics_test_unfiltered.csv` (120 rows each),
`efficiency.csv` (14 rows), `efficiency_setup.json`, `environment.json`;
`results/calibration/seed0_replaced.csv` gains one row (the 2B, `e10`; the 7 earlier rows are
byte-identical); report `docs/runs/reports/run_report_RC-E10Q.md`. Quantization: 128
calibration images, 196 matrices at 4 bits, 0 damping retries, weight bytes 726,663,168, 762 s.
Hand-offs `E10Q_seed0_quantized` (0.75 GB) and `E10Q_seed0_outcomes`, saved by the run as
`e10q-seed0` (Amir's account), shared with Soheil and account 3.

**Open: which files the card check ran with.** The report gives b82fbf9, whose card check
compares E10's adapter with `base.yaml` (the 3B) and refused it on 2026-12-05 at 21:49 UTC. The
check is deterministic (code, `base.yaml` and the manifest; no shortcut), and the test that
reproduces that refusal message runs b82fbf9's check on the manifest as the refusal quoted it.
So the passing run did not run b82fbf9's files unchanged with that manifest. The report's commit
is `git rev-parse HEAD` only, taken at the start (01:24 UTC); ceabefc, the fix, reached GitHub at
00:18:31 UTC (GitHub's push record), so a fresh clone at 01:24 would have been at ceabefc. Most
likely the clone was older than 00:18 and its files were changed after it (for example the fix's
files checked out over it, which leaves HEAD at b82fbf9), or the attached `e10-seed0-adapter`
was a different version. The log cannot tell: every line it holds prints the same at both
commits. The steps themselves run the same code at both commits (ceabefc changed only the
card-level check and the outcomes-bundle comparison; E10Q's steps read an adapter, whose check is
unchanged). Asked of Amir: the notebook output's first line `commit: ...`, whether the whole cell
ran or only the `run_card.py` line, whether any file was edited, and the version of
`e10-seed0-adapter` attached.
