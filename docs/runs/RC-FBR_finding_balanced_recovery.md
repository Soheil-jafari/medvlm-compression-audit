# Run card RC-FBR: finding-balanced recovery (secondary study, exploratory)

## 1. What and why

- Pre-registration section 10, amendment of 2026-11-22; specification and every fixed value:
  `docs/decisions/fbr_study_2026-11-22.md`. Exploratory, outside H1-H4.
- Developed after the futility stop from seed-0 **validation** results (Gate 2, the plain-answer
  collapse, E5R's oesophagitis drop). No test or PolypGen result informed it.
- The recipe is the registered recovery with each update split into 10 ordinary examples and 6
  labelled training probes, plus a paired Huber margin term against E2's cached margins
  (coefficient 0.25; the sampling-only control has 0). Nothing is tuned.
- Status: `ready` for cells (i), (ii) and (iii); cell (iv) after (ii) and (iii), and only if
  (iii)'s estimate keeps the pilot under the cap.

## 2. Requirements

- **Cap: 30 T4 GPU hours** for the pilot and its checks (cells (i)-(iv) together). Cell (iii)'s
  timed 20-update trial replaces the training estimate below; if the pilot would exceed the cap,
  stop and report (the recipe is not shortened).
- Code: `src/medcompress/compression/fbr.py` (recipe), `fbr_stage.py` (GPU steps),
  `src/medcompress/evaluation/fbr_analysis.py` (diagnostic, cross-fitting, gate),
  `configs/fbr.yaml` (fixed values), scripts `fbr_probe_answers.py`, `fbr_e2_margins.py`,
  `fbr_recover.py`, `fbr_analysis.py`. Tests: `tests/test_fbr.py`, `test_fbr_torch.py`,
  `test_fbr_analysis.py`.
- Outputs: arrays to `<output_root>/fbr/` (keep as private datasets; never commit them, nor
  `fbr_e2_margins.json`: they hold sample ids); rows and summaries to
  `results/exploratory/fbr/` (counts and metrics only).
- **Which images are negatives.** A finding is labelled on an image only when the image's
  abnormality answer has a value (`configs/data/kvasir_vqa_x1.yaml`, `label_mapping`); such an
  image is labelled for all three findings. So a training probe's negative is an image showing
  another of the three abnormalities, never normal mucosa: the label says absent, as the
  amendment requires, and the limitation recorded on 2026-11-01 for validation and test applies
  to the training probes too.
- Cell (ii) runs with a pruning arm's config (E5's): E2's own config has no recovery section,
  and the schedule's length is the registered recovery's 157 updates; E5's and E7's recovery
  sections are identical (a test checks), so every arm reads the same schedule.
- The pilot compares each FBR model with its arm's **registered** recovery on validation, so the
  validation `outcomes.npz` of E5 magnitude, E5 activation and E7 at B2 must be attached (the
  RC-G2 notebook versions, if kept; else RC-EX1 section 3b scores them), with an `audit_val.npz`
  from a mask-audit-only rerun (cell (i)) for the operating-threshold audit. Attach one copy of
  each run's `outcomes.npz`: two copies that differ stop the analysis.

## 3. Commands

Estimates below are **estimates** (from measured passes: registered recovery 4,003 s for 157
updates, a validation pass 0.53 h, model loads a few minutes); cell (iii) measures the FBR update.

| Cell | Account | Attach | Estimate | Save afterwards |
|---|---|---|---|---|
| (i) probe answers + audits | where each arm's datasets are | `medcompress-data`, `e2-seed0-adapter`, the arm's pruned dataset (`g2-b2-seed0-pruned-s1` E5 magnitude, `-s1b` E5 activation, `-s2` Taylor, `-s2b` E6, `-s4` E7, `-s5` E5R after its resume, `-s5b` E7U) | about 0.25 h per model (8 models: about 2 h) plus 10 min per audit rerun (3) | `/kaggle/working/outputs/` as `fbr-probe-answers-<account>` |
| (i) CPU diagnostic | any (CPU) | the outcome datasets and the probe-answer datasets | minutes | send `fbr_diagnostic.zip` |
| (ii) E2 margins + diagnosis | Soheil | `medcompress-data`, `e2-seed0-adapter` | about 0.6 h (the margins, then 942 probes decoded up to 8 tokens and 20 answers up to 32) | `/kaggle/working/fbr_margins/` as `fbr-e2-margins`; send `fbr_e2_diagnosis.json` and the log |
| (iii) smoke + trial | Soheil | `medcompress-data`, `e2-seed0-adapter`, `e0-teacher-cache`, `fbr-e2-margins` | about 0.8 h | send the log and `trial.json` |
| (iii-b) trial again after the fixes of 2026-11-26 (**passed 2026-12-01**) | Soheil | `medcompress-data`, `e2-seed0-adapter`, `e0-teacher-cache`, `fbr-e2-margins` | about 1 h | `/kaggle/working/fbr_margins_v2/` as `fbr-e2-margins-v2`; send the four logs and both `trial.json` |
| (iv) pilot, one notebook per arm | Soheil (E5 magnitude), account 3 (E5 activation), Amir (E7), any (sampling-only on E5 activation) | as (iii), with `fbr-e2-margins-v2` in place of `fbr-e2-margins` | about 2 h per arm (training about 0.91 h from the trial, validation 0.53 h, probe answers 0.15 h, setup), 4 arms about 8-9 h | `/kaggle/working/outputs/fbr/` as `fbr-pilot-<label>`; send `results_to_commit/` |

Total by estimate about 13-14 T4 hours (with up to 1.8 h more where a registered validation pass
must be rerun), under the cap.

### (i) Probe answers (GPU), the audit reruns, then the diagnostic (CPU)

**2026-11-25:** the pass also saves each probe's greedy first answer token (the first-token
table) and its decoded texts feed the native-format readout (note of 2026-11-25); the CPU step
is RC-EX1's cell (c), which writes the native readout and the first-token table next to the
diagnostic. E7's and the E5 arms' first tokens and native readout on validation answer the E7
question of that note.

**Done 2026-11-29 (account 3, dataset `fbr-probe-answers-acc3`):** all 8 models on validation, 681
probes each, stage-06 peak 7.28 GiB; the 3 audit-only reruns match the committed `metrics.csv`
exactly. The native readout waited for the final parser (addition of 2026-11-29 to the note of
2026-11-25); the parser is recorded (addition of 2026-12-02), and the readout of these answers is
RC-EX1 cell (3g) (CPU, account 3). The pilot's reported-only native item uses the same parser.

One cell per account, with the lines of the arms whose datasets that account holds (E2 in one
of them). The audit-only lines are for the three pilot arms (their validation outcomes predate the
audit margins).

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
for SPEC in "E2" "E5 --variant magnitude --budget B2" "E5 --variant activation --budget B2" \
            "E5 --variant taylor --budget B2" "E6 --budget B2" "E7 --budget B2" \
            "E5R --budget B2" "E7U --budget B2"; do                 # keep this account's lines
  python scripts/fbr_probe_answers.py --exp $SPEC --seed 0 --data-root "$DATA" $FROM \
    2>&1 | tee -a /kaggle/working/fbr_probe_answers.txt
done
for SPEC in "E5 --variant magnitude --budget B2" "E5 --variant activation --budget B2" \
            "E7 --budget B2"; do                                    # the pilot arms, this account's
  python scripts/save_outcomes.py --exp $SPEC --seed 0 --data-root "$DATA" $FROM \
    -o evaluation.split=val --audit-only 2>&1 | tee -a /kaggle/working/fbr_probe_answers.txt
done
grep -E "wrote|parse failures|audit flips|Error|STOP" /kaggle/working/fbr_probe_answers.txt
```

The CPU diagnostic (a CPU notebook; attach the validation outcome datasets and every
`fbr-probe-answers-*` dataset):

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
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
python scripts/fbr_analysis.py diagnostic --outcomes /kaggle/input --out /kaggle/working/fbr
cd /kaggle/working && zip -qr fbr_diagnostic.zip fbr && ls -l fbr_diagnostic.zip
```

### (ii) E2's margin cache and the diagnosis of E2's answer format (GPU, one T4)

**2026-11-24:** the first run stopped as designed (E2's greedy first token: "No" 307, other 635,
a yes spelling never; clarification of 2026-11-24, decision file section 12). From now on:
the margin is the evaluation's pooled margin (no chosen token, no stop on the first token); the
cross-entropy targets are the template's canonical "yes" / "no", checked to be single tokens of
the yes / no spellings (that check still stops the study). The cell prints the diagnosis: E2's
first token by label with the 20 most frequent other tokens decoded; every schedule probe decoded
(up to 8 tokens) and read by the pre-registered parser (`clinical.parse_yes_no`), with the
unparsed count by label; 10 full answers each to positive and negative probes. It writes
`fbr_e2_margins.json` (sample ids: keep as a private dataset) and `fbr_e2_diagnosis.json`
(counts and token strings only: send it; it is committed).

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
python scripts/fbr_e2_margins.py --data-root "$DATA" $FROM --out /kaggle/working/fbr_margins \
  2>&1 | tee /kaggle/working/fbr_e2_margins.txt
echo "exit code: ${PIPESTATUS[0]}"
```

### (iii) FBR smoke, then the timed 20-update trial (GPU, one T4)

The smoke runs the whole path with 2 updates and the smoke's evaluation subset, into a scratch
results copy; the trial rebuilds E5 magnitude and times 20 real updates.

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
MARGINS=$(find /kaggle/input -name fbr_e2_margins.json | head -1); echo "margins: $MARGINS"
export HF_HOME=/kaggle/temp/hf CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
cp -r results /kaggle/working/smoke_results                       # the smoke never writes results/
MEDCOMPRESS_RESULTS_ROOT=/kaggle/working/smoke_results python scripts/fbr_recover.py \
  --exp E5 --variant magnitude --budget B2 --seed 0 --data-root "$DATA" $FROM \
  --margins "$MARGINS" --out /kaggle/working/fbr_smoke -o recovery.steps=2 \
  -o smoke.eval_images_per_label=2 -o evaluation.bootstrap_resamples=20 \
  -o evaluation.generation_samples=4 2>&1 | tee /kaggle/working/fbr_smoke.txt
echo "smoke exit code: ${PIPESTATUS[0]}"
python scripts/fbr_recover.py --exp E5 --variant magnitude --budget B2 --seed 0 \
  --data-root "$DATA" $FROM --margins "$MARGINS" --out /kaggle/working/fbr_trial --trial 20 \
  2>&1 | tee /kaggle/working/fbr_trial.txt
echo "trial exit code: ${PIPESTATUS[0]}"
cat /kaggle/working/fbr_trial/E5_magnitude/trial.json
```

### (iii-b) The trial again after the fixes of 2026-11-26 (GPU, one T4)

The first trial (cell (iii), 2026-11-26) skipped updates 1-5: the paired term overflowed the
loss scale (decision file section 14). One notebook, Soheil, about 1 h (an estimate: two
20-update trials of about 7 min each, the margin cache again about 20 min without the decoding,
the smoke about 10 min, setup). Attach `medcompress-data`, `e2-seed0-adapter`,
`e0-teacher-cache`, `fbr-e2-margins` (the first cache). It runs, in order:

1. **the diagnosis:** the first trial again with the first implementation's scaling and no
   retries (`--legacy-pair-grad`), on the first cache; it logs, for every non-finite or skipped
   update, which check fired (`ordinary_loss`, `probe_ce`, `student_margin`, `e2_margin`,
   `ordinary_gradient`, `probe_gradient`, `pair_gradient`: the backward pass whose gradient
   overflowed first; `scale_overflow` in front when no retry was left) and the loss scale
   before and after;
2. **the margin cache again** (`--margins-only`): E2's non-finite probes replaced by the next
   unused image of their stratum; it prints the updates they were in; save
   `/kaggle/working/fbr_margins_v2/` as `fbr-e2-margins-v2`;
3. **the trial with the fixes**, on the new cache: expected, no skip in updates 1-20 except a
   genuine non-finite one, and any scale-only overflow retried (logged);
4. **the smoke again** on the new cache (2 updates, the smoke's evaluation subset, a scratch
   results copy): it runs the validation pass, the probe answers and the new check of the pilot
   inputs (keys, alignment, the cross-fitted folds, the operating points, the audit), so a
   pilot cannot fail at its end on them.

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
OLD=$(find /kaggle/input -name fbr_e2_margins.json | head -1); echo "first cache: $OLD"
export HF_HOME=/kaggle/temp/hf CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
ARM="--exp E5 --variant magnitude --budget B2 --seed 0"
python scripts/fbr_recover.py $ARM --data-root "$DATA" $FROM --margins "$OLD" \
  --out /kaggle/working/fbr_trial_legacy --trial 20 --legacy-pair-grad 2>&1 | tee /kaggle/working/fbr_trial_legacy.txt
python scripts/fbr_e2_margins.py --data-root "$DATA" $FROM --out /kaggle/working/fbr_margins_v2 \
  --margins-only 2>&1 | tee /kaggle/working/fbr_e2_margins_v2.txt
python scripts/fbr_recover.py $ARM --data-root "$DATA" $FROM \
  --margins /kaggle/working/fbr_margins_v2/fbr_e2_margins.json \
  --out /kaggle/working/fbr_trial_fixed --trial 20 2>&1 | tee /kaggle/working/fbr_trial_fixed.txt
cp -r results /kaggle/working/smoke_results                       # the smoke never writes results/
MEDCOMPRESS_RESULTS_ROOT=/kaggle/working/smoke_results python scripts/fbr_recover.py $ARM \
  --data-root "$DATA" $FROM --margins /kaggle/working/fbr_margins_v2/fbr_e2_margins.json \
  --out /kaggle/working/fbr_smoke -o recovery.steps=2 -o smoke.eval_images_per_label=2 \
  -o evaluation.bootstrap_resamples=20 -o evaluation.generation_samples=4 \
  2>&1 | tee /kaggle/working/fbr_smoke_v2.txt
echo "smoke exit code: ${PIPESTATUS[0]}"
grep -E "FBR update|FBR:|retry|round|trial:|validation pass|pilot inputs|PILOT INPUT" \
  /kaggle/working/fbr_trial_legacy.txt /kaggle/working/fbr_e2_margins_v2.txt \
  /kaggle/working/fbr_trial_fixed.txt /kaggle/working/fbr_smoke_v2.txt
python scripts/save_dataset.py --name fbr-e2-margins-v2 --src /kaggle/working/fbr_margins_v2 \
  2>&1 | tee /kaggle/working/save_margins_v2.txt                  # never stops the cell
cd /kaggle/working && zip -qr results_RC-FBR_iii-b.zip fbr_trial_legacy.txt fbr_e2_margins_v2.txt \
  fbr_trial_fixed.txt fbr_smoke_v2.txt save_margins_v2.txt fbr_trial_legacy/*/trial.json \
  fbr_trial_fixed/*/trial.json
ls -l /kaggle/working/results_RC-FBR_iii-b.zip
```

It also saves the new cache itself (`save_dataset.py`, last line of the cell; team setup section
5b) and zips the four logs and both `trial.json`. Download `results_RC-FBR_iii-b.zip`. It passes
when the fixed trial skips no update
for the loss scale alone, the margin cache ends with no non-finite margin, and the smoke prints
its validation pass and `pilot inputs checked` and exits 0. A pilot refuses a margin cache
with a non-finite margin on the schedule (the first cache serves the diagnosis trial only).

**(iii-b) passed (2026-12-01, at cdb962e; logs received, not committed).** (1) The diagnosis
trial with the first formula skipped updates 1-5, each `scale_overflow, pair_gradient`, scale
65,536 -> 2,048: the cause of section 14 confirmed. (2) The margin cache again: 4 non-finite E2
margins in round 1 (updates 39, 40, 63, 86), replaced; 0 in round 2; schedule `f2209e77fd79f33c`
(942 probes, 157 updates); saved as `fbr-e2-margins-v2`. (3) The fixed trial: 20 of 20 updates
effective, none skipped; update 1 retried twice for `probe_gradient` (the probe cross-entropy's
backward pass, scale 65,536 -> 16,384); 21.6 s per update, about 0.94 h for 157 updates (an
estimate). The smoke on the new cache printed its validation pass and "pilot inputs checked".

**For the pilot's reading:** the first retry is on the probe cross-entropy's gradient, a term the
sampling-only control has too (its margin coefficient is 0, its probe CE is not), so FBR and the
control follow the same retry rule from update 1; the retries per arm are in each arm's log and
`training.json` (`retried_steps`, `step_log`).

### (iv) The pilot, one notebook per arm (GPU, one T4)

**After cell (iii-b) passes.** Attach `medcompress-data`, `e2-seed0-adapter`, `e0-teacher-cache`,
`fbr-e2-margins-v2` (not the first cache; Soheil's dataset: Amir and account 3 need it shared
with them); Kaggle Secrets attached and Internet on (team setup, section 5b). About 2 h per arm
(an estimate: training 0.94 h from the fixed trial of (iii-b), 21.6 s per update; validation
0.53 h; probe answers 0.15 h; rebuild and setup about 0.2 h; the upload). The cell saves `/kaggle/working/outputs/fbr/` itself as
`fbr-pilot-<label>` (`fbr-pilot-e5-magnitude`, `fbr-pilot-e5-activation`, `fbr-pilot-e7`,
`fbr-pilot-e5-activation-control`) and zips `results_to_commit/` and the log (it lists every
skipped and retried update with its cause).

**Done 2026-12-03 (all four, at 45884b9 or later; committed unchanged, SHA-256 checked).** Each log
prints "pilot inputs checked" (681 probes, 86 audit probes). Per arm, from the logs and
`training.json`:

| Arm | Updates | Effective | Skipped (cause) | Retried (cause) | Training | Evaluation | Peak GPU |
|---|---|---|---|---|---|---|---|
| E5 magnitude | 157 | 154 | 35, 47, 92 (ordinary loss and gradient non-finite) | 1, twice (`probe_gradient`) | 1.01 h | 0.66 h | 10.35 GB |
| E5 activation | 157 | 154 | 35, 47, 92 (the same) | 1, twice (`probe_gradient`) | 0.97 h | 0.62 h | 10.35 GB |
| E5 activation, sampling-only | 157 | 154 | 35, 47, 92 (the same) | 1, twice (`probe_gradient`) | 0.81 h | 0.55 h | 10.36 GB |
| E7 | 157 | 154 | 35, 47, 92 (the same) | 26 and 32, once each (`pair_gradient`) | 0.89 h | 0.56 h | 10.23 GB |

Every retry was a loss-scale overflow alone (every loss and margin finite); the three skipped
updates are the same in FBR and the control, so the two differ only in the margin term. The
untrained Huber term of the control is about 6-12 from update 50 on, against 0.1-2.1 under FBR
(the logs' 25-update lines). Committed: `results/exploratory/fbr/<label>/fbr_metrics.csv` (113
rows each; the logs' 114 metrics include `lesion_mask_margin_effect`, whose value is NaN and
which the writer skips: expected, as in every 3B-student arm, because a masked image can give a
non-finite margin; note of 2026-11-25, `docs/decisions/audit_nonfinite_2026-11-25.md`) and `training.json` for the labels `E5_magnitude`, `E5_activation`,
`E5_activation_sampling_only`, `E7`; each zip's `fbr_e2_diagnosis.json` equals the committed
one and was not added again. `DATASET ERROR: no Kaggle login` in all four (no Secrets attached):
the outputs are saved by hand as `fbr-pilot-<label>`.

**The `folds: 2` in the logs is not the gate's fold decision.** It comes from the input check
(`check_pilot_inputs`), which always uses 2 folds with a minimum of 1 image per class, only to
show that the CPU path runs. The gate's folds are decided by `fbr_analysis.py pilot` (decision
file, section 6: 3 folds when every fold holds 5 positive and 5 negative images of every
finding, from the labels alone), and have not been computed yet. The validation labels
(`fbr_metrics.csv`): 227 images, each showing exactly one of the three findings (positives
37 + 85 + 105 = 227); positive / negative images oesophagitis 37 / 190, ulcerative colitis
85 / 142, polyp 105 / 122. With one finding per image the assignment's counts do not depend on
the shuffle; on a synthetic layout with these counts it gives **3 folds**, per fold
(positive / negative) oesophagitis 13/63, 12/64, 12/63; ulcerative colitis 28/48, 29/47, 28/47;
polyp 35/41, 35/41, 35/40. The cell's `folds.csv` gives the real counts.

Set `ARM` to one of `"E5 --variant magnitude"`, `"E5 --variant activation"`, `"E7"`, and for the
control `"E5 --variant activation"` with `CONTROL=--control`.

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
ARM="E5 --variant magnitude"; CONTROL=""                          # edit per notebook
LABEL=e5-magnitude          # e5-magnitude | e5-activation | e7 | e5-activation-control
DATA=$(python scripts/find_inputs.py data) || exit 1
FROM=$(python scripts/find_inputs.py handoffs | sed 's/^/--from /' | tr '\n' ' ')
MARGINS=$(find /kaggle/input -path "*fbr-e2-margins-v2*" -name fbr_e2_margins.json | head -1)
[ -n "$MARGINS" ] || { echo "fbr-e2-margins-v2 is not attached: stop"; exit 1; }
echo "margins: $MARGINS"                                          # the cache of 2026-11-26
export HF_HOME=/kaggle/temp/hf CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
python scripts/fbr_recover.py --exp $ARM --budget B2 --seed 0 --data-root "$DATA" $FROM \
  --margins "$MARGINS" $CONTROL 2>&1 | tee /kaggle/working/fbr_pilot.txt
echo "exit code: ${PIPESTATUS[0]}"
mkdir -p /kaggle/working/results_to_commit/results/exploratory
cp -r results/exploratory/fbr /kaggle/working/results_to_commit/results/exploratory/
python scripts/save_dataset.py --name "fbr-pilot-$LABEL" --src /kaggle/working/outputs/fbr \
  2>&1 | tee -a /kaggle/working/fbr_pilot.txt                     # never stops the cell
cd /kaggle/working && zip -qr "results_RC-FBR_pilot_$LABEL.zip" results_to_commit fbr_pilot.txt
ls -l "/kaggle/working/results_RC-FBR_pilot_$LABEL.zip"
```

Download `results_RC-FBR_pilot_<label>.zip` (it holds `results_to_commit/` and the log). The log
ends with `DATASET OK <user>/fbr-pilot-<label>`; if it shows `DATASET ERROR`, save
`/kaggle/working/outputs/fbr/` by hand as before (team setup, section 5b).

After the four runs, the pilot analysis (CPU notebook; attach the four `fbr-pilot-*` datasets,
the registered validation outcomes and audit reruns, and the probe-answer datasets):
`python scripts/fbr_analysis.py pilot --outcomes /kaggle/input --out /kaggle/working/fbr`, then
send the zip of `/kaggle/working/fbr`. Without the probe answers of every compared model the
gate reads "not decidable yet" (never "failed"); an `audit_val.npz` that does not reproduce
the attached outcomes' audit flips stops the analysis.

### (v) The pilot gate (CPU), and the registered arms' validation outcomes it needs

**Inputs (2026-12-03).** The gate reads per-probe arrays, which the result zips do not hold:

- the four FBR runs: `fbr-pilot-e5-magnitude`, `fbr-pilot-e5-activation`, `fbr-pilot-e7`,
  `fbr-pilot-e5-activation-control` (each `fbr/<label>/` with `fbr_run.json`, `outcomes.npz`,
  `probe_answers_val.npz`). They are needed: without them nothing can be computed;
- the registered recoveries' probe answers and audit reruns: `fbr-probe-answers-acc3`;
- the registered recoveries' **validation `outcomes.npz`** of E5 magnitude, E5 activation and
  E7 at B2. No dataset is known to hold them (RC-EX1 section 3b); cell (v-a) scores them again
  (research lead, 2026-12-03: the old RC-G2 notebook outputs are not searched).

The probe-answer files also hold each probe's margin, but the gate compares against the
registered run's own validation outcomes, as written; the probe-answer margins are not used
as a stand-in (research lead, 2026-12-03). Attach no test-outcome bundle (the gate reads validation
files only; the cell prints how many test files it sees and never opens them).

#### (v-a) The registered arms' three validation passes (GPU, one T4)

**Account 3** (it holds the pruned datasets: cell (i) ran all 8 models there). Attach
`medcompress-data`, `e2-seed0-adapter`, `g2-b2-seed0-pruned-s1` (E5 magnitude),
`g2-b2-seed0-pruned-s1b` (E5 activation), `g2-b2-seed0-pruned-s4` (E7); Kaggle
Secrets and Internet on. About 2 h (an estimate: the validation pass about 0.6 h per arm,
RC-EX1 section 3b). Validation only. The cell saves `/kaggle/working/outputs/rescored/` as
`fbr-registered-val-outcomes`; if the log shows `DATASET ERROR`, save that folder by hand.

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
for SPEC in "E5 --variant magnitude --budget B2" "E5 --variant activation --budget B2" \
            "E7 --budget B2"; do                                    # validation only
  python scripts/save_outcomes.py --exp $SPEC --seed 0 --data-root "$DATA" $FROM \
    -o evaluation.split=val 2>&1 | tee -a /kaggle/working/registered_val.txt
done
grep -E "wrote|largest difference|audit flips|STOP|Error" /kaggle/working/registered_val.txt
python scripts/save_dataset.py --name fbr-registered-val-outcomes --src /kaggle/working/outputs/rescored \
  2>&1 | tee -a /kaggle/working/registered_val.txt                # never stops the cell
```

Send `registered_val.txt`. Each run prints "largest difference" against its committed
validation rows (expected about 0).

#### (v-b) The gate (CPU)

A Kaggle **CPU** notebook on **account 3**; Internet on; no Secrets needed. Attach the four
`fbr-pilot-*` datasets (shared with account 3 by whoever saved them), `fbr-probe-answers-acc3`,
and `fbr-registered-val-outcomes` from (v-a). About 20-30 min (an estimate: the 10,000-resample image-cluster bootstrap, five
paired comparisons, took about 4 min on a laptop CPU on a synthetic 681-probe fixture).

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
export MEDCOMPRESS_OUTPUT_ROOT=/kaggle/working/outputs          # path roots outside the clone
export MEDCOMPRESS_CHECKPOINT_ROOT=/kaggle/working/checkpoints
export MEDCOMPRESS_CACHE_ROOT=/kaggle/working/cache
pip install -q -r requirements/base.txt && pip install -q -e . --no-deps
echo "FBR runs (expect 4):";             find /kaggle/input -name fbr_run.json | sort
echo "probe answers (expect 12):";       find /kaggle/input -name probe_answers_val.npz | sort
echo "audit reruns:";                    find /kaggle/input -name audit_val.npz | sort
echo "validation outcomes:";             find /kaggle/input -name outcomes.npz | sort
echo "test outcome files seen (not read): $(find /kaggle/input -name 'outcomes_test*.npz' | wc -l)"
MISSING=""
[ "$(find /kaggle/input -name fbr_run.json | wc -l)" -ge 4 ] || MISSING="$MISSING fbr-pilot-*"
for RUN in E5/magnitude/B2/seed0 E5/activation/B2/seed0 E7/B2/seed0; do
  find /kaggle/input -path "*/$RUN/outcomes.npz" | grep -q . || MISSING="$MISSING $RUN/outcomes.npz"
done
[ -z "$MISSING" ] || { echo "STOP: not attached:$MISSING"; exit 1; }
python scripts/fbr_analysis.py pilot --outcomes /kaggle/input --out /kaggle/working/fbr \
  2>&1 | tee /kaggle/working/fbr_gate.txt
echo "exit code: ${PIPESTATUS[0]}"
cat /kaggle/working/fbr/PILOT.md
cd /kaggle/working && zip -qr fbr_gate.zip fbr fbr_gate.txt && ls -l fbr_gate.zip
```

Send `fbr_gate.zip`: `PILOT.md`, `pilot_gate.csv` (every gate quantity, FBR and registered,
the difference and its interval), `pilot_verdict.csv`, `pilot_report.csv` (per finding:
counts, confusion matrices at m = 0 and at the cross-fitted point, AUROC, AP, NLL, Brier, ECE,
the decoded and native-format readouts), `pilot_mask_audit.csv`,
`pilot_mask_audit_sensitivity.csv` and `folds.csv`. Aggregates only; no sample id. The cell
stops before the analysis and names what is not attached.

**The audit's sensitivity version (2026-12-05, before cell (v-b) runs; research lead).** The note
of 2026-11-25 (`docs/decisions/audit_nonfinite_2026-11-25.md`, "Related paths checked") applies
its rule to the FBR pilot's audit; the gate report now carries it out, beside the as-written
audit and never replacing it, labelled "sensitivity: audit probes with a non-finite masked
image dropped (union over arms)". The exclusion set is every audit probe whose original,
lesion-masked or random-masked margin is non-finite in any arm of the gate (the 4 pilot models
and the 3 registered recoveries; E2 is not in the gate's report); the same probes are dropped
for every arm, lesion and random together. Recomputed: the lesion and random flip rates and the
flip effect, the paired margin changes (`lesion_margin_change`, `random_margin_change`) and the
margin effect, with the image-cluster bootstrap of the note (10,000 resamples, seed 0).
`pilot_mask_audit_sensitivity.csv` gives per arm the number of probes dropped, its own
non-finite counts and how many of them the as-written version counted as flips; `PILOT.md`
names the arms of the union and any arm that is "not evaluable" (no audit margins, the note's
point 5), never dropped silently. Every input is expected to have the margins: the pilot's
outcomes (their input check computed the margin changes) and `fbr-registered-val-outcomes`
(cell (v-a)'s validation pass saves them, as every evaluation since 2026-11-20); the audit
reruns in `fbr-probe-answers-acc3` have them too. Report only: no gate item of section 7 uses
the audit, so the verdict, `pilot_verdict.csv` and the recipe reading of section 15.1 do not
change (a test checks). Cell (v-b) is unchanged.

### (vi) The follow-up (exploratory; confirmed 2026-12-07)

Sampling-only on the 7 B2 pruning arms and the E2 reference, seed 0: the smoke (F0), the CPU
rebuild check (F1) and one notebook per model (F2-F9) are in
`docs/runs/SESSIONS_2026-12-06_seed0_completion.md`, section 5, with inputs, accounts and dataset
names. Code and the values set by the agent: decision file, section 16.4. Since 2026-12-09 F2-F9
run as three chained notebooks, with F1's CPU check inside them before E6, E5R and E7U (section
7 of that page).

**F0, the smoke (Soheil, one T4; received 2026-12-09): passed.** E2 as the start model (0 units
removed, 3,754,622,976 parameters); 10 updates, all effective, none skipped (update 1 retried at
loss scale 32768 after an overflow); 20.8 s per update. The step-10 loss equals ordinary plus
probe CE (0.1769 + 0.3117 = 0.4886): the Huber term (0.0143) is logged, not added, with the
margin coefficient 0 of the carried recipe. Training peak 12,171,885,568 bytes (78% of the T4's
15,636,037,632), reload peak 8,913,780,224 bytes; the reload check passed (681 probes, largest
margin difference 0.0, tolerance 0.05, no non-finite mismatch). F2-F9 go ahead as planned
(completion page, section 5). Estimate: 157 updates at about 21 s, about 55 min of training.
Validation only; `smoke.json` was not sent and is not committed (its values are the ones above).

**F2 and F3 (notebook S, Soheil; received 2026-12-09, committed unchanged, SHA-256 checked).**
`results/exploratory/fbr_followup/E2/` and `.../E5_activation/` (`followup_metrics.csv` 113 rows,
`followup_metrics_test.csv` and `followup_metrics_test_unfiltered.csv` 119 rows each,
`training.json`); test rows by count only. Both: 157 updates, 154 effective (updates 35, 47, 92
skipped for a non-finite ordinary loss, as in all four pilot runs), margin coefficient 0, schedule
`f2209e77fd79f33c`, reload check passed with the adapter (largest margin difference 0.0); hand-offs
`FBRF_<label>_seed0_model` and `FBRF_<label>_seed0_tests`, saved as `fbrf-e2-seed0` and
`fbrf-e5-activation-seed0`. Validation (thresholds fitted on all of validation): E2 overall
accuracy 0.9648, macro balanced accuracy 0.9397, operating-point macro balanced accuracy 0.9551;
E5 activation 0.9589, 0.9340, 0.9557. F3 reproduces the pilot's sampling-only E5 activation run
exactly on validation (all 113 shared rows, largest difference 0). Training peak 12.48 GB (E2),
10.25 GB (E5 activation). The rebuild check stays on the CPU (research lead, 2026-12-09).

## 4. What to commit back

- `results/exploratory/fbr/fbr_e2_diagnosis.json` (cell (ii); counts and token strings).
- `results/exploratory/fbr/`: `diagnostic.csv`, `folds.csv`, `DIAGNOSTIC.md`; per run
  `<label>/fbr_metrics.csv`, `training.json` (or `trial.json`); `pilot_*.csv`, `PILOT.md`.
- The follow-up: `results/exploratory/fbr_followup/<label>/` (`followup_metrics*.csv`,
  `training.json`; the smoke's `smoke.json`), test rows by count only.
- Never: `fbr_e2_margins.json`, any `.npz`, decoded answer texts, an adapter or a model.

## 5. How the result is read

The gate of the decision file, section 7, as written. A failed gate is a result; no coefficient,
recipe or threshold is searched. If it passes, the second amendment of 2026-12-03 (decision
file, section 15; committed before the gate ran) says which recipe goes forward and the
follow-up's scope; its code is written only after the research lead confirms the gate's result.

## 6. Run report (filled by the person who ran it)

- Run by / date / cell: cell (iv), the four pilot notebooks (E5 magnitude, E5 activation, E7,
  sampling-only on E5 activation); received 2026-12-03. The accounts are not in the logs.
- Commit: 45884b9 or later, as reported (the logs do not print it); data commit 4038a6bb.
- Datasets attached: `medcompress-data`, `e0-teacher-cache`, `e2-seed0-adapter` (verified in
  each log), `fbr-e2-margins-v2`; no Kaggle Secrets.
- Wall time per cell, peak GPU memory: training 0.81-1.01 h, evaluation (validation and probe
  answers) 0.55-0.66 h, setup about 1.5 min; peak 10.23-10.36 GB (the table in cell (iv)).
- Anything unusual: `DATASET ERROR: no Kaggle login` in all four, so the outputs were saved by
  hand. The logs' `folds: 2` comes from the input check, not from the gate (cell (iv)). The gate
  (cell (v-b)) has not run: it needs the per-probe datasets and the registered recoveries'
  validation outcomes.

**Cell (v-a) (Soheil, 2026-12-05, `registered_val.txt`).** The registered recoveries' validation
outcomes were rebuilt from their pruned datasets (`g2-b2-seed0-pruned-s1a`, E5 magnitude;
`g2-b2-seed0-pruned-s1b`, E5 activation; `g2-b2-seed0-pruned-s4`, E7) and compared with the
committed rows: 113, 98 and 113 rows, largest difference 0. Saved as
`fbr-registered-val-outcomes` (3 files, DATASET OK; not shared). The notebook also had
`1-seed0-adapter` (E1) and `e0-teacher-adapter` attached; both were verified and linked under
their own names and never read (the outcomes are built from E2 and each pruned model only), so
they change nothing: the largest difference is 0 in all three.

**Cell (v-b), the gate (account 3; received 2026-12-07).** `fbr_gate.txt` reads "gate passed:
True". Committed unchanged (SHA-256 checked) in `results/exploratory/fbr/`: `PILOT.md`,
`folds.csv`, `pilot_gate.csv` (44 rows), `pilot_verdict.csv` (4 rows), `pilot_report.csv`,
`pilot_mask_audit.csv`, `pilot_mask_audit_sensitivity.csv`, `fbr_gate.txt`. Validation only, 3
folds, every finding with an operating point. All four runs pass every item, each decidable,
no probe answers missing. The paired interval of FBR minus sampling-only on delta R (E5
activation) is [-30.2, -10.8] points, wholly below 0. Mask-audit sensitivity version: 1 audit
probe dropped (union over the 7 models), none not evaluable; report only. The research lead's
reading under the decision file's section 15 (sampling-only carried forward; the follow-up
confirmed with margin coefficient 0) is in section 16 and pre-registration section 10
(confirmation of 2026-12-07).
