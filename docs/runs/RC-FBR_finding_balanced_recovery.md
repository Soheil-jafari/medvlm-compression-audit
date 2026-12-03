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

## 4. What to commit back

- `results/exploratory/fbr/fbr_e2_diagnosis.json` (cell (ii); counts and token strings).
- `results/exploratory/fbr/`: `diagnostic.csv`, `folds.csv`, `DIAGNOSTIC.md`; per run
  `<label>/fbr_metrics.csv`, `training.json` (or `trial.json`); `pilot_*.csv`, `PILOT.md`.
- Never: `fbr_e2_margins.json`, any `.npz`, decoded answer texts.

## 5. How the result is read

The gate of the decision file, section 7, as written. A failed gate is a result; no coefficient,
recipe or threshold is searched. If it passes, a second dated amendment comes before any FBR run
on the other arms or any test evaluation.

## 6. Run report (filled by the person who ran it)

- Run by / date / cell:
- Commit:
- Datasets attached:
- Wall time per cell, peak GPU memory:
- Anything unusual:
